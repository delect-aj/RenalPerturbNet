#!/usr/bin/env python3
"""Stage 2: Transfer learning from Stage 1 Full-LINCS onto real human kidney RPTEC/TERT1 (978 landmarks).

Evaluates 6 methods on strictly drug-disjoint 5-fold CV (grouped by inchikey_14, stratified by in_lincs_flag & study):
  1. Train Mean Baseline
  2. Ridge Regression (Scratch on RPTEC)
  3. Old RenCure (Exam 1 Step A2, Zero-Shot via ReversePlatformCalibrator)
  4. Stage 1 Full-LINCS (Zero-Shot via ReversePlatformCalibrator, No Stage 2 Transfer)
  5. RenCure From-Scratch (Random Init on RPTEC, 5-seed)
  6. RenCure 3-Stage (Stage 1 Full-LINCS -> Stage 2 RPTEC Transfer, 5-seed Ensemble)

Also trains final 5-seed deployment checkpoints: stage2_rptec_transfer_full_seed{42..46}.pt.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
DATA_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/human_kidney_perturb")
PROC_GTEX_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/gse92743_gtex_paired")
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model import (
    GTExCellStateEncoder,
    RenalPerturbNetCore,
    RenalTransferModel,
    ReversePlatformCalibrator,
    StageAConfig,
    differentiable_progeny_ulm,
)
from src.data.features import LANDMARK_DIM, RENCURE_CACHE_DIR
from src.models.stage_a_trainer import set_seed


def _row_pearson_masked(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = yt[:, mask].astype(np.float64)
    b = yp[:, mask].astype(np.float64)
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    num = np.sum(ac * bc, axis=1)
    den = np.maximum(np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1), 1e-12)
    return num / den


def compute_metrics_dict(
    yt: np.ndarray,
    yp: np.ndarray,
    mask: np.ndarray,
    W_progeny: np.ndarray,
    rows_sel: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    if rows_sel is not None:
        yt = yt[rows_sel]
        yp = yp[rows_sel]
    if len(yt) == 0:
        return {"n": 0, "all978_r": float("nan"), "top100_r": float("nan"), "sign_acc": float("nan"), "progeny_r": float("nan"), "rmse": float("nan")}

    r_all = _row_pearson_masked(yt, yp, mask)
    am = yt[:, mask].astype(np.float64)
    bm = yp[:, mask].astype(np.float64)

    k = min(100, am.shape[1])
    top_idx = np.argsort(np.abs(am), axis=1)[:, -k:]
    ra = np.arange(len(am))[:, None]
    at = am[ra, top_idx]
    bt = bm[ra, top_idx]
    atc = at - at.mean(axis=1, keepdims=True)
    btc = bt - bt.mean(axis=1, keepdims=True)
    top_r = np.sum(atc * btc, axis=1) / np.maximum(np.linalg.norm(atc, axis=1) * np.linalg.norm(btc, axis=1), 1e-12)
    sign_acc = np.mean(np.sign(at) == np.sign(bt), axis=1)

    # PROGENy-14 ULM correlation
    yt_full = yt.copy(); yt_full[:, ~mask] = 0.0
    yp_full = yp.copy(); yp_full[:, ~mask] = 0.0
    with torch.no_grad():
        wt = torch.from_numpy(W_progeny.astype(np.float32))
        pt = differentiable_progeny_ulm(torch.from_numpy(yt_full.astype(np.float32)), wt).numpy()
        pp = differentiable_progeny_ulm(torch.from_numpy(yp_full.astype(np.float32)), wt).numpy()
    ptc = pt - pt.mean(axis=1, keepdims=True)
    ppc = pp - pp.mean(axis=1, keepdims=True)
    prog_r = np.sum(ptc * ppc, axis=1) / np.maximum(np.linalg.norm(ptc, axis=1) * np.linalg.norm(ppc, axis=1), 1e-12)

    rmse = float(np.sqrt(np.mean((am - bm) ** 2)))
    return {
        "n": int(len(yt)),
        "all978_r": round(float(np.nanmean(r_all)), 4),
        "top100_r": round(float(np.nanmean(top_r)), 4),
        "sign_acc": round(float(np.nanmean(sign_acc)), 4),
        "progeny_r": round(float(np.nanmean(prog_r)), 4),
        "rmse": round(rmse, 4),
    }


def load_rptec_mol_store(device: torch.device):
    d = np.load(RENCURE_CACHE_DIR / "rptec_mol_features.npz", allow_pickle=True)
    ik_list = d["inchikey_14"].astype(str).tolist()
    ik_to_idx = {k: i for i, k in enumerate(ik_list)}
    smi_list = d["smiles"].astype(str).tolist()
    smi_to_idx = {s: i for i, s in enumerate(smi_list)}
    p0_cache = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
    return {
        "ik_to_idx": ik_to_idx,
        "smi_to_idx": smi_to_idx,
        "unimol": torch.from_numpy(d["emb_512"].astype(np.float32)).to(device),
        "ecfp4": torch.from_numpy(d["ecfp4"].astype(np.uint8)).to(device),
        "rdkit": torch.from_numpy(d["rdkit_z"].astype(np.float32)).to(device),
        "ecfp4_np": d["ecfp4"].astype(np.float32),
        "rdkit_np": d["rdkit_z"].astype(np.float32),
        "W_progeny": p0_cache["W_progeny"].astype(np.float32),
        "W_progeny_t": torch.from_numpy(p0_cache["W_progeny"].astype(np.float32)).to(device),
        "p0_W": torch.from_numpy(p0_cache["W_p0"].astype(np.float32)).to(device) if "W_p0" in p0_cache.files else None,
    }


def compute_p0_from_l1000_np(x_l1_raw: np.ndarray, p0_npz) -> np.ndarray:
    if "W_p0" in p0_npz.files:
        W = p0_npz["W_p0"].astype(np.float32)
    else:
        W = np.concatenate([p0_npz["W_progeny"], p0_npz["W_collectri"]], axis=1).astype(np.float32)
    p0_mean = p0_npz["p0_mean"].astype(np.float32).ravel()
    p0_std = np.maximum(p0_npz["p0_std"].astype(np.float32).ravel(), 1e-6)
    G = float(x_l1_raw.shape[1])
    Xc = x_l1_raw - x_l1_raw.mean(axis=1, keepdims=True)
    Xn = np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    Wc = W - W.mean(axis=0, keepdims=True)
    Wn = np.maximum(np.linalg.norm(Wc, axis=0, keepdims=True), 1e-12)
    r = np.clip((Xc @ Wc) / (Xn @ Wn), -0.999999, 0.999999)
    t_stats = r * np.sqrt((G - 2.0) / np.maximum(1.0 - r * r, 1e-12))
    z = (t_stats - p0_mean) / p0_std
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)


def quantile_align_to_ref(X: np.ndarray, ref_profile: np.ndarray) -> np.ndarray:
    """Row-wise quantile map each profile onto the reference GTEx Kidney Cortex distribution."""
    ref_sorted = np.sort(ref_profile.astype(np.float64))
    out = np.empty_like(X, dtype=np.float32)
    for i in range(len(X)):
        order = np.argsort(X[i], kind="mergesort")
        ranks = np.empty(len(order), dtype=np.int64)
        ranks[order] = np.arange(len(order))
        out[i] = ref_sorted[ranks].astype(np.float32)
    return out


def prepare_aligned_inputs(
    x0_rna_978: np.ndarray,
    measured_mask_978: np.ndarray,
    stage_a_ckpt: dict,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    ckpt_dir = RENCURE_ROOT / "outputs/checkpoints"
    cb = torch.load(ckpt_dir / "stageB_gse92743_b1b2_seed42.pt", map_location="cpu", weights_only=False)
    rna_mean = cb["rna_mean"].ravel().astype(np.float32)
    rna_std = np.maximum(cb["rna_std"].ravel().astype(np.float32), 1e-6)
    l1_mean = cb["l1_mean"].ravel().astype(np.float32)
    l1_std = np.maximum(cb["l1_std"].ravel().astype(np.float32), 1e-6)
    lm_valid = cb["lm_valid"].ravel().astype(np.float32)

    # Check raw vs quantile-matched alignment against GTEx Kidney - Cortex
    df_g = np.load(PROC_GTEX_DIR / "gse92743_gtex_aligned.npz")
    tissues = df_g["tissues"].astype(str)
    kid_mask = tissues == "Kidney - Cortex"
    gtex_kid_mean = df_g["Y_gtex_v8_2113"][kid_mask, :LANDMARK_DIM].mean(axis=0).astype(np.float32)

    x_raw_fill = x0_rna_978.copy().astype(np.float32)
    x_raw_fill[:, ~measured_mask_978] = rna_mean[~measured_mask_978]
    x_q = quantile_align_to_ref(x_raw_fill, gtex_kid_mean)
    x_q[:, ~measured_mask_978] = rna_mean[~measured_mask_978]

    def corr_with_kid(arr):
        a = arr[:, measured_mask_978].mean(axis=0)
        b = gtex_kid_mean[measured_mask_978]
        return float(np.corrcoef(a, b)[0, 1])

    r_raw = corr_with_kid(x_raw_fill)
    r_q = corr_with_kid(x_q)
    # Also compare mean/std closeness
    m_raw, s_raw = float(x_raw_fill[:, measured_mask_978].mean()), float(x_raw_fill[:, measured_mask_978].std())
    m_kid, s_kid = float(gtex_kid_mean[measured_mask_978].mean()), float(gtex_kid_mean[measured_mask_978].std())
    use_q = (abs(m_raw - m_kid) > 0.75 or abs(s_raw - s_kid) > 0.75) and (r_q >= r_raw - 0.03)
    x_rna_use = x_q if use_q else x_raw_fill
    mode_name = "quantile_gtex_kidney" if use_q else "raw_log2_cpm1"

    x0_rna_z = np.clip((x_rna_use - rna_mean) / rna_std, -10.0, 10.0) * lm_valid

    # Frozen GTExCellStateEncoder
    gck = torch.load(ckpt_dir / "gtex_cell_state_encoder.pt", map_location="cpu", weights_only=False)
    gtex_enc = GTExCellStateEncoder(in_dim=LANDMARK_DIM, hidden_dim=384, latent_dim=128).to(device)
    gtex_enc.load_state_dict(gck["state_dict"])
    gtex_enc.eval()

    # Frozen ReversePlatformCalibrator
    rck = torch.load(ckpt_dir / "reverse_platform_calibrator.pt", map_location="cpu", weights_only=False)
    rev_cal = ReversePlatformCalibrator(dim=LANDMARK_DIM, hidden_dim=512).to(device)
    rev_cal.load_state_dict(rck["state_dict"])
    rev_cal.eval()

    with torch.no_grad():
        xz_t = torch.from_numpy(x0_rna_z.astype(np.float32)).to(device)
        lm_t = torch.from_numpy(lm_valid.astype(np.float32)).to(device)
        h_gtex = gtex_enc.encode(xz_t).cpu().numpy().astype(np.float32)
        x_l1_z_hat = (rev_cal(xz_t) * lm_t).cpu().numpy().astype(np.float32)

    x_l1_raw_hat = x_l1_z_hat * l1_std + l1_mean
    x_l1_raw_hat[:, lm_valid < 0.5] = stage_a_ckpt["x0_mean"][lm_valid < 0.5]

    p0_cache = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
    p0 = compute_p0_from_l1000_np(x_l1_raw_hat, p0_cache)
    x0_norm = np.clip(
        (x_l1_raw_hat - stage_a_ckpt["x0_mean"]) / np.maximum(stage_a_ckpt["x0_std"], 1e-6),
        -10.0, 10.0,
    ).astype(np.float32)

    return {
        "x0_rna_aligned": x_rna_use.astype(np.float32),
        "x0_rna_z": x0_rna_z.astype(np.float32),
        "x0_norm": x0_norm,
        "p0": p0,
        "h_gtex": h_gtex,
        "x0_l1_raw_hat": x_l1_raw_hat.astype(np.float32),
        "align_info": {
            "mode": mode_name,
            "r_raw_vs_gtex_kidney": round(r_raw, 4),
            "r_quantile_vs_gtex_kidney": round(r_q, 4),
            "mean_raw": round(m_raw, 3),
            "std_raw": round(s_raw, 3),
            "mean_gtex_kidney": round(m_kid, 3),
            "std_gtex_kidney": round(s_kid, 3),
        },
    }


def make_5fold_splits(obs: pd.DataFrame, seed: int = 2026) -> List[Dict[str, List[int]]]:
    strat = obs["study"].astype(str) + "_" + obs["in_lincs_flag"].astype(int).astype(str)
    groups = obs["inchikey_14"].astype(str).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = []
    for fi, (trv_idx, te_idx) in enumerate(sgkf.split(obs, strat, groups)):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + fi)
        sub_tr, sub_va = next(gss.split(trv_idx, groups=groups[trv_idx]))
        tr_idx = trv_idx[sub_tr]
        va_idx = trv_idx[sub_va]
        # Strict zero-overlap assertion
        tr_ik = set(groups[tr_idx]); va_ik = set(groups[va_idx]); te_ik = set(groups[te_idx])
        assert len(tr_ik & te_ik) == 0 and len(va_ik & te_ik) == 0 and len(tr_ik & va_ik) == 0
        folds.append({
            "fold": fi,
            "train_idx": tr_idx.tolist(),
            "val_idx": va_idx.tolist(),
            "test_idx": te_idx.tolist(),
            "n_train_drugs": len(tr_ik),
            "n_val_drugs": len(va_ik),
            "n_test_drugs": len(te_ik),
        })
    return folds


def masked_transfer_loss(
    dx_hat: torch.Tensor,
    dx_true: torch.Tensor,
    mask: torch.Tensor,
    W_progeny: torch.Tensor,
    deg_top_frac: float = 0.10,
    deg_weight: float = 2.0,
) -> Dict[str, torch.Tensor]:
    pred = dx_hat[:, mask]
    tgt = dx_true[:, mask]
    k = max(1, int(round(deg_top_frac * tgt.shape[1])))
    thresh = torch.topk(tgt.abs(), k=k, dim=1).values[:, -1:]
    gw = torch.where(tgt.abs() >= thresh, deg_weight, 1.0)
    gw = gw / gw.mean(dim=1, keepdim=True)
    l_reg = (F.smooth_l1_loss(pred, tgt, beta=0.3, reduction="none") * gw).mean()

    pc = pred - pred.mean(dim=1, keepdim=True)
    tc = tgt - tgt.mean(dim=1, keepdim=True)
    l_cos = (1.0 - F.cosine_similarity(pc, tc, dim=1)).mean()

    pf = dx_hat * mask.float().unsqueeze(0)
    tf = dx_true * mask.float().unsqueeze(0)
    ph = differentiable_progeny_ulm(pf, W_progeny)
    pt = differentiable_progeny_ulm(tf, W_progeny)
    l_path = (1.0 - F.cosine_similarity(ph, pt, dim=1)).mean()

    total = l_reg + 1.0 * l_cos + 0.20 * l_path
    return {"total": total, "l_reg": l_reg, "l_cos": l_cos, "l_path": l_path}


@torch.no_grad()
def predict_model(
    model,
    rows: np.ndarray,
    aligned: Dict[str, np.ndarray],
    ik_idx: np.ndarray,
    smi_idx: np.ndarray,
    dose: np.ndarray,
    time_h: np.ndarray,
    mol_store: dict,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    n = len(rows)
    out = np.empty((n, LANDMARK_DIM), dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        rr = rows[s:e]
        ik_t = torch.from_numpy(ik_idx[rr]).to(device)
        smi_t = torch.from_numpy(smi_idx[rr]).to(device)
        res = model(
            mol_store["unimol"][ik_t],
            mol_store["ecfp4"][smi_t].float(),
            mol_store["rdkit"][smi_t],
            torch.from_numpy(dose[rr]).to(device),
            torch.from_numpy(time_h[rr]).to(device),
            torch.from_numpy(aligned["x0_norm"][rr]).to(device),
            torch.from_numpy(aligned["p0"][rr]).to(device),
            h_gtex=torch.from_numpy(aligned["h_gtex"][rr]).to(device),
        )
        out[s:e] = res["dx_hat"].cpu().numpy()
    return out


def train_transfer_or_scratch(
    base_core: RenalPerturbNetCore,
    tr_rows: np.ndarray,
    va_rows: np.ndarray,
    aligned: Dict[str, np.ndarray],
    dx_true: np.ndarray,
    mask_np: np.ndarray,
    ik_idx: np.ndarray,
    smi_idx: np.ndarray,
    dose: np.ndarray,
    time_h: np.ndarray,
    mol_store: dict,
    seed: int,
    device: torch.device,
    is_transfer: bool = True,
    max_epochs: int = 60,
    patience: int = 12,
    batch_size: int = 128,
) -> Tuple[RenalTransferModel, Dict]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    mask_t = torch.from_numpy(mask_np.astype(bool)).to(device)

    model = RenalTransferModel(base_core, adapter_rank=32, adapter_dropout=0.15).to(device)
    bb_named, ad_named = model.split_named_params()

    if is_transfer:
        bb_anchor = {n: p.detach().clone() for n, p in bb_named}
        ad_anchor = {n: p.detach().clone() for n, p in ad_named}
        optimizer = torch.optim.AdamW([
            {"params": [p for _, p in bb_named], "lr": 3e-5, "weight_decay": 1e-2},
            {"params": [p for _, p in ad_named], "lr": 3e-4, "weight_decay": 1e-2},
        ])
        w_l2sp_bb, w_l2sp_ad = 0.05, 0.01
    else:
        bb_anchor, ad_anchor = None, None
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-2)
        w_l2sp_bb, w_l2sp_ad = 0.0, 0.0

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)

    dx_t_all = torch.from_numpy(dx_true.astype(np.float32)).to(device)
    best_r = -1e9
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0
    history = []

    # Record epoch 0 zero-shot baseline
    vp0 = predict_model(model, va_rows, aligned, ik_idx, smi_idx, dose, time_h, mol_store, device)
    val_r0 = float(np.nanmean(_row_pearson_masked(dx_true[va_rows], vp0, mask_np)))
    if is_transfer:
        best_r = val_r0
        best_ep = 0
        best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(tr_rows)
        ep_losses, ep_cos = [], []
        for s in range(0, len(perm), batch_size):
            rr = perm[s : s + batch_size]
            if len(rr) < 8:
                continue
            ik_t = torch.from_numpy(ik_idx[rr]).to(device)
            smi_t = torch.from_numpy(smi_idx[rr]).to(device)
            out = model(
                mol_store["unimol"][ik_t],
                mol_store["ecfp4"][smi_t].float(),
                mol_store["rdkit"][smi_t],
                torch.from_numpy(dose[rr]).to(device),
                torch.from_numpy(time_h[rr]).to(device),
                torch.from_numpy(aligned["x0_norm"][rr]).to(device),
                torch.from_numpy(aligned["p0"][rr]).to(device),
                h_gtex=torch.from_numpy(aligned["h_gtex"][rr]).to(device),
            )
            ld = masked_transfer_loss(out["dx_hat"], dx_t_all[rr], mask_t, mol_store["W_progeny_t"])
            loss = ld["total"]
            if is_transfer:
                l2_bb = sum(0.5 * (p - bb_anchor[n]).pow(2).sum() for n, p in bb_named)
                l2_ad = sum(0.5 * (p - ad_anchor[n]).pow(2).sum() for n, p in ad_named)
                loss = loss + w_l2sp_bb * l2_bb + w_l2sp_ad * l2_ad
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_losses.append(float(ld["total"].item()))
            ep_cos.append(float(ld["l_cos"].item()))
        scheduler.step()

        vp = predict_model(model, va_rows, aligned, ik_idx, smi_idx, dose, time_h, mol_store, device)
        val_r = float(np.nanmean(_row_pearson_masked(dx_true[va_rows], vp, mask_np)))
        history.append({
            "epoch": ep,
            "train_loss": round(float(np.mean(ep_losses)), 4),
            "train_cos_loss": round(float(np.mean(ep_cos)), 4),
            "val_all978_r": round(val_r, 4),
        })
        if val_r > best_r + 1e-4:
            best_r = val_r
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if ep >= 8 and no_imp >= patience:
                break

    model.load_state_dict(best_state)
    return model, {"best_epoch": best_ep, "val_r_ep0": round(val_r0, 4), "best_val_r": round(best_r, 4), "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[stage2] Device: {torch.cuda.get_device_name(device) if torch.cuda.is_available() else 'cpu'}", flush=True)

    obs = pd.read_parquet(DATA_DIR / "rptec_obs.parquet")
    x0_978 = np.load(DATA_DIR / "rptec_X0_978.npy").astype(np.float32)
    dx_978 = np.load(DATA_DIR / "rptec_dX_978.npy").astype(np.float32)
    mask_978 = np.load(DATA_DIR / "measured_mask_978.npy").astype(bool)

    mol_store = load_rptec_mol_store(device)
    ik_idx = np.array([mol_store["ik_to_idx"][str(x)] for x in obs["inchikey_14"]], dtype=np.int64)
    smi_idx = np.array([mol_store["smi_to_idx"][str(x)] for x in obs["canonical_smiles"]], dtype=np.int64)
    dose = obs["dose_uM"].to_numpy(dtype=np.float32)
    time_h = obs["time_h"].to_numpy(dtype=np.float32)

    # Create or load 5-fold splits
    split_path = RENCURE_ROOT / "splits/rptec_5fold_drug_splits.json"
    folds = make_5fold_splits(obs, seed=2026)
    split_path.write_text(json.dumps(folds, indent=2))
    print(f"[stage2] Saved 5-fold drug-disjoint splits -> {split_path} (n={len(obs)}, drugs={obs['inchikey_14'].nunique()})", flush=True)

    ckpt_dir = RENCURE_ROOT / "outputs/checkpoints"

    # Load Old RenCure (Exam 1 Step A2, 5 seeds) & Stage 1 Full-LINCS (5 seeds)
    old_ckpts = [torch.load(ckpt_dir / f"exam1_seed{s}_stepA2.pt", map_location="cpu", weights_only=False) for s in args.seeds]
    s1_ckpts = [torch.load(ckpt_dir / f"stage1_fulllincs_seed{s}.pt", map_location="cpu", weights_only=False) for s in args.seeds]

    aligned_old = prepare_aligned_inputs(x0_978, mask_978, old_ckpts[0], device)
    aligned_s1 = prepare_aligned_inputs(x0_978, mask_978, s1_ckpts[0], device)
    print("[stage2] RPTEC->GTEx alignment info:", json.dumps(aligned_s1["align_info"]), flush=True)

    # Zero-shot predictions for Old RenCure & Stage 1 Full-LINCS
    all_rows = np.arange(len(obs))
    preds_old = []
    for ck in old_ckpts:
        m = RenalPerturbNetCore(StageAConfig(**ck["cfg"]), cell_centroids=ck["cell_centroids"]).to(device)
        m.load_state_dict(ck["state_dict"])
        preds_old.append(predict_model(m, all_rows, aligned_old, ik_idx, smi_idx, dose, time_h, mol_store, device))
    oof_old = np.mean(np.stack(preds_old, axis=0), axis=0)

    preds_s1 = []
    s1_models = []
    for ck in s1_ckpts:
        m = RenalPerturbNetCore(StageAConfig(**ck["cfg"]), cell_centroids=ck["cell_centroids"]).to(device)
        m.load_state_dict(ck["state_dict"])
        s1_models.append(m)
        preds_s1.append(predict_model(m, all_rows, aligned_s1, ik_idx, smi_idx, dose, time_h, mol_store, device))
    oof_s1 = np.mean(np.stack(preds_s1, axis=0), axis=0)

    # 1) Train Mean & 2) Ridge Scratch OOF
    oof_mean = np.zeros_like(dx_978)
    oof_ridge = np.zeros_like(dx_978)
    X_ridge = np.concatenate([
        mol_store["ecfp4_np"][smi_idx],
        mol_store["rdkit_np"][smi_idx],
        np.log10(np.clip(dose, 1e-4, 1e5))[:, None],
        np.log2(np.clip(time_h, 1e-2, 100.0) / 24.0)[:, None],
    ], axis=1).astype(np.float32)

    for f in folds:
        tr, va, te = np.array(f["train_idx"]), np.array(f["val_idx"]), np.array(f["test_idx"])
        trv = np.concatenate([tr, va])
        oof_mean[te] = dx_978[trv].mean(axis=0, keepdims=True)
        best_alpha, best_vr = 100.0, -1e9
        for alpha in [10.0, 100.0, 500.0, 2000.0]:
            rg = Ridge(alpha=alpha)
            rg.fit(X_ridge[tr], dx_978[tr])
            pv = rg.predict(X_ridge[va])
            vr = float(np.nanmean(_row_pearson_masked(dx_978[va], pv, mask_978)))
            if vr > best_vr:
                best_vr = vr; best_alpha = alpha
        rg = Ridge(alpha=best_alpha)
        rg.fit(X_ridge[trv], dx_978[trv])
        oof_ridge[te] = rg.predict(X_ridge[te])

    # 5) Scratch & 6) Stage 2 Transfer 5-fold x 5-seed OOF
    oof_scratch = np.zeros_like(dx_978)
    oof_transfer = np.zeros_like(dx_978)
    transfer_curves = []
    t_start = time.time()

    for f in folds:
        fi = f["fold"]
        tr, va, te = np.array(f["train_idx"]), np.array(f["val_idx"]), np.array(f["test_idx"])
        p_sc_seeds, p_tr_seeds = [], []
        for si, seed in enumerate(args.seeds):
            # Scratch
            rand_core = RenalPerturbNetCore(StageAConfig(**s1_ckpts[si]["cfg"]))
            m_sc, _ = train_transfer_or_scratch(
                rand_core, tr, va, aligned_s1, dx_978, mask_978,
                ik_idx, smi_idx, dose, time_h, mol_store, seed + fi * 100, device,
                is_transfer=False, max_epochs=60, patience=12, batch_size=128,
            )
            p_sc_seeds.append(predict_model(m_sc, te, aligned_s1, ik_idx, smi_idx, dose, time_h, mol_store, device))

            # Transfer from Stage 1
            m_tr, info_tr = train_transfer_or_scratch(
                s1_models[si], tr, va, aligned_s1, dx_978, mask_978,
                ik_idx, smi_idx, dose, time_h, mol_store, seed + fi * 100, device,
                is_transfer=True, max_epochs=60, patience=12, batch_size=128,
            )
            p_tr_seeds.append(predict_model(m_tr, te, aligned_s1, ik_idx, smi_idx, dose, time_h, mol_store, device))
            if si == 0:
                transfer_curves.append({"fold": fi, **info_tr})

        oof_scratch[te] = np.mean(np.stack(p_sc_seeds, axis=0), axis=0)
        oof_transfer[te] = np.mean(np.stack(p_tr_seeds, axis=0), axis=0)
        r_s = float(np.nanmean(_row_pearson_masked(dx_978[te], oof_scratch[te], mask_978)))
        r_0 = float(np.nanmean(_row_pearson_masked(dx_978[te], oof_s1[te], mask_978)))
        r_t = float(np.nanmean(_row_pearson_masked(dx_978[te], oof_transfer[te], mask_978)))
        print(f"[stage2] fold={fi} (n_te={len(te)}) | s1_zs={r_0:.4f} | scratch={r_s:.4f} | transfer={r_t:.4f}", flush=True)

    print(f"[stage2] 5-fold x 5-seed OOF completed in {time.time()-t_start:.1f}s", flush=True)

    # Train final deployment 5-seed checkpoints (90% train / 10% val across all RPTEC compounds)
    groups = obs["inchikey_14"].astype(str).to_numpy()
    gss_full = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=2026)
    tr_full, va_full = next(gss_full.split(obs, groups=groups))
    deploy_info = []
    for si, seed in enumerate(args.seeds):
        m_dep, info_dep = train_transfer_or_scratch(
            s1_models[si], tr_full, va_full, aligned_s1, dx_978, mask_978,
            ik_idx, smi_idx, dose, time_h, mol_store, seed, device,
            is_transfer=True, max_epochs=60, patience=12, batch_size=128,
        )
        ck_out = ckpt_dir / f"stage2_rptec_transfer_full_seed{seed}.pt"
        torch.save({
            "cfg": s1_ckpts[si]["cfg"],
            "state_dict": m_dep.state_dict(),
            "cell_centroids": s1_ckpts[si]["cell_centroids"],
            "x0_mean": s1_ckpts[si]["x0_mean"],
            "x0_std": s1_ckpts[si]["x0_std"],
            "align_info": aligned_s1["align_info"],
            "best_epoch": info_dep["best_epoch"],
            "val_r_ep0": info_dep["val_r_ep0"],
            "best_val_r": info_dep["best_val_r"],
            "history": info_dep["history"],
        }, ck_out)
        deploy_info.append({"seed": seed, "best_epoch": info_dep["best_epoch"], "val_r_ep0": info_dep["val_r_ep0"], "best_val_r": info_dep["best_val_r"]})

    # Benchmark table across strata
    Wp = mol_store["W_progeny"]
    norm_med = float(obs["pert_norm_978"].median())
    m_active = np.where((obs["qc_replicate_corr_978"].fillna(-1.0) >= 0.4).to_numpy() | (obs["pert_norm_978"].to_numpy() >= norm_med))[0]
    m_rep04 = np.where((obs["qc_replicate_corr_978"].fillna(-1.0) >= 0.4).to_numpy())[0]
    m_lincs_seen = np.where(obs["in_lincs_flag"].to_numpy(dtype=bool))[0]
    m_novel = np.where(~obs["in_lincs_flag"].to_numpy(dtype=bool))[0]

    methods = [
        ("Train Mean Baseline", oof_mean),
        ("Ridge Regression (Scratch)", oof_ridge),
        ("Old RenCure (Exam 1 Zero-Shot)", oof_old),
        ("Stage 1 Full-LINCS (Zero-Shot)", oof_s1),
        ("RenCure From-Scratch (5-Seed)", oof_scratch),
        ("RenCure 3-Stage (Transfer, 5-Seed)", oof_transfer),
    ]
    rows_out = []
    for name, pred in methods:
        all_m = compute_metrics_dict(dx_978, pred, mask_978, Wp)
        act_m = compute_metrics_dict(dx_978, pred, mask_978, Wp, rows_sel=m_active)
        rep_m = compute_metrics_dict(dx_978, pred, mask_978, Wp, rows_sel=m_rep04)
        lnc_m = compute_metrics_dict(dx_978, pred, mask_978, Wp, rows_sel=m_lincs_seen)
        nov_m = compute_metrics_dict(dx_978, pred, mask_978, Wp, rows_sel=m_novel)
        rows_out.append({
            "model": name,
            "n_all": all_m["n"],
            "all978_r": all_m["all978_r"],
            "top100_r": all_m["top100_r"],
            "sign_acc": all_m["sign_acc"],
            "progeny_r": all_m["progeny_r"],
            "rmse": all_m["rmse"],
            "active_n": act_m["n"],
            "active_all978_r": act_m["all978_r"],
            "active_top100_r": act_m["top100_r"],
            "rep04_n": rep_m["n"],
            "rep04_all978_r": rep_m["all978_r"],
            "lincs_seen_n": lnc_m["n"],
            "lincs_seen_all978_r": lnc_m["all978_r"],
            "novel_n": nov_m["n"],
            "novel_all978_r": nov_m["all978_r"],
        })
    bench_df = pd.DataFrame(rows_out)
    out_csv = RENCURE_ROOT / "outputs/tables/stage2_rptec_benchmark.csv"
    bench_df.to_csv(out_csv, index=False)

    # Save OOF arrays for Stage 3
    oof_npz = RENCURE_ROOT / "outputs/predictions/rptec_oof_978_preds.npz"
    np.savez_compressed(
        oof_npz,
        oof_mean=oof_mean,
        oof_ridge=oof_ridge,
        oof_old=oof_old,
        oof_s1=oof_s1,
        oof_scratch=oof_scratch,
        oof_transfer=oof_transfer,
        x0_rna_aligned=aligned_s1["x0_rna_aligned"],
        x0_rna_z=aligned_s1["x0_rna_z"],
    )

    rep_mean = float(obs["qc_replicate_corr_978"].dropna().mean())
    rep_med = float(obs["qc_replicate_corr_978"].dropna().median())
    summary = {
        "n_conditions": int(len(obs)),
        "n_unique_drugs": int(obs["inchikey_14"].nunique()),
        "n_lincs_seen_drugs": int(obs[obs["in_lincs_flag"]]["inchikey_14"].nunique()),
        "n_novel_drugs": int(obs[~obs["in_lincs_flag"]]["inchikey_14"].nunique()),
        "replicate_corr_978_mean": round(rep_mean, 4),
        "replicate_corr_978_median": round(rep_med, 4),
        "align_info": aligned_s1["align_info"],
        "deploy_info": deploy_info,
        "fold_curves_seed42": transfer_curves,
    }
    (RENCURE_ROOT / "outputs/logs/stage2_rptec_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[stage2] Replicate ceiling mean={rep_mean:.4f}, median={rep_med:.4f}")
    print(bench_df.to_string(index=False))


if __name__ == "__main__":
    main()
