#!/usr/bin/env python3
"""Stage 3: Expand 978 landmark perturbations -> 1,134 non-landmark core renal genes (2,112 total).

Tests 3 expansion methods on strictly drug-disjoint 5-fold RPTEC/TERT1 OOF:
  A. Linear Ridge Delta Baseline (RPTEC train-fold dX_978 -> dX_1134)
  B. Frozen GTEx v8 Stage B CoreGeneTranslator (Zero-Shot, 5-seed Ensemble)
  C. Perturbation-Calibrated Stage 3 Translator (GTEx v8 CoreGeneTranslator + L2-SP delta fine-tuning, 5-seed)

Evaluates BOTH:
  - Oracle Expansion (True dX_978 -> Pred dX_1134)
  - Full End-to-End (Drug SMILES + Dose + Time + Basal RPTEC -> Pred dX_978 -> Pred dX_1134 -> 2,112 Genes)
Also saves final 5-seed deployment checkpoints: stage3_renal_expand_seed{42..46}.pt.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
DATA_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/human_kidney_perturb")
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model import CoreGeneTranslator
from src.data.features import LANDMARK_DIM
from src.models.stage_a_trainer import set_seed


def _row_pearson_mask(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = yt[:, mask].astype(np.float64)
    b = yp[:, mask].astype(np.float64)
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    return np.sum(ac * bc, axis=1) / np.maximum(np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1), 1e-12)


def _col_pearson_mask(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = yt[:, mask].astype(np.float64)
    b = yp[:, mask].astype(np.float64)
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    num = np.sum(ac * bc, axis=0)
    den = np.linalg.norm(ac, axis=0) * np.linalg.norm(bc, axis=0)
    valid = den > 1e-12
    return num[valid] / den[valid]


def eval_delta_metrics(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    sr = _row_pearson_mask(yt, yp, mask)
    gr = _col_pearson_mask(yt, yp, mask)
    am = yt[:, mask].astype(np.float64)
    bm = yp[:, mask].astype(np.float64)
    k = min(100, am.shape[1])
    top_idx = np.argsort(np.abs(am), axis=1)[:, -k:]
    ra = np.arange(len(am))[:, None]
    at = am[ra, top_idx]; bt = bm[ra, top_idx]
    atc = at - at.mean(axis=1, keepdims=True); btc = bt - bt.mean(axis=1, keepdims=True)
    top_r = np.sum(atc * btc, axis=1) / np.maximum(np.linalg.norm(atc, axis=1) * np.linalg.norm(btc, axis=1), 1e-12)
    sign_acc = np.mean(np.sign(at) == np.sign(bt), axis=1)
    rmse = float(np.sqrt(np.mean((am - bm) ** 2)))
    return {
        "sample_r": round(float(np.nanmean(sr)), 4),
        "gene_r": round(float(np.nanmean(gr)), 4),
        "top100_r": round(float(np.nanmean(top_r)), 4),
        "sign_acc": round(float(np.nanmean(sign_acc)), 4),
        "rmse": round(rmse, 4),
    }


def extract_core_from_stageb_ckpt(ck: dict, device: torch.device) -> Tuple[CoreGeneTranslator, np.ndarray, np.ndarray, np.ndarray]:
    n_nonlm = len(ck["tgt_idx"])
    core = CoreGeneTranslator(in_dim=LANDMARK_DIM, out_dim=n_nonlm).to(device)
    sd_core = {k[len("core."):]: v for k, v in ck["state_dict"].items() if k.startswith("core.")}
    core.load_state_dict(sd_core, strict=True)
    core.eval()
    rna_mean = ck["rna_mean"].ravel().astype(np.float32)
    rna_std = np.maximum(ck["rna_std"].ravel().astype(np.float32), 1e-6)
    lm_valid = ck["lm_valid"].ravel().astype(np.float32)
    return core, rna_mean, rna_std, lm_valid


@torch.no_grad()
def predict_core_delta(
    core: CoreGeneTranslator,
    x0_rna_z: np.ndarray,
    dx_978: np.ndarray,
    rna_std: np.ndarray,
    lm_valid: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    scale_mul: Optional[torch.Tensor] = None,
) -> np.ndarray:
    core.eval()
    n = len(dx_978)
    out = np.empty((n, 1134), dtype=np.float32)
    std_t = torch.from_numpy(rna_std).to(device)
    lm_t = torch.from_numpy(lm_valid).to(device)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        x0_t = torch.from_numpy(x0_rna_z[s:e]).to(device)
        dx_t = torch.from_numpy(dx_978[s:e]).to(device)
        dx_z = (dx_t / std_t) * lm_t
        y0, _ = core(x0_t)
        y1, _ = core(x0_t + dx_z)
        dy = y1 - y0
        if scale_mul is not None:
            dy = dy * scale_mul
        out[s:e] = dy.cpu().numpy()
    return out


class Stage3DeltaCalibrated(nn.Module):
    """GTEx v8 CoreGeneTranslator with lightweight delta-space calibration adapter (L2-SP regularized)."""

    def __init__(self, base_core: CoreGeneTranslator, out_dim: int = 1134, in_dim: int = 978) -> None:
        super().__init__()
        self.core = copy.deepcopy(base_core)
        self.gamma_out = nn.Parameter(torch.ones(out_dim, dtype=torch.float32))
        self.delta_res = nn.Linear(in_dim, out_dim, bias=True)
        nn.init.zeros_(self.delta_res.weight)
        nn.init.zeros_(self.delta_res.bias)

    def forward_delta(self, x0_z: torch.Tensor, dx_978: torch.Tensor, rna_std: torch.Tensor, lm_valid: torch.Tensor) -> torch.Tensor:
        dx_z = (dx_978 / rna_std) * lm_valid
        y0, _ = self.core(x0_z)
        y1, _ = self.core(x0_z + dx_z)
        dy_gtex = y1 - y0
        g = torch.clamp(self.gamma_out, min=0.05, max=5.0)
        return g.unsqueeze(0) * dy_gtex + self.delta_res(dx_978 * lm_valid)


@torch.no_grad()
def predict_stage3_cal(
    model: Stage3DeltaCalibrated,
    x0_rna_z: np.ndarray,
    dx_978: np.ndarray,
    rna_std: np.ndarray,
    lm_valid: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    n = len(dx_978)
    out = np.empty((n, 1134), dtype=np.float32)
    std_t = torch.from_numpy(rna_std).to(device)
    lm_t = torch.from_numpy(lm_valid).to(device)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        x0_t = torch.from_numpy(x0_rna_z[s:e]).to(device)
        dx_t = torch.from_numpy(dx_978[s:e]).to(device)
        out[s:e] = model.forward_delta(x0_t, dx_t, std_t, lm_t).cpu().numpy()
    return out


def train_stage3_cal(
    base_core: CoreGeneTranslator,
    x0_rna_z: np.ndarray,
    dx_978: np.ndarray,
    dx_1134: np.ndarray,
    mask_1134: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    rna_std: np.ndarray,
    lm_valid: np.ndarray,
    seed: int,
    device: torch.device,
    max_epochs: int = 45,
    patience: int = 10,
    batch_size: int = 128,
) -> Tuple[Stage3DeltaCalibrated, Dict]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = Stage3DeltaCalibrated(base_core).to(device)
    core_params = [(n, p) for n, p in model.core.named_parameters()]
    anchor = {n: p.detach().clone() for n, p in core_params}

    opt = torch.optim.AdamW([
        {"params": [p for _, p in core_params], "lr": 5e-5, "weight_decay": 1e-2},
        {"params": [model.gamma_out, *model.delta_res.parameters()], "lr": 5e-4, "weight_decay": 5e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-6)

    std_t = torch.from_numpy(rna_std).to(device)
    lm_t = torch.from_numpy(lm_valid).to(device)
    mask_t = torch.from_numpy(mask_1134.astype(bool)).to(device)
    x0_all = torch.from_numpy(x0_rna_z).to(device)
    dx9_all = torch.from_numpy(dx_978).to(device)
    dx11_all = torch.from_numpy(dx_1134).to(device)

    vp0 = predict_stage3_cal(model, x0_rna_z[va], dx_978[va], rna_std, lm_valid, device)
    best_r = float(np.nanmean(_row_pearson_mask(dx_1134[va], vp0, mask_1134)))
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), batch_size):
            rr = perm[s : s + batch_size]
            if len(rr) < 8:
                continue
            pred = model.forward_delta(x0_all[rr], dx9_all[rr], std_t, lm_t)
            pm = pred[:, mask_t]; tm = dx11_all[rr][:, mask_t]
            l_reg = F.smooth_l1_loss(pm, tm, beta=0.3)
            pc = pm - pm.mean(dim=1, keepdim=True)
            tc = tm - tm.mean(dim=1, keepdim=True)
            l_cos = (1.0 - F.cosine_similarity(pc, tc, dim=1)).mean()
            l2sp = 0.01 * sum(0.5 * (p - anchor[n]).pow(2).sum() for n, p in core_params)
            loss = l_reg + 0.75 * l_cos + l2sp
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        vp = predict_stage3_cal(model, x0_rna_z[va], dx_978[va], rna_std, lm_valid, device)
        vr = float(np.nanmean(_row_pearson_mask(dx_1134[va], vp, mask_1134)))
        if vr > best_r + 1e-4:
            best_r = vr; best_ep = ep; best_state = copy.deepcopy(model.state_dict()); no_imp = 0
        else:
            no_imp += 1
            if ep >= 8 and no_imp >= patience:
                break

    model.load_state_dict(best_state)
    return model, {"best_epoch": best_ep, "best_val_r": round(best_r, 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    obs = pd.read_parquet(DATA_DIR / "rptec_obs.parquet")
    dx_978 = np.load(DATA_DIR / "rptec_dX_978.npy").astype(np.float32)
    dx_1134 = np.load(DATA_DIR / "rptec_dX_1134.npy").astype(np.float32)
    mask_978 = np.load(DATA_DIR / "measured_mask_978.npy").astype(bool)
    mask_1134 = np.load(DATA_DIR / "measured_mask_1134.npy").astype(bool)
    folds = json.loads((RENCURE_ROOT / "splits/rptec_5fold_drug_splits.json").read_text())
    oof9 = np.load(RENCURE_ROOT / "outputs/predictions/rptec_oof_978_preds.npz")
    x0_rna_z = oof9["x0_rna_z"].astype(np.float32)

    ckpt_dir = RENCURE_ROOT / "outputs/checkpoints"
    cores, rna_means, rna_stds, lm_valids = [], [], [], []
    for s in args.seeds:
        ck = torch.load(ckpt_dir / f"stageB_gse92743_b1b2_seed{s}.pt", map_location="cpu", weights_only=False)
        c, rm, rs, lv = extract_core_from_stageb_ckpt(ck, device)
        cores.append(c); rna_means.append(rm); rna_stds.append(rs); lm_valids.append(lv)

    # ---- PART 1: ORACLE EXPANSION (True dX_978 -> Pred dX_1134) ----
    # Method A: Ridge delta baseline
    ora_ridge = np.zeros_like(dx_1134)
    # Method B: Frozen GTEx v8 CoreGeneTranslator (zero-shot)
    ora_gtex_zs = np.mean(np.stack([
        predict_core_delta(cores[i], x0_rna_z, dx_978, rna_stds[i], lm_valids[i], device)
        for i in range(len(args.seeds))
    ], axis=0), axis=0)
    # Method C: Perturbation-Calibrated Stage 3 (L2-SP fine-tuned on train-fold ONLY)
    ora_cal = np.zeros_like(dx_1134)

    # Also compute End-to-End predictions using each 978 model + Stage 3 methods!
    e2e_old_1134 = np.mean(np.stack([
        predict_core_delta(cores[i], x0_rna_z, oof9["oof_old"], rna_stds[i], lm_valids[i], device)
        for i in range(len(args.seeds))
    ], axis=0), axis=0)
    e2e_s1_1134 = np.zeros_like(dx_1134)
    e2e_sc_1134 = np.zeros_like(dx_1134)
    e2e_tr_1134 = np.zeros_like(dx_1134)

    t0 = time.time()
    for f in folds:
        fi = f["fold"]
        tr, va, te = np.array(f["train_idx"]), np.array(f["val_idx"]), np.array(f["test_idx"])
        trv = np.concatenate([tr, va])

        # Ridge baseline
        best_a, best_vr = 1000.0, -1e9
        X_tr9 = dx_978[tr][:, mask_978]; X_va9 = dx_978[va][:, mask_978]
        for a in [10.0, 100.0, 500.0, 2000.0, 5000.0]:
            rg = Ridge(alpha=a); rg.fit(X_tr9, dx_1134[tr])
            vr = float(np.nanmean(_row_pearson_mask(dx_1134[va], rg.predict(X_va9), mask_1134)))
            if vr > best_vr:
                best_vr = vr; best_a = a
        rg = Ridge(alpha=best_a); rg.fit(dx_978[trv][:, mask_978], dx_1134[trv])
        ora_ridge[te] = rg.predict(dx_978[te][:, mask_978])

        # Method C (5 seeds)
        p_ora_c, p_s1_c, p_sc_c, p_tr_c = [], [], [], []
        for si, seed in enumerate(args.seeds):
            m_cal, _ = train_stage3_cal(
                cores[si], x0_rna_z, dx_978, dx_1134, mask_1134,
                tr, va, rna_stds[si], lm_valids[si], seed + fi * 100, device,
            )
            p_ora_c.append(predict_stage3_cal(m_cal, x0_rna_z[te], dx_978[te], rna_stds[si], lm_valids[si], device))
            p_s1_c.append(predict_stage3_cal(m_cal, x0_rna_z[te], oof9["oof_s1"][te], rna_stds[si], lm_valids[si], device))
            p_sc_c.append(predict_stage3_cal(m_cal, x0_rna_z[te], oof9["oof_scratch"][te], rna_stds[si], lm_valids[si], device))
            p_tr_c.append(predict_stage3_cal(m_cal, x0_rna_z[te], oof9["oof_transfer"][te], rna_stds[si], lm_valids[si], device))
        ora_cal[te] = np.mean(np.stack(p_ora_c, axis=0), axis=0)
        e2e_s1_1134[te] = np.mean(np.stack(p_s1_c, axis=0), axis=0)
        e2e_sc_1134[te] = np.mean(np.stack(p_sc_c, axis=0), axis=0)
        e2e_tr_1134[te] = np.mean(np.stack(p_tr_c, axis=0), axis=0)
        print(f"[stage3] fold={fi} | ora_ridge={np.nanmean(_row_pearson_mask(dx_1134[te], ora_ridge[te], mask_1134)):.4f} | ora_gtex={np.nanmean(_row_pearson_mask(dx_1134[te], ora_gtex_zs[te], mask_1134)):.4f} | ora_cal={np.nanmean(_row_pearson_mask(dx_1134[te], ora_cal[te], mask_1134)):.4f}", flush=True)

    # Also test frozen GTEx v8 on end-to-end transfer 978
    e2e_tr_1134_gtex = np.mean(np.stack([
        predict_core_delta(cores[i], x0_rna_z, oof9["oof_transfer"], rna_stds[i], lm_valids[i], device)
        for i in range(len(args.seeds))
    ], axis=0), axis=0)

    print(f"[stage3] OOF completed in {time.time()-t0:.1f}s", flush=True)

    # Train final deployment 5-seed Stage 3 checkpoints
    groups = obs["inchikey_14"].astype(str).to_numpy()
    tr_full, va_full = next(GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=2026).split(obs, groups=groups))
    for si, seed in enumerate(args.seeds):
        m_dep, info_dep = train_stage3_cal(
            cores[si], x0_rna_z, dx_978, dx_1134, mask_1134,
            tr_full, va_full, rna_stds[si], lm_valids[si], seed, device,
        )
        torch.save({
            "state_dict": m_dep.state_dict(),
            "rna_mean": rna_means[si],
            "rna_std": rna_stds[si],
            "lm_valid": lm_valids[si],
            "info": info_dep,
        }, ckpt_dir / f"stage3_renal_expand_seed{seed}.pt")

    # Build comprehensive benchmark table
    y_2112 = np.concatenate([dx_978, dx_1134], axis=1)
    m_2112 = np.concatenate([mask_978, mask_1134], axis=0)

    rows = []
    for nm, yp in [
        ("Oracle: Ridge Delta (978->1134)", ora_ridge),
        ("Oracle: GTEx v8 Translator Zero-Shot (978->1134)", ora_gtex_zs),
        ("Oracle: Perturb-Calibrated Stage 3 (978->1134)", ora_cal),
    ]:
        met = eval_delta_metrics(dx_1134, yp, mask_1134)
        rows.append({"track": "oracle_expansion_1134", "model": nm, "n_genes": int(mask_1134.sum()), **met})

    e2e_configs = [
        ("Old RenCure Zero-Shot + GTEx Stage B", oof9["oof_old"], e2e_old_1134),
        ("Stage 1 Full-LINCS Zero-Shot + Stage 3", oof9["oof_s1"], e2e_s1_1134),
        ("RenCure From-Scratch + Stage 3", oof9["oof_scratch"], e2e_sc_1134),
        ("RenCure 3-Stage + GTEx Stage B Zero-Shot", oof9["oof_transfer"], e2e_tr_1134_gtex),
        ("RenCure 3-Stage End-to-End (Calibrated)", oof9["oof_transfer"], e2e_tr_1134),
    ]
    for nm, p9, p11 in e2e_configs:
        met11 = eval_delta_metrics(dx_1134, p11, mask_1134)
        rows.append({"track": "end2end_unmeasured_1134", "model": nm, "n_genes": int(mask_1134.sum()), **met11})
        p2112 = np.concatenate([p9, p11], axis=1)
        met21 = eval_delta_metrics(y_2112, p2112, m_2112)
        rows.append({"track": "end2end_all_2112", "model": nm, "n_genes": int(m_2112.sum()), **met21})

    df_out = pd.DataFrame(rows)
    out_csv = RENCURE_ROOT / "outputs/tables/stage3_end2end_2112_benchmark.csv"
    df_out.to_csv(out_csv, index=False)

    np.savez_compressed(
        RENCURE_ROOT / "outputs/predictions/rptec_oof_2112_preds.npz",
        ora_ridge=ora_ridge,
        ora_gtex_zs=ora_gtex_zs,
        ora_cal=ora_cal,
        e2e_old_1134=e2e_old_1134,
        e2e_s1_1134=e2e_s1_1134,
        e2e_sc_1134=e2e_sc_1134,
        e2e_tr_1134_gtex=e2e_tr_1134_gtex,
        e2e_tr_1134=e2e_tr_1134,
    )

    rep1134_mean = float(obs["qc_replicate_corr_1134"].dropna().mean())
    rep1134_med = float(obs["qc_replicate_corr_1134"].dropna().median())
    summary = {
        "measured_978": int(mask_978.sum()),
        "measured_1134": int(mask_1134.sum()),
        "measured_2112": int(m_2112.sum()),
        "replicate_corr_1134_mean": round(rep1134_mean, 4),
        "replicate_corr_1134_median": round(rep1134_med, 4),
    }
    (RENCURE_ROOT / "outputs/logs/stage3_end2end_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[stage3] 1,134-gene Replicate ceiling mean={rep1134_mean:.4f}, median={rep1134_med:.4f}")
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
