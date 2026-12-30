#!/usr/bin/env python3
"""
Replay 5-seed Stage 2 training loop (exact 13_train_stage2_v2.py seeds 42..46)
strictly in-memory (NO checkpoint writes!) to record per-epoch train_loss,
val_loss, train_r2, and val_r2 into stage2_holdout_training_history.json
so Fig. S1 rows 1/2/3 are strictly unified as (Loss, Global ΔR²).
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path("/public/home/dongb/RenalPerturbNet")
RENCURE_ROOT = ROOT / "RenCure"
CKPT_DIR = RENCURE_ROOT / "outputs/checkpoints"
RPTEC_DIR = ROOT / "data/processed/human_kidney_perturb"
PROC_GTEX_DIR = ROOT / "data/processed/gse92743_gtex_paired"
RENCURE_CACHE = RENCURE_ROOT / "cache"

EVAL_TABLES = ROOT / "results/rencure_evaluation/tables"

sys.path.insert(0, str(RENCURE_ROOT))
from scripts.model import (
    GTExCellStateEncoder,
    RenalPerturbNetCore,
    RenalTransferModelV2,
    ReversePlatformCalibrator,
    StageAConfig,
)
import random
def set_seed(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

spec = importlib.util.spec_from_file_location("train_s2_v2", RENCURE_ROOT / "scripts/13_train_stage2_v2.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

SEEDS = [42, 43, 44, 45, 46]


def global_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true.astype(np.float64).ravel()
    yp = y_pred.astype(np.float64).ravel()
    return 1.0 - float(np.sum((yt - yp) ** 2)) / max(float(np.sum((yt - yt.mean()) ** 2)), 1e-12)


def replay_seed(
    seed: int,
    rptec_obs: pd.DataFrame,
    split: dict,
    x0_978: np.ndarray,
    dx_978: np.ndarray,
    mask_978: np.ndarray,
    mol_rptec: dict,
    replay_ecfp: np.ndarray,
    replay_dose: np.ndarray,
    ho_ecfp: np.ndarray,
    ho_dose: np.ndarray,
    gtex_kid_mean: np.ndarray,
    gtex_enc: GTExCellStateEncoder,
    rev_cal: ReversePlatformCalibrator,
    p0_cache: dict,
    W_prog_np: np.ndarray,
    device: torch.device,
) -> dict:
    set_seed(seed)
    rng = np.random.default_rng(seed)

    ck1 = torch.load(CKPT_DIR / f"stage1_fulllincs_seed{seed}.pt", map_location="cpu", weights_only=False)
    cb = torch.load(CKPT_DIR / f"stageB_gse92743_b1b2_seed{seed}.pt", map_location="cpu", weights_only=False)
    sd1 = ck1["state_dict"]
    core1 = RenalPerturbNetCore(
        StageAConfig(**ck1["cfg"]),
        cell_centroids=ck1["cell_centroids"],
        coexpr_basis=sd1["coexpr_basis"].numpy(),
        grn_prior=sd1["grn_prior"].numpy(),
    ).to(device)
    core1.load_state_dict(sd1, strict=True)
    core1.eval()
    for p in core1.parameters():
        p.requires_grad = False

    aligned = m.build_aligned_rptec_inputs(x0_978, mask_978, ck1, cb, gtex_kid_mean, gtex_enc, rev_cal, p0_cache, device)

    ik_map = {str(k): i for i, k in enumerate(mol_rptec["inchikey_14"])}
    smi_map = {str(s): i for i, s in enumerate(mol_rptec["smiles"])}
    ik_idx = np.array([ik_map[str(k)] for k in rptec_obs["inchikey_14"]], dtype=np.int64)
    smi_idx = np.array([smi_map[str(s)] for s in rptec_obs["canonical_smiles"]], dtype=np.int64)
    dose = rptec_obs["dose_uM"].to_numpy(dtype=np.float32)
    time_h = rptec_obs["time_h"].to_numpy(dtype=np.float32)

    tr_rows = np.array(split["train_idx"], dtype=np.int64)
    va_rows = np.array(split["val_idx"], dtype=np.int64)

    l2_all = np.linalg.norm(dx_978[:, mask_978], axis=1)
    q90 = float(np.quantile(l2_all[tr_rows], 0.90))
    sw_all = np.where(l2_all > q90, 0.35, 1.0).astype(np.float32)

    rptec_x0_mean = aligned["x0_norm"][tr_rows].mean(axis=0, keepdims=True).astype(np.float32)
    rptec_p0_mean = aligned["p0"][tr_rows].mean(axis=0, keepdims=True).astype(np.float32)
    rptec_hg_mean = aligned["h_gtex"][tr_rows].mean(axis=0, keepdims=True).astype(np.float32)

    panel_npz = np.load(m.BENCH_CACHE / "cell_specificity_panel.npz", allow_pickle=True)
    hg_cache = np.load(RENCURE_CACHE / "gtex_cell_context_cache.npz", allow_pickle=True)
    cnames = panel_npz["cell_names"].astype(str).tolist()
    ha1e_i = cnames.index("HA1E")
    x0_m = ck1["x0_mean"].ravel().astype(np.float32)
    x0_s = np.maximum(ck1["x0_std"].ravel().astype(np.float32), 1e-6)
    ha1e_x0_norm = np.clip((panel_npz["basal_X0_l3_978"][ha1e_i : ha1e_i + 1].astype(np.float32) - x0_m[None, :]) / x0_s[None, :], -10.0, 10.0).astype(np.float32)
    ha1e_p0 = p0_cache["panel_p0"][ha1e_i : ha1e_i + 1].astype(np.float32)
    ha1e_hg = hg_cache["panel_hg"][ha1e_i : ha1e_i + 1].astype(np.float32)

    unimol_r = torch.from_numpy(mol_rptec["emb_512"].astype(np.float32)).to(device)
    ecfp4_r = torch.from_numpy(mol_rptec["ecfp4"].astype(np.float32)).to(device)
    rdkit_r = torch.from_numpy(mol_rptec["rdkit_z"].astype(np.float32)).to(device)
    dx_t_all = torch.from_numpy(dx_978.astype(np.float32)).to(device)
    sw_t_all = torch.from_numpy(sw_all).to(device)
    mask_t = torch.from_numpy(mask_978.astype(bool)).to(device)
    W_prog_t = torch.from_numpy(W_prog_np.astype(np.float32)).to(device)

    rep_ecfp_t = torch.from_numpy(replay_ecfp).to(device)
    rep_dose_t = torch.from_numpy(replay_dose).to(device)
    ho_ecfp_t = torch.from_numpy(ho_ecfp).to(device)
    ho_dose_t = torch.from_numpy(ho_dose).to(device)

    x0_rptec_t = torch.from_numpy(rptec_x0_mean).to(device)
    p0_rptec_t = torch.from_numpy(rptec_p0_mean).to(device)
    hg_rptec_t = torch.from_numpy(rptec_hg_mean).to(device)
    x0_ha1e_t = torch.from_numpy(ha1e_x0_norm).to(device)
    p0_ha1e_t = torch.from_numpy(ha1e_p0).to(device)
    hg_ha1e_t = torch.from_numpy(ha1e_hg).to(device)

    with torch.no_grad():
        N_ho = len(ho_ecfp)
        z_uni = torch.zeros((N_ho, 512), device=device)
        z_rdk = torch.zeros((N_ho, 20), device=device)
        t24 = torch.full((N_ho,), 24.0, device=device)
        ho_s1_pred = core1(
            z_uni, ho_ecfp_t, z_rdk, ho_dose_t, t24,
            x0_rptec_t.expand(N_ho, -1), p0_rptec_t.expand(N_ho, -1), h_gtex=hg_rptec_t.expand(N_ho, -1),
        )["dx_hat"].cpu().numpy()

    model = RenalTransferModelV2(core1, adapter_rank=16, adapter_dropout=0.15, freeze_tier0=True).to(device)
    tiers = model.split_four_tier_params()
    t1_named, t2_named, t3_named = tiers["tier1"], tiers["tier2"], tiers["tier3"]
    t1_anchor = {n: p.detach().clone() for n, p in t1_named}
    t2_anchor = {n: p.detach().clone() for n, p in t2_named}

    optimizer = torch.optim.AdamW([
        {"params": [p for _, p in t1_named], "lr": 5e-6, "weight_decay": 1e-2},
        {"params": [p for _, p in t2_named], "lr": 1e-5, "weight_decay": 1e-2},
        {"params": [p for _, p in t3_named], "lr": 3e-4, "weight_decay": 1e-3},
    ])
    max_epochs = 80
    batch_size = 128
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)

    alpha_rel, alpha_kd, alpha_rank = 0.40, 0.25, 0.35
    w_l2sp_t1, w_l2sp_t2, w_gamma, lam_beta, lam_ad = 0.75, 0.35, 0.03, 0.02, 0.03

    @torch.no_grad()
    def eval_rptec(rows: np.ndarray) -> np.ndarray:
        model.eval()
        preds = []
        for s in range(0, len(rows), 256):
            rr = rows[s : s + 256]
            ik_t = torch.from_numpy(ik_idx[rr]).to(device)
            smi_t = torch.from_numpy(smi_idx[rr]).to(device)
            p = model(
                unimol_r[ik_t], ecfp4_r[smi_t], rdkit_r[smi_t],
                torch.from_numpy(dose[rr]).to(device),
                torch.from_numpy(time_h[rr]).to(device),
                torch.from_numpy(aligned["x0_norm"][rr]).to(device),
                torch.from_numpy(aligned["p0"][rr]).to(device),
                h_gtex=torch.from_numpy(aligned["h_gtex"][rr]).to(device),
            )["dx_hat"].cpu().numpy()
            preds.append(p)
        return np.concatenate(preds, axis=0)

    @torch.no_grad()
    def eval_heldout_clinical():
        model.eval()
        N_ho = len(ho_ecfp)
        z_uni = torch.zeros((N_ho, 512), device=device)
        z_rdk = torch.zeros((N_ho, 20), device=device)
        t24 = torch.full((N_ho,), 24.0, device=device)
        ho_s2 = model(
            z_uni, ho_ecfp_t, z_rdk, ho_dose_t, t24,
            x0_rptec_t.expand(N_ho, -1), p0_rptec_t.expand(N_ho, -1), h_gtex=hg_rptec_t.expand(N_ho, -1),
        )["dx_hat"].cpu().numpy()
        return (
            m.mean_pairwise_cos_np(ho_s2),
            m.moa_spearman_retention_np(ho_s2, ho_s1_pred),
            float(ho_s2.std(axis=0).mean()),
            m.offset_ratio_np(ho_s2),
        )

    best_score = -1e9
    best_ep = 0
    fallback_pair = 1e9
    fallback_ep = 0
    history = []

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(tr_rows)
        for s in range(0, len(perm), batch_size):
            rr = perm[s : s + batch_size]
            if len(rr) < 16:
                continue
            B = len(rr)
            ik_t = torch.from_numpy(ik_idx[rr]).to(device)
            smi_t = torch.from_numpy(smi_idx[rr]).to(device)
            out_r = model(
                unimol_r[ik_t], ecfp4_r[smi_t], rdkit_r[smi_t],
                torch.from_numpy(dose[rr]).to(device),
                torch.from_numpy(time_h[rr]).to(device),
                torch.from_numpy(aligned["x0_norm"][rr]).to(device),
                torch.from_numpy(aligned["p0"][rr]).to(device),
                h_gtex=torch.from_numpy(aligned["h_gtex"][rr]).to(device),
            )
            l_sup = m.rptec_supervised_loss(out_r["dx_hat"], dx_t_all[rr], mask_t, W_prog_t, sw_t_all[rr])
            l_rank = m.centered_ranking_loss(out_r["dx_hat"], dx_t_all[rr], mask_t)
            l_ad_norm = (out_r["adapter_res"] ** 2).mean()

            rep_sel = rng.choice(len(replay_ecfp), size=B, replace=False)
            rep_sel_t = torch.from_numpy(rep_sel).to(device)
            b_half = B // 2
            x0_rep = torch.cat([x0_rptec_t.expand(b_half, -1), x0_ha1e_t.expand(B - b_half, -1)], dim=0)
            p0_rep = torch.cat([p0_rptec_t.expand(b_half, -1), p0_ha1e_t.expand(B - b_half, -1)], dim=0)
            hg_rep = torch.cat([hg_rptec_t.expand(b_half, -1), hg_ha1e_t.expand(B - b_half, -1)], dim=0)
            z_uni = torch.zeros((B, 512), device=device)
            z_rdk = torch.zeros((B, 20), device=device)
            t24 = torch.full((B,), 24.0, device=device)

            with torch.no_grad():
                dx_s1_rep = core1(z_uni, rep_ecfp_t[rep_sel_t], z_rdk, rep_dose_t[rep_sel_t], t24, x0_rep, p0_rep, h_gtex=hg_rep)["dx_hat"]
            out_rep = model(z_uni, rep_ecfp_t[rep_sel_t], z_rdk, rep_dose_t[rep_sel_t], t24, x0_rep, p0_rep, h_gtex=hg_rep)
            dx_s2_rep = out_rep["dx_hat"]

            c2 = dx_s2_rep - dx_s2_rep.mean(dim=0, keepdim=True)
            c1 = dx_s1_rep - dx_s1_rep.mean(dim=0, keepdim=True)
            u2 = F.normalize(c2, dim=1, eps=1e-8)
            u1 = F.normalize(c1, dim=1, eps=1e-8)
            l_rel_c = ((u2 @ u2.T - u1 @ u1.T) ** 2).mean()
            l_kd_c = F.mse_loss(c2, c1)

            l2_t1 = sum(((p - t1_anchor[n]) ** 2).sum() for n, p in t1_named)
            l2_t2 = sum(((2.0 if "stress_head.3.bias" in n else 1.0) * ((p - t2_anchor[n]) ** 2).sum()) for n, p in t2_named)
            l_gamma = ((model.gamma_gene - 1.0) ** 2).mean()
            l_beta = (model.beta_gene ** 2).mean()

            loss = (
                l_sup
                + alpha_rel * l_rel_c
                + alpha_kd * l_kd_c
                + alpha_rank * l_rank
                + (w_l2sp_t1 * l2_t1 + w_l2sp_t2 * l2_t2) * 1e-4
                + w_gamma * l_gamma
                + lam_beta * l_beta
                + lam_ad * l_ad_norm
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        tr_p = eval_rptec(tr_rows)
        va_p = eval_rptec(va_rows)
        with torch.no_grad():
            tr_loss = float(m.rptec_supervised_loss(torch.from_numpy(tr_p).to(device), dx_t_all[tr_rows], mask_t, W_prog_t, sw_t_all[tr_rows]).item())
            va_loss = float(m.rptec_supervised_loss(torch.from_numpy(va_p).to(device), dx_t_all[va_rows], mask_t, W_prog_t, sw_t_all[va_rows]).item())
        tr_r2 = global_r2(dx_978[tr_rows][:, mask_978], tr_p[:, mask_978])
        va_r2 = global_r2(dx_978[va_rows][:, mask_978], va_p[:, mask_978])

        va_all_r = float(np.nanmean(m.row_pearson_np(dx_978[va_rows][:, mask_978], va_p[:, mask_978])))
        va_cent_r = float(np.nanmean(m.col_centered_row_pearson_np(dx_978[va_rows][:, mask_978], va_p[:, mask_978])))
        va_prog_r = float(np.nanmean(m.row_pearson_np(dx_978[va_rows] @ W_prog_np, va_p @ W_prog_np)))
        ho_pair_r, ho_moa_ret, ho_dstd, ho_oratio = eval_heldout_clinical()
        score = 0.50 * va_cent_r + 0.30 * ho_moa_ret + 0.20 * va_prog_r

        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(va_loss, 5),
            "train_r2": round(tr_r2, 5),
            "val_r2": round(va_r2, 5),
            "val_all972_r": round(va_all_r, 4),
            "val_drug_centered_r": round(va_cent_r, 4),
            "val_progeny_r": round(va_prog_r, 4),
            "heldout_moa_ret": round(ho_moa_ret, 4),
            "heldout_pairwise_r": round(ho_pair_r, 4),
            "ho_dstd": round(ho_dstd, 4),
            "ho_oratio": round(ho_oratio, 2),
            "score": round(score, 4),
        })
        if ho_pair_r < fallback_pair:
            fallback_pair = ho_pair_r
            fallback_ep = ep
        if ho_pair_r < 0.70 and score > best_score:
            best_score = score
            best_ep = ep

    if best_ep == 0:
        best_ep = fallback_ep

    print(
        f"[Seed {seed}] best_ep={best_ep:2d} | ep1: tr_loss={history[0]['train_loss']:.4f}, va_loss={history[0]['val_loss']:.4f}, tr_r2={history[0]['train_r2']:.4f}, va_r2={history[0]['val_r2']:.4f} "
        f"-> ep80: tr_loss={history[-1]['train_loss']:.4f}, va_loss={history[-1]['val_loss']:.4f}, tr_r2={history[-1]['train_r2']:.4f}, va_r2={history[-1]['val_r2']:.4f}",
        flush=True,
    )
    return {
        "best_epoch": int(best_ep),
        "best_score": round(float(best_score), 4),
        "heldout_pairwise_r": round(float(history[best_ep - 1]["heldout_pairwise_r"]), 4),
        "heldout_moa_ret": round(float(history[best_ep - 1]["heldout_moa_ret"]), 4),
        "history": history,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Replaying Stage 2 (5 seeds) for Loss & Global ΔR² logging on {device} ===", flush=True)

    rptec_obs = pd.read_parquet(RPTEC_DIR / "rptec_obs.parquet")
    split = json.loads((RPTEC_DIR / "rptec_train_val_test_split.json").read_text())
    x0_978 = np.load(RPTEC_DIR / "rptec_X0_978.npy")
    dx_978 = np.load(RPTEC_DIR / "rptec_dX_978.npy")
    mask_978 = np.load(RPTEC_DIR / "measured_mask_978.npy").astype(bool)
    mol_rptec = dict(np.load(RENCURE_CACHE / "rptec_mol_features.npz", allow_pickle=True))
    fp_cache = dict(np.load(m.BENCH_CACHE / "fingerprints_cache.npz", allow_pickle=True))
    p0_cache = dict(np.load(RENCURE_CACHE / "p0_shared978_cache.npz", allow_pickle=True))
    W_prog_np = p0_cache["W_progeny"].astype(np.float32)

    df_g = np.load(PROC_GTEX_DIR / "gse92743_gtex_aligned.npz")
    gtex_kid_mean = df_g["Y_gtex_v8_2113"][df_g["tissues"].astype(str) == "Kidney - Cortex", :978].mean(axis=0).astype(np.float32)

    gck = torch.load(CKPT_DIR / "gtex_cell_state_encoder.pt", map_location="cpu", weights_only=False)
    gtex_enc = GTExCellStateEncoder(in_dim=978, hidden_dim=384, latent_dim=128).to(device)
    gtex_enc.load_state_dict(gck["state_dict"]); gtex_enc.eval()

    rck = torch.load(CKPT_DIR / "reverse_platform_calibrator.pt", map_location="cpu", weights_only=False)
    rev_cal = ReversePlatformCalibrator(dim=978, hidden_dim=512).to(device)
    rev_cal.load_state_dict(rck["state_dict"]); rev_cal.eval()

    rep_ecfp, rep_dose, ho_ecfp, ho_dose = m.build_curated_replay_and_heldout(rptec_obs, split, fp_cache)

    out = {
        "split_summary": {
            "n_train": len(split["train_idx"]),
            "n_val": len(split["val_idx"]),
            "n_test": len(split["test_idx"]),
        },
        "seeds": {},
    }
    for s in SEEDS:
        out["seeds"][str(s)] = replay_seed(
            s, rptec_obs, split, x0_978, dx_978, mask_978, mol_rptec,
            rep_ecfp, rep_dose, ho_ecfp, ho_dose, gtex_kid_mean,
            gtex_enc, rev_cal, p0_cache, W_prog_np, device,
        )

    out_path = EVAL_TABLES / "stage2_holdout_training_history.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved unified Stage 2 history to {out_path} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
