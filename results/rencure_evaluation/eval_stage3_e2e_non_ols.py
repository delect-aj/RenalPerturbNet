#!/usr/bin/env python3
"""Evaluate End-to-End 2,070-gene virtual screening WITHOUT Broad Official OLS.

Replaces LINCS-specific Broad Official OLS with general-purpose GTEx v8 Ridge
(and RenCure Stage 3 Pretrained / Calibrated) using the exact saved holdout
predictions and checkpoints from script 12.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
EVAL_TABLES = Path("/home/dongbiao/RenalPerturbNet/results/rencure_evaluation/tables")
RPTEC_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/human_kidney_perturb")
PROC_GTEX_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/gse92743_gtex_paired")
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model import CoreGeneTranslator  # noqa: E402

LANDMARK_DIM = 978


def row_pearson_mask(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = yt[:, mask].astype(np.float64)
    b = yp[:, mask].astype(np.float64)
    am = a - a.mean(axis=1, keepdims=True)
    bm = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((am * am).sum(axis=1) * (bm * bm).sum(axis=1))
    out = np.full(a.shape[0], np.nan, dtype=np.float64)
    ok = den > 1e-12
    out[ok] = (am[ok] * bm[ok]).sum(axis=1) / den[ok]
    return out


def global_r2_mask(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> float:
    a = yt[:, mask].astype(np.float64).ravel()
    b = yp[:, mask].astype(np.float64).ravel()
    ss_res = float(np.sum((a - b) ** 2))
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def compute_metrics_mask(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> dict:
    sr = row_pearson_mask(yt, yp, mask)
    a = yt[:, mask].astype(np.float64)
    b = yp[:, mask].astype(np.float64)
    k = min(100, a.shape[1])
    top_rs, signs = [], []
    for i in range(a.shape[0]):
        idx = np.argsort(np.abs(a[i]))[-k:]
        ai, bi = a[i, idx], b[i, idx]
        am, bm = ai - ai.mean(), bi - bi.mean()
        den = np.sqrt((am * am).sum() * (bm * bm).sum())
        if den > 1e-12:
            top_rs.append(float((am * bm).sum() / den))
        signs.append(float(np.mean(np.sign(ai) == np.sign(bi))))
    return {
        "n_samples": int(a.shape[0]),
        "sample_r": round(float(np.nanmean(sr)), 4),
        "top100_r": round(float(np.mean(top_rs)) if top_rs else float("nan"), 4),
        "sign_acc": round(float(np.mean(signs)) if signs else float("nan"), 4),
        "global_r2": round(global_r2_mask(yt, yp, mask), 4),
    }


def extract_core_from_stageb_ckpt(ck: dict, device: torch.device) -> CoreGeneTranslator:
    sd = ck["state_dict"]
    core_sd = {k.replace("core.", "", 1): v for k, v in sd.items() if k.startswith("core.")}
    if not core_sd:
        core_sd = sd
    out_dim = int(len(ck["tgt_idx"]))
    core = CoreGeneTranslator(in_dim=LANDMARK_DIM, out_dim=out_dim).to(device)
    core.load_state_dict(core_sd)
    core.eval()
    return core


class Stage3HybridTranslator(nn.Module):
    def __init__(self, base_core: CoreGeneTranslator, in_dim: int = 978, out_dim: int = 1134, hid: int = 128) -> None:
        super().__init__()
        self.core = base_core
        for p in self.core.parameters():
            p.requires_grad_(False)
        self.core.eval()
        self.gamma_out = nn.Parameter(torch.full((out_dim,), 0.15, dtype=torch.float32))
        self.delta_res = nn.Linear(in_dim, out_dim, bias=True)
        self.nl_res = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(hid, out_dim),
        )

    def forward_delta(
        self,
        x0_z: torch.Tensor,
        dx_978: torch.Tensor,
        rna_std: torch.Tensor,
        lm_valid: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            dx_z = (dx_978 / rna_std) * lm_valid
            y0, _ = self.core(x0_z)
            y1, _ = self.core(x0_z + dx_z)
            dy_gtex = y1 - y0
        dx_m = dx_978 * lm_valid
        return self.gamma_out.unsqueeze(0) * dy_gtex + self.delta_res(dx_m) + self.nl_res(dx_m)


@torch.no_grad()
def predict_core_delta(
    core: CoreGeneTranslator,
    x0_z: np.ndarray,
    dx_978: np.ndarray,
    rna_std: np.ndarray,
    lm_valid: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    core.eval()
    x0_t = torch.from_numpy(x0_z).to(device)
    dx_t = torch.from_numpy(dx_978).to(device)
    std_t = torch.from_numpy(rna_std).to(device)
    val_t = torch.from_numpy(lm_valid).to(device)
    dz = (dx_t / std_t) * val_t
    y0, _ = core(x0_t)
    y1, _ = core(x0_t + dz)
    return (y1 - y0).cpu().numpy()


@torch.no_grad()
def predict_stage3_cal(
    cm: Stage3HybridTranslator,
    x0_z: np.ndarray,
    dx_978: np.ndarray,
    rna_std: np.ndarray,
    lm_valid: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    cm.eval()
    x0_t = torch.from_numpy(x0_z).to(device)
    dx_t = torch.from_numpy(dx_978).to(device)
    std_t = torch.from_numpy(rna_std).to(device)
    val_t = torch.from_numpy(lm_valid).to(device)
    return cm.forward_delta(x0_t, dx_t, std_t, val_t).cpu().numpy()


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seeds = [42, 43, 44, 45, 46]

    obs = pd.read_parquet(RPTEC_DIR / "rptec_obs.parquet")
    x0_978 = np.load(RPTEC_DIR / "rptec_X0_978.npy").astype(np.float32)
    dx_978 = np.load(RPTEC_DIR / "rptec_dX_978.npy").astype(np.float32)
    dx_1134 = np.load(RPTEC_DIR / "rptec_dX_1134.npy").astype(np.float32)
    mask_978 = np.load(RPTEC_DIR / "measured_mask_978.npy").astype(bool)
    mask_1134 = np.load(RPTEC_DIR / "measured_mask_1134.npy").astype(bool)

    split = json.loads((RPTEC_DIR / "rptec_train_val_test_split.json").read_text())
    te_idx = np.array(split["test_idx"], dtype=np.int64)
    te_obs = obs.iloc[te_idx].reset_index(drop=True)
    rc30_mask = (te_obs["qc_replicate_corr_978"] >= 0.30).to_numpy()

    dx_978_clean = dx_978.copy()
    dx_978_clean[:, ~mask_978] = 0.0

    ckpt_dir = RENCURE_ROOT / "outputs/checkpoints"
    ck_b0 = torch.load(ckpt_dir / "stageB_gse92743_b1b2_seed42.pt", map_location="cpu", weights_only=False)
    rna_mean = ck_b0["rna_mean"].ravel().astype(np.float32)
    rna_std = np.maximum(ck_b0["rna_std"].ravel().astype(np.float32), 1e-6)
    lm_valid = ck_b0["lm_valid"].ravel().astype(np.float32)

    df_g = np.load(PROC_GTEX_DIR / "gse92743_gtex_aligned.npz")
    kid_mask = df_g["tissues"].astype(str) == "Kidney - Cortex"
    gtex_kid_mean = df_g["Y_gtex_v8_2113"][kid_mask, :LANDMARK_DIM].mean(axis=0).astype(np.float32)

    ref_sorted = np.sort(gtex_kid_mean.astype(np.float64))
    x0_fill = x0_978.copy()
    x0_fill[:, ~mask_978] = rna_mean[~mask_978]
    x0_q = np.empty_like(x0_fill)
    for i in range(len(x0_fill)):
        order = np.argsort(x0_fill[i], kind="mergesort")
        ranks = np.empty(len(order), dtype=np.int64)
        ranks[order] = np.arange(len(order))
        x0_q[i] = ref_sorted[ranks].astype(np.float32)
    x0_q[:, ~mask_978] = rna_mean[~mask_978]
    x0_rna_z = np.clip((x0_q - rna_mean) / rna_std, -10.0, 10.0) * lm_valid

    te_x0z = x0_rna_z[te_idx]
    te_dx9 = dx_978_clean[te_idx]
    te_dx11 = dx_1134[te_idx]

    # Fit exact GTEx v8 Ridge (15,896 samples)
    df_full = np.load(PROC_GTEX_DIR / "gtex_v8_full_2113.npz")
    pre_mask = df_full["pretrain_mask"].astype(bool)
    Y_pre_2112 = df_full["Y_v8_full_2113"][pre_mask][:, df_full["v8_valid_mask"].astype(bool)].astype(np.float32)
    X_pre_z = np.clip((Y_pre_2112[:, :LANDMARK_DIM] - rna_mean) / rna_std, -10.0, 10.0) * lm_valid
    ridge_gtex = Ridge(alpha=1000.0)
    ridge_gtex.fit(X_pre_z, Y_pre_2112[:, LANDMARK_DIM:])
    W_gtex_ridge = ((ridge_gtex.coef_.T) / rna_std[:, None]) * lm_valid[:, None]

    # Load 5-seed Stage 3 Pretrained & Calibrated checkpoints
    base_cores = []
    cal_models = []
    for s in seeds:
        ckb = torch.load(ckpt_dir / f"stageB_gse92743_b1b2_seed{s}.pt", map_location="cpu", weights_only=False)
        c = extract_core_from_stageb_ckpt(ckb, device)
        base_cores.append(c)

        cm = Stage3HybridTranslator(c).to(device)
        ck3 = torch.load(ckpt_dir / f"stage3_holdout_seed{s}.pt", map_location="cpu", weights_only=False)
        cm.load_state_dict(ck3["state_dict"])
        cm.eval()
        cal_models.append(cm)

    s2_preds = np.load(RENCURE_ROOT / "outputs/predictions/stage2_holdout_test_preds.npz")
    assert np.array_equal(s2_preds["test_idx"], te_idx)

    yt_2112 = np.concatenate([te_dx9, te_dx11], axis=1)
    mask_2070 = np.concatenate([mask_978, mask_1134])

    pipelines = [
        ("UniCure (No Transfer) + GTEx Ridge", "B5_UniCure_NoTransfer", "gtex_ridge"),
        ("DLEPS (Original) + GTEx Ridge", "B3_DLEPS", "gtex_ridge"),
        ("Ridge (LINCS) + GTEx Ridge", "B2_Ridge_LINCS", "gtex_ridge"),
        ("Drug Average + GTEx Ridge", "B1_Drug_Average", "gtex_ridge"),
        ("RenCure Stage 1 + GTEx Ridge", "Stage1_NoTransfer", "gtex_ridge"),
        ("PRnet (Original) + GTEx Ridge", "B4_PRnet", "gtex_ridge"),
        ("RenCure Stage 2 (Scratch) + Stage 3", "Stage2_FromScratch", "stage3_cal"),
        ("RenCure Stage 2 + GTEx Ridge", "Stage2_RenCure_Transfer", "gtex_ridge"),
        ("RenCure Stage 2 + Stage 3 Pretrained", "Stage2_RenCure_Transfer", "stage3_pre"),
        ("RenCure Full 3-Stage End-to-End", "Stage2_RenCure_Transfer", "stage3_cal"),
    ]

    rows = []
    for plabel, key_978, exp_mode in pipelines:
        p9 = s2_preds[key_978].astype(np.float32)
        p9_c = p9.copy()
        p9_c[:, ~mask_978] = 0.0
        if exp_mode == "gtex_ridge":
            p11 = (p9_c @ W_gtex_ridge).astype(np.float32)
        elif exp_mode == "stage3_pre":
            p11 = np.mean(
                [predict_core_delta(c, te_x0z, p9_c, rna_std, lm_valid, device) for c in base_cores],
                axis=0,
            ).astype(np.float32)
        else:
            p11 = np.mean(
                [predict_stage3_cal(cm, te_x0z, p9_c, rna_std, lm_valid, device) for cm in cal_models],
                axis=0,
            ).astype(np.float32)

        p2112 = np.concatenate([p9, p11], axis=1)
        for sname, rsel in [("All_Test", np.ones(len(te_obs), dtype=bool)), ("Active_RC30", rc30_mask)]:
            m_all = compute_metrics_mask(yt_2112[rsel], p2112[rsel], mask_2070)
            m_nl = compute_metrics_mask(te_dx11[rsel], p11[rsel], mask_1134)
            rows.append({
                "test_slice": sname,
                "pipeline": plabel,
                "n_samples": m_all["n_samples"],
                "all2070_sample_r": m_all["sample_r"],
                "all2070_top100_r": m_all["top100_r"],
                "all2070_sign_acc": m_all["sign_acc"],
                "all2070_global_r2": m_all["global_r2"],
                "nonlm1098_sample_r": m_nl["sample_r"],
                "nonlm1098_top100_r": m_nl["top100_r"],
                "nonlm1098_sign_acc": m_nl["sign_acc"],
            })

    df_out = pd.DataFrame(rows)
    out_p1 = RENCURE_ROOT / "outputs/tables/stage3_end2end_2070_non_ols_benchmark.csv"
    out_p2 = EVAL_TABLES / "stage3_end2end_2070_non_ols_benchmark.csv"
    df_out.to_csv(out_p1, index=False)
    df_out.to_csv(out_p2, index=False)

    print("=== ALL_TEST (n=247) ===")
    print(df_out[df_out["test_slice"] == "All_Test"][[
        "pipeline", "all2070_sample_r", "all2070_top100_r", "all2070_sign_acc", "nonlm1098_sample_r"
    ]].to_string(index=False))
    print("\n=== ACTIVE_RC30 (n=22) ===")
    print(df_out[df_out["test_slice"] == "Active_RC30"][[
        "pipeline", "all2070_sample_r", "all2070_top100_r", "all2070_sign_acc", "nonlm1098_sample_r"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
