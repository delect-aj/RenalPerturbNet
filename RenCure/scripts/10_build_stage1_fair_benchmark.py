#!/usr/bin/env python3
"""Step 2: Build unified Stage 1 fair cancer vs. kidney benchmark tables (zero leakage).

Evaluates the upgraded 5-seed RenCure Stage 1 (stage1_nonkidney_seed{42..46}.pt, trained
strictly on nonkidney_train: 129,374 profiles, 0 kidney cells, 0 A549) directly against
all 5 Step 3 baselines (Drug Average, Ridge Regression, DLEPS, PRnet, UniCure) on:
  - A549 (Cancer, 200 matched drugs at 10 uM, 24 h)
  - HA1E (Kidney, 200 matched drugs at 10 uM, 24 h)
  - HEK293 (Kidney, 200 matched drugs at 10 uM, 24 h)
  - HPTEC (Primary Kidney: all 355 conditions & 10 uM / 24 h subset, n=31)
  - Cross-cell specificity panel (HPTEC vs HA1E, HPTEC vs A549, HA1E vs A549)
Also evaluates production Stage 1 Full-LINCS (stage1_fulllincs_seed{42..46}.pt) zero-shot on HPTEC.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
BENCH_TABLES = Path("/home/dongbiao/RenalPerturbNet/results/benchmark/tables")
LINCS_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/lincs_clean")
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model import RenalPerturbNetCore, StageAConfig
from src.data.dataset import MolFeatureStore, standardize_x0
from src.data.features import RENCURE_CACHE_DIR, UPSTREAM_CACHE_DIR, UPSTREAM_SPLITS_DIR
from src.eval.metrics import compute_cross_cell_specificity
from src.models.stage_a_trainer import _row_pearson_np, predict_split


def eval_ensemble(ckpt_prefix: str, seeds: list[int], obs_df: pd.DataFrame, x0_raw: np.ndarray, p0: np.ndarray, hg: np.ndarray, store: MolFeatureStore, device: torch.device) -> np.ndarray:
    ik, smi, d, t = store.map_obs(obs_df)
    ckpt_dir = RENCURE_ROOT / "outputs/checkpoints"
    preds = []
    for s in seeds:
        ck = torch.load(ckpt_dir / f"{ckpt_prefix}_seed{s}.pt", map_location="cpu", weights_only=False)
        m = RenalPerturbNetCore(StageAConfig(**ck["cfg"]), cell_centroids=ck["cell_centroids"]).to(device)
        m.load_state_dict(ck["state_dict"], strict=True)
        m.eval()
        p, _ = predict_split(m, standardize_x0(x0_raw, ck["x0_mean"], ck["x0_std"]), p0, ik, smi, d, t, store, device, h_gtex=hg)
        preds.append(p)
    return np.mean(np.stack(preds, axis=0), axis=0).astype(np.float64)


def compute_metrics_row(yt: np.ndarray, yp: np.ndarray, W_prog: np.ndarray) -> tuple[float, float, float, float]:
    yt = yt.astype(np.float64)
    yp = yp.astype(np.float64)
    r_all = float(np.nanmean(_row_pearson_np(yt, yp)))
    top_idx = np.argsort(np.abs(yt), axis=1)[:, -100:]
    ra = np.arange(len(yt))[:, None]
    r_top = float(np.nanmean(_row_pearson_np(yt[ra, top_idx], yp[ra, top_idx])))
    sign_acc = float(np.nanmean(np.mean(np.sign(yt[ra, top_idx]) == np.sign(yp[ra, top_idx]), axis=1)))
    r_prog = float(np.nanmean(_row_pearson_np(yt @ W_prog, yp @ W_prog)))
    return r_top, r_all, sign_acc, r_prog


def eval_ensemble_specificity(ckpt_prefix: str, seeds: list[int], store: MolFeatureStore, device: torch.device) -> dict:
    panel_df = pd.read_parquet(UPSTREAM_CACHE_DIR / "cell_specificity_panel.parquet")
    panel_npz = np.load(UPSTREAM_CACHE_DIR / "cell_specificity_panel.npz", allow_pickle=True)
    p0_npz = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
    hg_npz = np.load(RENCURE_CACHE_DIR / "gtex_cell_context_cache.npz", allow_pickle=True)
    cnames = panel_npz["cell_names"].astype(str).tolist()
    preds = {}
    for ci, cn in enumerate(cnames):
        x0 = np.repeat(panel_npz["basal_X0_l3_978"][ci : ci + 1].astype(np.float32), len(panel_df), axis=0)
        p0 = np.repeat(p0_npz["panel_p0"][ci : ci + 1].astype(np.float32), len(panel_df), axis=0)
        hg = np.repeat(hg_npz["panel_hg"][ci : ci + 1].astype(np.float32), len(panel_df), axis=0)
        preds[cn] = eval_ensemble(ckpt_prefix, seeds, panel_df, x0, p0, hg, store, device).astype(np.float32)
    return compute_cross_cell_specificity(preds["HPTEC"], preds["HA1E"], preds["A549"])


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seeds = [42, 43, 44, 45, 46]
    store = MolFeatureStore(device)
    W_prog = store.W_progeny.detach().cpu().numpy().astype(np.float64)

    cell_df = pd.read_csv(BENCH_TABLES / "lincs_unseen_cell_summary.csv")
    hp_df = pd.read_csv(BENCH_TABLES / "lincs_hptec_all355_eval.csv")
    spec_df = pd.read_csv(BENCH_TABLES / "lincs_cell_specificity_and_coverage.csv")

    label_map = {
        "B1_Drug_Mean": ("Drug_Average", "Drug Average"),
        "B2_Ridge_Linear": ("Ridge_Regression", "Ridge Regression"),
        "B3_DLEPS": ("DLEPS", "DLEPS"),
        "B4_PRnet": ("PRnet", "PRnet"),
        "B5_UniCure": ("UniCure", "UniCure"),
    }
    group_map = {
        "A549": "Cancer (Lung)",
        "HA1E": "Kidney (Immortalized)",
        "HEK293": "Kidney (Embryonic)",
        "HPTEC_all355": "Primary Kidney",
        "HPTEC_10uM_24h": "Primary Kidney",
    }

    rows = []
    for _, r in cell_df.iterrows():
        mk, ml = label_map[str(r["model"])]
        for cell_name, c_prefix in [("A549", "a549"), ("HA1E", "ha1e"), ("HEK293", "hek293")]:
            rows.append({
                "model_key": mk, "model_label": ml, "cell_eval": cell_name, "cell_group": group_map[cell_name],
                "n_samples": 200, "top100_deg_r": float(r[f"{c_prefix}_top100_r"]), "all978_r": float(r[f"{c_prefix}_all978_r"]),
                "sign_acc": np.nan, "progeny14_r": np.nan, "fair_nonkidney_protocol": True,
            })

    extra_lookup = {}
    for _, r in hp_df.iterrows():
        coh = str(r["cohort"])
        mk, ml = label_map[str(r["model"])]
        if coh in {"A549_200", "HA1E_200", "HEK293_200"}:
            extra_lookup[(mk, coh.replace("_200", ""))] = (float(r["sign_acc_top100_mean"]), float(r["pearson_progeny14_mean"]))
        elif coh in {"HPTEC_all355", "HPTEC_10uM_24h_31"}:
            ce = "HPTEC_all355" if coh == "HPTEC_all355" else "HPTEC_10uM_24h"
            rows.append({
                "model_key": mk, "model_label": ml, "cell_eval": ce, "cell_group": group_map[ce],
                "n_samples": int(r["n_samples"]), "top100_deg_r": float(r["pearson_top100_deg_mean"]),
                "all978_r": float(r["pearson_all978_mean"]), "sign_acc": float(r["sign_acc_top100_mean"]),
                "progeny14_r": float(r["pearson_progeny14_mean"]), "fair_nonkidney_protocol": True,
            })
    for row in rows:
        k = (row["model_key"], row["cell_eval"])
        if k in extra_lookup:
            row["sign_acc"], row["progeny14_r"] = extra_lookup[k]

    # Freshly evaluate upgraded 5-seed RenCure Stage 1 (Non-Kidney Train) on ALL 5 cohorts
    p0_npz = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
    hg_npz = np.load(RENCURE_CACHE_DIR / "gtex_cell_context_cache.npz", allow_pickle=True)
    k_obs = pd.read_parquet(LINCS_DIR / "lincs_kidney_obs.parquet")
    k_x0 = np.load(LINCS_DIR / "lincs_kidney_X0_l3_978.npy")
    k_dx = np.load(LINCS_DIR / "lincs_kidney_deltaX_978.npy")
    m_h = (k_obs["cell_id"].astype(str) == "HPTEC").to_numpy()
    h_obs = k_obs[m_h].reset_index(drop=True)
    h_x0, h_dx = k_x0[m_h].astype(np.float32), k_dx[m_h].astype(np.float32)
    h_p0, h_hg = p0_npz["k_p0"][m_h].astype(np.float32), hg_npz["k_hg"][m_h].astype(np.float32)
    m_1024 = (((h_obs["dose_uM"] - 10.0).abs() < 0.5) & ((h_obs["time_h"] - 24.0).abs() < 0.5)).to_numpy()

    cohorts = {
        "A549": (pd.read_parquet(UPSTREAM_SPLITS_DIR / "cancer_test.parquet"), np.load(UPSTREAM_SPLITS_DIR / "cancer_data.npz")["X0_l3_978"], np.load(UPSTREAM_SPLITS_DIR / "cancer_data.npz")["deltaX_978"], p0_npz["cancer_p0"], hg_npz["cancer_hg"]),
        "HA1E": (pd.read_parquet(UPSTREAM_SPLITS_DIR / "kidney_immort_test.parquet"), np.load(UPSTREAM_SPLITS_DIR / "kidney_immort_data.npz")["X0_l3_978"], np.load(UPSTREAM_SPLITS_DIR / "kidney_immort_data.npz")["deltaX_978"], p0_npz["immort_p0"], hg_npz["immort_hg"]),
        "HEK293": (pd.read_parquet(UPSTREAM_SPLITS_DIR / "kidney_primary_test.parquet"), np.load(UPSTREAM_SPLITS_DIR / "kidney_primary_data.npz")["X0_l3_978"], np.load(UPSTREAM_SPLITS_DIR / "kidney_primary_data.npz")["deltaX_978"], p0_npz["primary_p0"], hg_npz["primary_hg"]),
    }
    for cn, (df_c, x0_c, dx_c, p0_c, hg_c) in cohorts.items():
        yp = eval_ensemble("stage1_nonkidney", seeds, df_c, x0_c, p0_c, hg_c, store, device)
        rt, ra, sa, rp = compute_metrics_row(dx_c, yp, W_prog)
        rows.append({
            "model_key": "RenCure_Stage1_ZeroKidney", "model_label": "RenCure Stage 1 (Non-Kidney Train)",
            "cell_eval": cn, "cell_group": group_map[cn], "n_samples": len(df_c),
            "top100_deg_r": rt, "all978_r": ra, "sign_acc": sa, "progeny14_r": rp, "fair_nonkidney_protocol": True,
        })

    hp_nk = eval_ensemble("stage1_nonkidney", seeds, h_obs, h_x0, h_p0, h_hg, store, device)
    for ce, mask in [("HPTEC_all355", np.ones(len(h_obs), dtype=bool)), ("HPTEC_10uM_24h", m_1024)]:
        rt, ra, sa, rp = compute_metrics_row(h_dx[mask], hp_nk[mask], W_prog)
        rows.append({
            "model_key": "RenCure_Stage1_ZeroKidney", "model_label": "RenCure Stage 1 (Non-Kidney Train)",
            "cell_eval": ce, "cell_group": group_map[ce], "n_samples": int(mask.sum()),
            "top100_deg_r": rt, "all978_r": ra, "sign_acc": sa, "progeny14_r": rp, "fair_nonkidney_protocol": True,
        })

    # Production Stage 1 Full-LINCS strictly zero-shot on untouched HPTEC
    hp_fl = eval_ensemble("stage1_fulllincs", seeds, h_obs, h_x0, h_p0, h_hg, store, device)
    for ce, mask in [("HPTEC_all355", np.ones(len(h_obs), dtype=bool)), ("HPTEC_10uM_24h", m_1024)]:
        rt, ra, sa, rp = compute_metrics_row(h_dx[mask], hp_fl[mask], W_prog)
        rows.append({
            "model_key": "RenCure_Stage1_FullLINCS", "model_label": "RenCure Stage 1 Full-LINCS (Zero-Shot HPTEC)",
            "cell_eval": ce, "cell_group": group_map[ce], "n_samples": int(mask.sum()),
            "top100_deg_r": rt, "all978_r": ra, "sign_acc": sa, "progeny14_r": rp, "fair_nonkidney_protocol": False,
        })

    out_df = pd.DataFrame(rows)
    out_tab = RENCURE_ROOT / "outputs/tables/stage1_cancer_vs_kidney_benchmark.csv"
    out_df.to_csv(out_tab, index=False)

    # Cross-cell specificity table
    spec_rows = []
    for _, r in spec_df.iterrows():
        mk, ml = label_map[str(r["model"])]
        spec_rows.append({
            "model_key": mk, "model_label": ml,
            "r_HPTEC_vs_HA1E": float(r["r_HPTEC_vs_HA1E"]),
            "r_HPTEC_vs_A549": float(r["r_HPTEC_vs_A549"]),
            "r_HA1E_vs_A549": float(r["r_HA1E_vs_A549"]),
            "mean_cross_cell_r": float(r["mean_cross_cell_r"]),
        })
    rc_spec = eval_ensemble_specificity("stage1_nonkidney", seeds, store, device)
    spec_rows.append({
        "model_key": "RenCure_Stage1_ZeroKidney", "model_label": "RenCure Stage 1 (Non-Kidney Train)",
        "r_HPTEC_vs_HA1E": float(rc_spec["r_HPTEC_vs_HA1E"]),
        "r_HPTEC_vs_A549": float(rc_spec["r_HPTEC_vs_A549"]),
        "r_HA1E_vs_A549": float(rc_spec["r_HA1E_vs_A549"]),
        "mean_cross_cell_r": float(rc_spec["mean_cross_cell_r"]),
    })
    spec_out = pd.DataFrame(spec_rows)
    spec_p = RENCURE_ROOT / "outputs/tables/stage1_cross_cell_specificity.csv"
    spec_out.to_csv(spec_p, index=False)

    fair = out_df[out_df["fair_nonkidney_protocol"]]
    print("=== UPGRADED STAGE 1 CANCER VS KIDNEY (ALL-978 r) ===")
    print(fair.pivot(index="model_label", columns="cell_eval", values="all978_r")[["A549", "HA1E", "HEK293", "HPTEC_all355", "HPTEC_10uM_24h"]].round(4).to_string())
    print("\n=== UPGRADED STAGE 1 CANCER VS KIDNEY (TOP-100 r) ===")
    print(fair.pivot(index="model_label", columns="cell_eval", values="top100_deg_r")[["A549", "HA1E", "HEK293", "HPTEC_all355", "HPTEC_10uM_24h"]].round(4).to_string())
    print("\n=== STAGE 1 FULL-LINCS ZERO-SHOT HPTEC ===")
    print(out_df[~out_df["fair_nonkidney_protocol"]][["model_label", "cell_eval", "top100_deg_r", "all978_r", "sign_acc", "progeny14_r"]].round(4).to_string(index=False))
    print("\n=== CROSS-CELL SPECIFICITY ===")
    print(spec_out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
