#!/usr/bin/env python3
# Pure-LINCS Baseline 2: Ridge Regression (Known Drugs across Cancer vs. Kidney).

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/home/dongbiao/RenalPerturbNet/results/benchmark")
import metrics

DATA_DIR = metrics.DATA_DIR
SPLITS_DIR = metrics.SPLITS_DIR
CACHE_DIR = metrics.BENCH_DIR / "cache"
PRED_DIR = metrics.BENCH_DIR / "predictions"
TABLES_DIR = metrics.BENCH_DIR / "tables"

ALPHAS = [10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0]


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    nk_obs = pd.read_parquet(DATA_DIR / "lincs_nonkidney_obs.parquet", columns=["canonical_smiles", "dose_uM", "time_h"])
    splits = np.load(SPLITS_DIR / "nonkidney_split_indices.npz")
    train_idx, val_idx = splits["train_idx"], splits["val_idx"]

    nk_x0 = np.load(DATA_DIR / "lincs_nonkidney_X0_l3_978.npy", mmap_mode="r")
    nk_dx = np.load(DATA_DIR / "lincs_nonkidney_deltaX_978.npy", mmap_mode="r")

    fp_cache = np.load(CACHE_DIR / "fingerprints_cache.npz", allow_pickle=True)
    ecfp_mat = fp_cache["ecfp4"]
    smi_to_idx = {s: i for i, s in enumerate(fp_cache["smiles"].tolist())}

    def get_ld(df: pd.DataFrame) -> np.ndarray:
        return np.log10(np.maximum(df["dose_uM"].to_numpy(dtype=np.float64), 1e-6))

    nk_ld = get_ld(nk_obs)
    dose_mean = float(nk_ld[train_idx].mean())
    dose_std = float(max(nk_ld[train_idx].std(), 1e-6))

    x0_mean = np.zeros(978, dtype=np.float64)
    x0_sq = np.zeros(978, dtype=np.float64)
    for s in range(0, len(train_idx), 20000):
        blk = np.asarray(nk_x0[train_idx[s:s+20000], :978], dtype=np.float64)
        x0_mean += blk.sum(axis=0)
        x0_sq += (blk ** 2).sum(axis=0)
    x0_mean /= len(train_idx)
    x0_std = np.maximum(np.sqrt(np.maximum(x0_sq / len(train_idx) - x0_mean ** 2, 1e-8)), 1e-4)

    def build_features(smiles_series, x0_978, ld_arr, time_arr) -> np.ndarray:
        fp_idx = np.array([smi_to_idx[str(s)] for s in smiles_series], dtype=np.int64)
        fp = ecfp_mat[fp_idx].astype(np.float64)
        x0_z = (np.asarray(x0_978, dtype=np.float64) - x0_mean[None, :]) / x0_std[None, :]
        d_z = ((ld_arr - dose_mean) / dose_std)[:, None]
        is_24 = (np.asarray(time_arr, dtype=np.float64) >= 12.0).astype(np.float64)[:, None]
        return np.hstack([fp, x0_z, d_z, is_24])

    F_DIM = 2048 + 978 + 2
    G = torch.zeros((F_DIM, F_DIM), dtype=torch.float64, device=device)
    B = torch.zeros((F_DIM, 978), dtype=torch.float64, device=device)
    sum_F = torch.zeros((F_DIM,), dtype=torch.float64, device=device)
    sum_Y = torch.zeros((978,), dtype=torch.float64, device=device)

    for s in range(0, len(train_idx), 20000):
        rows = train_idx[s:s+20000]
        F_np = build_features(nk_obs.iloc[rows]["canonical_smiles"], nk_x0[rows], nk_ld[rows], nk_obs.iloc[rows]["time_h"])
        Y_np = np.asarray(nk_dx[rows, :978], dtype=np.float64)
        Ft = torch.from_numpy(F_np).to(device)
        Yt = torch.from_numpy(Y_np).to(device)
        G.addmm_(Ft.T, Ft)
        B.addmm_(Ft.T, Yt)
        sum_F.add_(Ft.sum(dim=0))
        sum_Y.add_(Yt.sum(dim=0))

    n_tr = len(train_idx)
    mean_F = sum_F / n_tr
    mean_Y = sum_Y / n_tr
    Gc = G - n_tr * torch.outer(mean_F, mean_F)
    Bc = B - n_tr * torch.outer(mean_F, mean_Y)
    eye = torch.eye(F_DIM, dtype=torch.float64, device=device)

    val_F = build_features(nk_obs.iloc[val_idx]["canonical_smiles"], nk_x0[val_idx], nk_ld[val_idx], nk_obs.iloc[val_idx]["time_h"])
    val_Y = np.asarray(nk_dx[val_idx, :978], dtype=np.float64)
    val_Ft = torch.from_numpy(val_F).to(device) - mean_F[None, :]
    W_prog, _ = metrics.load_progeny_matrix()

    best_alpha, best_score, best_W = None, -1e9, None
    for alpha in ALPHAS:
        W_t = torch.linalg.solve(Gc + alpha * eye, Bc)
        pred_v = (val_Ft @ W_t + mean_Y[None, :]).cpu().numpy()
        score = float(metrics.evaluate_predictions(val_Y, pred_v, W_prog)["pearson_top100_deg"].mean())
        if score > best_score:
            best_score, best_alpha, best_W = score, alpha, W_t.cpu().numpy()

    mean_F_np, mean_Y_np = mean_F.cpu().numpy(), mean_Y.cpu().numpy()
    def predict_f(F_np: np.ndarray) -> np.ndarray:
        return ((F_np - mean_F_np[None, :]) @ best_W + mean_Y_np[None, :]).astype(np.float32)

    can_meta = pd.read_parquet(SPLITS_DIR / "cancer_test.parquet")
    can_data = np.load(SPLITS_DIR / "cancer_data.npz")
    can_pred = predict_f(build_features(can_meta["canonical_smiles"], can_data["X0_l3_978"], get_ld(can_meta), can_meta["time_h"]))
    can_df = metrics.evaluate_predictions(can_data["deltaX_978"], can_pred, W_prog, can_meta)

    imm_meta = pd.read_parquet(SPLITS_DIR / "kidney_immort_test.parquet")
    imm_data = np.load(SPLITS_DIR / "kidney_immort_data.npz")
    imm_pred = predict_f(build_features(imm_meta["canonical_smiles"], imm_data["X0_l3_978"], get_ld(imm_meta), imm_meta["time_h"]))
    imm_df = metrics.evaluate_predictions(imm_data["deltaX_978"], imm_pred, W_prog, imm_meta)

    pri_meta = pd.read_parquet(SPLITS_DIR / "kidney_primary_test.parquet")
    pri_data = np.load(SPLITS_DIR / "kidney_primary_data.npz")
    pri_pred = predict_f(build_features(pri_meta["canonical_smiles"], pri_data["X0_l3_978"], get_ld(pri_meta), pri_meta["time_h"]))
    pri_df = metrics.evaluate_predictions(pri_data["deltaX_978"], pri_pred, W_prog, pri_meta)

    panel_df = pd.read_parquet(CACHE_DIR / "cell_specificity_panel.parquet")
    panel_npz = np.load(CACHE_DIR / "cell_specificity_panel.npz", allow_pickle=True)
    cell_preds = {}
    for i, cname in enumerate(panel_npz["cell_names"]):
        x0_rep = np.repeat(panel_npz["basal_X0_l3_978"][i][None, :], len(panel_df), axis=0)
        cell_preds[str(cname)] = predict_f(build_features(panel_df["canonical_smiles"], x0_rep, get_ld(panel_df), panel_df["time_h"]))
    spec_stats = metrics.compute_cell_specificity(cell_preds)

    np.savez_compressed(
        PRED_DIR / "b2_ridge_linear.npz",
        cancer_pred=can_pred,
        immort_pred=imm_pred,
        primary_pred=pri_pred,
        panel_hptec=cell_preds["HPTEC"],
        panel_ha1e=cell_preds["HA1E"],
        panel_a549=cell_preds["A549"],
    )
    summary = {
        "model": "B2_Ridge_Linear",
        "elapsed_sec": round(time.time() - t0, 2),
        "best_alpha": best_alpha,
        "cancer_overall": metrics.summarize_metrics_df(can_df).to_dict(orient="records"),
        "immort_overall": metrics.summarize_metrics_df(imm_df).to_dict(orient="records"),
        "primary_overall": metrics.summarize_metrics_df(pri_df).to_dict(orient="records"),
        "cell_specificity": spec_stats,
        "gene_coverage": metrics.compute_gene_coverage(metrics.load_core_gene_space().iloc[:978]["gene_symbol"]),
    }
    metrics.save_json(summary, TABLES_DIR / "b2_metrics.json")
    print("[B2] Cancer:", round(summary["cancer_overall"][0]["pearson_top100_deg_mean"], 4),
          "| HA1E/NKDBA:", round(summary["immort_overall"][0]["pearson_top100_deg_mean"], 4),
          "| HPTEC:", round(summary["primary_overall"][0]["pearson_top100_deg_mean"], 4))


if __name__ == "__main__":
    main()
