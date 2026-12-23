#!/usr/bin/env python3
# Pure-LINCS Baseline 1: Drug Average (Known Drugs across Cancer vs. Kidney).

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/dongbiao/RenalPerturbNet/results/benchmark")
import metrics

DATA_DIR = metrics.DATA_DIR
SPLITS_DIR = metrics.SPLITS_DIR
CACHE_DIR = metrics.BENCH_DIR / "cache"
PRED_DIR = metrics.BENCH_DIR / "predictions"
TABLES_DIR = metrics.BENCH_DIR / "tables"


def main():
    t0 = time.time()
    nk_obs = pd.read_parquet(DATA_DIR / "lincs_nonkidney_obs.parquet", columns=["inchikey_14"])
    splits = np.load(SPLITS_DIR / "nonkidney_split_indices.npz")
    train_idx = splits["train_idx"]
    nk_dx = np.load(DATA_DIR / "lincs_nonkidney_deltaX_978.npy", mmap_mode="r")

    train_ik = nk_obs.iloc[train_idx]["inchikey_14"].astype(str).to_numpy()
    uniq_iks, inv_idx = np.unique(train_ik, return_inverse=True)
    sum_mat = np.zeros((len(uniq_iks), 978), dtype=np.float64)
    counts = np.zeros((len(uniq_iks),), dtype=np.int64)
    global_sum = np.zeros((978,), dtype=np.float64)

    chunk = 20000
    for s in range(0, len(train_idx), chunk):
        e = min(s + chunk, len(train_idx))
        blk = np.asarray(nk_dx[train_idx[s:e], :978], dtype=np.float64)
        np.add.at(sum_mat, inv_idx[s:e], blk)
        np.add.at(counts, inv_idx[s:e], 1)
        global_sum += blk.sum(axis=0)

    drug_means = (sum_mat / counts[:, None]).astype(np.float32)
    global_mean = (global_sum / len(train_idx)).astype(np.float32)
    ik_to_mean = {ik: drug_means[i] for i, ik in enumerate(uniq_iks)}

    def predict_by_ik(ik_series: pd.Series) -> np.ndarray:
        return np.stack([ik_to_mean.get(str(ik), global_mean) for ik in ik_series], axis=0).astype(np.float32)

    W_prog, _ = metrics.load_progeny_matrix()
    can_meta = pd.read_parquet(SPLITS_DIR / "cancer_test.parquet")
    can_data = np.load(SPLITS_DIR / "cancer_data.npz")
    can_pred = predict_by_ik(can_meta["inchikey_14"])
    can_df = metrics.evaluate_predictions(can_data["deltaX_978"], can_pred, W_prog, can_meta)

    imm_meta = pd.read_parquet(SPLITS_DIR / "kidney_immort_test.parquet")
    imm_data = np.load(SPLITS_DIR / "kidney_immort_data.npz")
    imm_pred = predict_by_ik(imm_meta["inchikey_14"])
    imm_df = metrics.evaluate_predictions(imm_data["deltaX_978"], imm_pred, W_prog, imm_meta)

    pri_meta = pd.read_parquet(SPLITS_DIR / "kidney_primary_test.parquet")
    pri_data = np.load(SPLITS_DIR / "kidney_primary_data.npz")
    pri_pred = predict_by_ik(pri_meta["inchikey_14"])
    pri_df = metrics.evaluate_predictions(pri_data["deltaX_978"], pri_pred, W_prog, pri_meta)

    panel_df = pd.read_parquet(CACHE_DIR / "cell_specificity_panel.parquet")
    panel_npz = np.load(CACHE_DIR / "cell_specificity_panel.npz", allow_pickle=True)
    panel_pred = predict_by_ik(panel_df["inchikey_14"])
    cell_preds = {str(c): panel_pred.copy() for c in panel_npz["cell_names"]}
    spec_stats = metrics.compute_cell_specificity(cell_preds)

    np.savez_compressed(
        PRED_DIR / "b1_drug_mean.npz",
        cancer_pred=can_pred,
        immort_pred=imm_pred,
        primary_pred=pri_pred,
        panel_hptec=cell_preds["HPTEC"],
        panel_ha1e=cell_preds["HA1E"],
        panel_a549=cell_preds["A549"],
    )
    summary = {
        "model": "B1_Drug_Mean",
        "elapsed_sec": round(time.time() - t0, 2),
        "cancer_overall": metrics.summarize_metrics_df(can_df).to_dict(orient="records"),
        "immort_overall": metrics.summarize_metrics_df(imm_df).to_dict(orient="records"),
        "primary_overall": metrics.summarize_metrics_df(pri_df).to_dict(orient="records"),
        "cell_specificity": spec_stats,
        "gene_coverage": metrics.compute_gene_coverage(metrics.load_core_gene_space().iloc[:978]["gene_symbol"]),
    }
    metrics.save_json(summary, TABLES_DIR / "b1_metrics.json")
    print("[B1] Cancer:", round(summary["cancer_overall"][0]["pearson_top100_deg_mean"], 4),
          "| HA1E/NKDBA:", round(summary["immort_overall"][0]["pearson_top100_deg_mean"], 4),
          "| HPTEC:", round(summary["primary_overall"][0]["pearson_top100_deg_mean"], 4))


if __name__ == "__main__":
    main()
