#!/usr/bin/env python3
# Aggregate 5 strictly leak-free pure-LINCS unseen cell-type benchmark models.

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BENCH_DIR = Path("/home/dongbiao/RenalPerturbNet/results/benchmark")
TABLES_DIR = BENCH_DIR / "tables"

MODELS = [
    ("B1_Drug_Mean", "Drug Average", "b1_metrics.json"),
    ("B2_Ridge_Linear", "Ridge Regression", "b2_metrics.json"),
    ("B3_DLEPS", "DLEPS", "b3_metrics.json"),
    ("B4_PRnet", "PRnet", "b4_metrics.json"),
    ("B5_UniCure", "UniCure", "b5_metrics.json"),
]


def main():
    cell_rows = []
    spec_rows = []
    for key, label, jname in MODELS:
        with open(TABLES_DIR / jname, encoding="utf-8") as f:
            d = json.load(f)
        c = d["cancer_overall"][0]
        i = d["immort_overall"][0]
        p = d["primary_overall"][0]
        gc = d["gene_coverage"]
        cs = d["cell_specificity"]
        cell_rows.append({
            "model": key,
            "model_label": label,
            "a549_top100_r": c["pearson_top100_deg_mean"],
            "a549_all978_r": c["pearson_all978_mean"],
            "ha1e_top100_r": i["pearson_top100_deg_mean"],
            "ha1e_all978_r": i["pearson_all978_mean"],
            "hek293_top100_r": p["pearson_top100_deg_mean"],
            "hek293_all978_r": p["pearson_all978_mean"],
            "kidney_1223_cov_pct": gc["pct_kidney_genes_covered"],
        })
        spec_rows.append({
            "model": key,
            "model_label": label,
            "r_HPTEC_vs_HA1E": cs["r_HPTEC_vs_HA1E"],
            "r_HPTEC_vs_A549": cs["r_HPTEC_vs_A549"],
            "r_HA1E_vs_A549": cs["r_HA1E_vs_A549"],
            "mean_cross_cell_r": cs["mean_cross_cell_r"],
            "kidney_1223_cov_pct": gc["pct_kidney_genes_covered"],
        })

    df_c = pd.DataFrame(cell_rows)
    df_s = pd.DataFrame(spec_rows)
    df_c.to_csv(TABLES_DIR / "lincs_unseen_cell_summary.csv", index=False)
    df_s.to_csv(TABLES_DIR / "lincs_cell_specificity_and_coverage.csv", index=False)
    print("=== lincs_unseen_cell_summary.csv ===")
    print(df_c[["model_label", "a549_top100_r", "ha1e_top100_r", "hek293_top100_r", "a549_all978_r", "ha1e_all978_r", "hek293_all978_r", "kidney_1223_cov_pct"]].to_string(index=False))
    print("=== lincs_cell_specificity_and_coverage.csv ===")
    print(df_s.to_string(index=False))


if __name__ == "__main__":
    main()
