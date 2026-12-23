#!/usr/bin/env python3
"""Prepare all verified CSV tables for the 3-stage RenCure evaluation notebook."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

RENCURE_OUT = Path("/home/dongbiao/RenalPerturbNet/RenCure/outputs")
EVAL_TABLES = Path("/home/dongbiao/RenalPerturbNet/results/rencure_evaluation/tables")
EVAL_TABLES.mkdir(parents=True, exist_ok=True)


def main() -> None:
    # 1. Stage 1 Full-LINCS training curves (mean & std across 5 seeds per epoch)
    s1 = json.loads((RENCURE_OUT / "logs/stage1_fulllincs_summary.json").read_text())
    s1_rows = []
    for seed, info in s1["seeds"].items():
        for h in info["history"]:
            s1_rows.append({"seed": int(seed), **h})
    df_s1_raw = pd.DataFrame(s1_rows)
    df_s1_agg = (
        df_s1_raw.groupby("epoch", as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            train_loss_mean=("train_loss", "mean"),
            train_loss_std=("train_loss", "std"),
            val_all_r_mean=("val_all978_r", "mean"),
            val_norm_r_mean=("val_unseen_normal_r", "mean"),
            val_norm_r_std=("val_unseen_normal_r", "std"),
            val_drug_r_mean=("val_unseen_drug_r", "mean"),
            val_drug_r_std=("val_unseen_drug_r", "std"),
            val_score_mean=("val_score", "mean"),
        )
    )
    df_s1_agg["train_loss_std"] = df_s1_agg["train_loss_std"].fillna(0.0)
    df_s1_agg["val_norm_r_std"] = df_s1_agg["val_norm_r_std"].fillna(0.0)
    df_s1_agg["val_drug_r_std"] = df_s1_agg["val_drug_r_std"].fillna(0.0)
    df_s1_agg.to_csv(EVAL_TABLES / "stage1_lincs_training_curves.csv", index=False)

    # 2. Stage 2 RPTEC/TERT1 transfer learning curves (5 folds, seed 42)
    s2_sum = json.loads((RENCURE_OUT / "logs/stage2_rptec_summary.json").read_text())
    s2_rows = []
    for fc in s2_sum["fold_curves_seed42"]:
        fi = int(fc["fold"])
        s2_rows.append({
            "fold": fi, "epoch": 0,
            "train_loss": np.nan, "train_cos_loss": np.nan,
            "val_all978_r": float(fc["val_r_ep0"]),
        })
        for h in fc["history"]:
            s2_rows.append({
                "fold": fi, "epoch": int(h["epoch"]),
                "train_loss": float(h["train_loss"]),
                "train_cos_loss": float(h["train_cos_loss"]),
                "val_all978_r": float(h["val_all978_r"]),
            })
    df_s2_raw = pd.DataFrame(s2_rows)
    df_s2_agg = (
        df_s2_raw.groupby("epoch", as_index=False)
        .agg(
            n_folds=("fold", "count"),
            train_loss_mean=("train_loss", "mean"),
            val_r_mean=("val_all978_r", "mean"),
            val_r_std=("val_all978_r", "std"),
        )
    )
    df_s2_agg["val_r_std"] = df_s2_agg["val_r_std"].fillna(0.0)
    df_s2_agg.to_csv(EVAL_TABLES / "stage2_rptec_transfer_curves.csv", index=False)

    # 3 & 4. Stage 2 6-method benchmark on real human RPTEC/TERT1 (978 genes)
    df_s2_bench = pd.read_csv(RENCURE_OUT / "tables/stage2_rptec_benchmark.csv")
    df_s2_bench.to_csv(EVAL_TABLES / "stage2_rptec_benchmark.csv", index=False)

    # 5. Static Human Tissue GTEx v8 Gene Expansion Benchmark (1,134 non-landmark renal genes)
    sb = json.loads((RENCURE_OUT / "tables/stage_b_gse92743_b1b2_benchmark.json").read_text())
    gnn = json.loads((RENCURE_OUT / "tables/stage_b_gnn_benchmark.json").read_text())
    ols_w = (717 * sb["Broad_Official_OLS"]["within_tissue"]["bi717"]["gene_pearson_mean"]
             + 108 * sb["Broad_Official_OLS"]["within_tissue"]["inf108"]["gene_pearson_mean"]) / 825.0
    ols_o = (717 * sb["Broad_Official_OLS"]["bi717_vs_gtex_v8"]["gene_pearson_mean"]
             + 108 * sb["Broad_Official_OLS"]["inf108_vs_gtex_v8"]["gene_pearson_mean"]) / 825.0
    static_rows = [
        {
            "method": "Broad Official OLS",
            "genes_covered": 825,
            "within_tissue_gene_r": round(float(ols_w), 4),
            "overall_gene_r": round(float(ols_o), 4),
        },
        {
            "method": "Ridge Regression",
            "genes_covered": 1134,
            "within_tissue_gene_r": round(float(sb["Ridge_Baseline"]["within_tissue"]["all1134"]["gene_pearson_mean"]), 4),
            "overall_gene_r": round(float(sb["Ridge_Baseline"]["all1134"]["gene_pearson_mean"]), 4),
        },
        {
            "method": "GeneExpressionGNN",
            "genes_covered": 1134,
            "within_tissue_gene_r": round(float(gnn["GeneExpressionGNN_B1B2"]["test"]["within_tissue"]["all1134"]["gene_pearson_mean"]), 4),
            "overall_gene_r": round(float(gnn["GeneExpressionGNN_B1B2"]["test"]["all1134"]["gene_pearson_mean"]), 4),
        },
        {
            "method": "RenCure Stage B",
            "genes_covered": 1134,
            "within_tissue_gene_r": round(float(sb["RenCure_StageB_B1B2_5Seed"]["within_tissue"]["all1134"]["gene_pearson_mean"]), 4),
            "overall_gene_r": round(float(sb["RenCure_StageB_B1B2_5Seed"]["all1134"]["gene_pearson_mean"]), 4),
        },
    ]
    pd.DataFrame(static_rows).to_csv(EVAL_TABLES / "stage3_static_gtex_benchmark.csv", index=False)

    # 6 & 7. Stage 3 Oracle & End-to-End 2,070-gene real perturbation benchmark
    df_s3 = pd.read_csv(RENCURE_OUT / "tables/stage3_end2end_2112_benchmark.csv")
    df_s3.to_csv(EVAL_TABLES / "stage3_end2end_2112_benchmark.csv", index=False)

    # 8. External untouched LINCS Primary HPTEC validation
    df_hptec = pd.read_csv(RENCURE_OUT / "tables/external_hptec_3stage.csv")
    df_hptec.to_csv(EVAL_TABLES / "external_hptec_3stage.csv", index=False)

    # 9. External GSE215254 2D monolayer & 3D kidney tubuloids (Stage 3 Zero-Shot)
    df_gse = pd.read_csv(RENCURE_OUT / "tables/external_gse215254_tubuloid.csv")
    df_gse.to_csv(EVAL_TABLES / "external_gse215254_tubuloid.csv", index=False)

    # 10. Real human GTEx v8 Kidney - Cortex dose monotonicity & organ specificity
    audit = json.loads((RENCURE_OUT / "tables/stage3_human_kidney_audit.json").read_text())
    dm = audit["human_kidney_dose_monotonicity_2112"]
    sp = audit["human_organ_specificity_2112"]
    dose_rows = []
    for i, dv in enumerate(dm["doses_uM"]):
        dose_rows.append({
            "dose_uM": dv,
            "raw_mean_norm_2112": dm["mean_norm_by_dose"][i],
            "zero_ref_mean_norm_2112": dm["rel_mean_norm_by_dose"][i],
            "rel_strict_pass_rate": dm["rel_strict_monotonic_pass_rate"],
            "rel_mean_spearman_r": dm["rel_mean_spearman_r"],
            "r_kidney_vs_lung_2112": sp["r_kidney_vs_lung_2112"],
            "r_kidney_vs_liver_2112": sp["r_kidney_vs_liver_2112"],
        })
    pd.DataFrame(dose_rows).to_csv(EVAL_TABLES / "human_kidney_dose_monotonicity.csv", index=False)

    print("Prepared all 8 verified CSV tables in", EVAL_TABLES)
    for fp in sorted(EVAL_TABLES.glob("*.csv")):
        df = pd.read_csv(fp)
        print(f"  {fp.name:<40s} rows={len(df):3d} cols={len(df.columns):2d}")


if __name__ == "__main__":
    main()
