#!/usr/bin/env python3
"""
Pure-LINCS Single-Platform Data Cleaning (UniCure-inspired preprocessing).

Reads aligned LINCS 2020 matrices from data/processed/aligned/, restores native
L1000 Level 3 deltaX scale, applies strict QC and standard timepoint filtering,
maps baseline expression monotonically onto UniCure's native LINCS Level 3 scale,
separates all 7 kidney-lineage cell lines cleanly from non-kidney lines, and
writes verified arrays under data/processed/lincs_clean/.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import rankdata

REPO_ROOT = Path("/home/dongbiao/RenalPerturbNet")
SRC_ALIGNED = REPO_ROOT / "data/processed/aligned"
UNICURE_TEST = REPO_ROOT / "results/benchmark/external/UniCure/data/test/Test.parquet"
OUT_DIR = REPO_ROOT / "data/processed/lincs_clean"

KIDNEY_CELL_IDS = {"HA1E", "HEK293", "HEK293T", "NKDBA", "HPTEC", "RCC10RGB", "G401"}


def quantile_map_to_l3(x0_978: np.ndarray, ref_sorted: np.ndarray) -> np.ndarray:
    """Rank-quantile map (N, 978) baseline profiles onto native LINCS L3 control scale."""
    out = np.empty_like(x0_978, dtype=np.float32)
    ref_q = np.linspace(0.0, 1.0, len(ref_sorted))
    g_denom = float(x0_978.shape[1] - 1)
    for i in range(x0_978.shape[0]):
        q = (rankdata(x0_978[i], method="average") - 1.0) / g_denom
        out[i] = np.interp(q, ref_q, ref_sorted).astype(np.float32)
    return out


def validate_smiles_set(smiles_series: pd.Series) -> set[str]:
    uniq = [s for s in smiles_series.dropna().unique().tolist() if str(s).strip() != ""]
    valid = set()
    for s in uniq:
        if Chem.MolFromSmiles(str(s)) is not None:
            valid.add(str(s))
    return valid


def process_cohort(
    cohort_name: str,
    df: pd.DataFrame,
    pan_x0_mm,
    pan_dx_mm,
    kc_x0_mm,
    kc_dx_mm,
    scale_factor: float,
    ref_sorted: np.ndarray,
    out_dir: Path,
) -> dict:
    # Deduplicate (cell_id, inchikey_14, dose_uM, time_h) if any duplicates exist
    key_cols = ["cell_id", "inchikey_14", "dose_uM", "time_h"]
    dup_mask = df.duplicated(subset=key_cols, keep=False)
    n_dups = int(dup_mask.sum())

    # Sort deterministically for clean indexing
    df = df.sort_values(["cell_id", "inchikey_14", "time_h", "dose_uM", "sample_id"]).reset_index(drop=True)

    # Extract raw blocks in chunks from source memmaps
    n = len(df)
    src_is_kc = (df["_src"].to_numpy() == "kc")
    src_row = df["_src_row"].to_numpy(dtype=np.int64)

    x0_l3 = np.empty((n, 978), dtype=np.float32)
    dx_2113 = np.empty((n, 2113), dtype=np.float32)

    chunk = 20000
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        is_kc_c = src_is_kc[s:e]
        rows_c = src_row[s:e]

        x0_blk = np.empty((e - s, 978), dtype=np.float32)
        dx_blk = np.empty((e - s, 2113), dtype=np.float32)

        pan_pos = np.where(~is_kc_c)[0]
        kc_pos = np.where(is_kc_c)[0]
        if len(pan_pos) > 0:
            x0_blk[pan_pos] = np.asarray(pan_x0_mm[rows_c[pan_pos], :978], dtype=np.float32)
            dx_blk[pan_pos] = np.asarray(pan_dx_mm[rows_c[pan_pos], :2113], dtype=np.float32)
        if len(kc_pos) > 0:
            x0_blk[kc_pos] = np.asarray(kc_x0_mm[rows_c[kc_pos], :978], dtype=np.float32)
            dx_blk[kc_pos] = np.asarray(kc_dx_mm[rows_c[kc_pos], :2113], dtype=np.float32)

        # Undo old cross-platform scaling to restore native LINCS L3 deltaX units
        dx_blk /= scale_factor
        x0_l3[s:e] = quantile_map_to_l3(x0_blk, ref_sorted)
        dx_2113[s:e] = dx_blk

    # Handle any duplicate condition rows by averaging their matrices
    if n_dups > 0:
        grp_ids = df.groupby(key_cols, sort=False).ngroup().to_numpy()
        n_uniq = int(grp_ids.max() + 1)
        x0_avg = np.zeros((n_uniq, 978), dtype=np.float64)
        dx_avg = np.zeros((n_uniq, 2113), dtype=np.float64)
        cnts = np.bincount(grp_ids, minlength=n_uniq)[:, None].astype(np.float64)
        np.add.at(x0_avg, grp_ids, x0_l3)
        np.add.at(dx_avg, grp_ids, dx_2113)
        x0_l3 = (x0_avg / cnts).astype(np.float32)
        dx_2113 = (dx_avg / cnts).astype(np.float32)
        df = df.drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)
        n = len(df)

    # Filter out any non-finite rows if present
    finite_mask = np.all(np.isfinite(x0_l3), axis=1) & np.all(np.isfinite(dx_2113), axis=1)
    if not np.all(finite_mask):
        n_drop = int((~finite_mask).sum())
        print(f"  [{cohort_name}] Dropped {n_drop} non-finite rows")
        df = df.loc[finite_mask].reset_index(drop=True)
        x0_l3 = x0_l3[finite_mask]
        dx_2113 = dx_2113[finite_mask]
        n = len(df)

    dx_978 = np.ascontiguousarray(dx_2113[:, :978], dtype=np.float32)

    df_out = df.drop(columns=["_src", "_src_row"]).copy()
    df_out["log10_dose"] = np.log10(df_out["dose_uM"].to_numpy(dtype=np.float64)).astype(np.float32)

    assert np.all(np.isfinite(x0_l3)) and np.all(np.isfinite(dx_978)) and np.all(np.isfinite(dx_2113))
    assert float(x0_l3.min()) >= 2.0 and float(x0_l3.max()) <= 15.5

    obs_path = out_dir / f"lincs_{cohort_name}_obs.parquet"
    df_out.to_parquet(obs_path, index=False)
    np.save(out_dir / f"lincs_{cohort_name}_X0_l3_978.npy", x0_l3)
    np.save(out_dir / f"lincs_{cohort_name}_deltaX_978.npy", dx_978)
    np.save(out_dir / f"lincs_{cohort_name}_deltaX_2113.npy", dx_2113)

    stats = {
        "rows": int(n),
        "duplicate_rows_merged": int(n_dups),
        "unique_cells": int(df_out["cell_id"].nunique()),
        "unique_drugs_ik14": int(df_out["inchikey_14"].nunique()),
        "time_h_counts": {str(k): int(v) for k, v in df_out["time_h"].value_counts().to_dict().items()},
        "cell_counts_top10": {str(k): int(v) for k, v in df_out["cell_id"].value_counts().head(10).to_dict().items()},
        "X0_l3_978_min_max_mean": [round(float(x0_l3.min()), 4), round(float(x0_l3.max()), 4), round(float(x0_l3.mean()), 4)],
        "deltaX_978_min_max_std": [round(float(dx_978.min()), 4), round(float(dx_978.max()), 4), round(float(dx_978.std()), 4)],
    }
    print(f"[Clean] Saved lincs_{cohort_name}: {stats['rows']:,} rows, {stats['unique_cells']} cells, {stats['unique_drugs_ik14']:,} drugs")
    return stats


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sf_df = pd.read_parquet(SRC_ALIGNED / "platform_scale_factors.parquet")
    scale_factor = float(sf_df.loc[sf_df["assay"] == "l1000_l3", "scale_factor"].iloc[0])
    print(f"[Clean] Loaded l1000_l3 scale_factor = {scale_factor:.6f} (restoring native deltaX scale)")

    tp_df = pd.read_parquet(UNICURE_TEST)
    ref_sorted = np.sort(tp_df.iloc[:, 1:].to_numpy(dtype=np.float64).ravel())
    print(f"[Clean] UniCure LINCS L3 control ref range: [{ref_sorted[0]:.4f}, {ref_sorted[-1]:.4f}], mean={ref_sorted.mean():.4f}")

    pan_obs = pd.read_parquet(SRC_ALIGNED / "lincs_pan_aligned_obs.parquet")
    pan_obs["_src"] = "pan"
    pan_obs["_src_row"] = np.arange(len(pan_obs), dtype=np.int64)

    kc_obs = pd.read_parquet(SRC_ALIGNED / "lincs_kidney_ctrl_aligned_obs.parquet")
    kc_obs["_src"] = "kc"
    kc_obs["_src_row"] = np.arange(len(kc_obs), dtype=np.int64)

    combined = pd.concat([pan_obs, kc_obs], ignore_index=True)
    n_raw = len(combined)
    print(f"[Clean] Combined raw LINCS rows: {n_raw:,}")

    # Apply UniCure-inspired single-platform LINCS cleaning filters
    valid_smiles = validate_smiles_set(combined["canonical_smiles"])
    keep_mask = (
        combined["time_h"].isin([6.0, 24.0])
        & (combined["qc_replicate_corr"].fillna(-1.0) >= 0.2)
        & (combined["dose_uM"].fillna(-1.0) > 0.0)
        & (~combined["cytotoxicity_flag"].fillna(False))
        & combined["inchikey_14"].notna()
        & combined["canonical_smiles"].isin(valid_smiles)
    )
    cleaned = combined.loc[keep_mask].copy()
    print(f"[Clean] After 6h/24h + QC>=0.2 + valid dose/SMILES filter: {len(cleaned):,} / {n_raw:,} rows")

    # Separate ALL kidney-lineage cells from non-kidney cells
    is_kid = cleaned["cell_id"].isin(KIDNEY_CELL_IDS) | (cleaned["lineage"].fillna("").str.lower() == "kidney")
    cleaned["is_kidney"] = is_kid
    kid_df = cleaned.loc[is_kid].copy()
    nonkid_df = cleaned.loc[~is_kid].copy()

    # Safety assertion: zero kidney cell IDs in nonkidney cohort
    assert not nonkid_df["cell_id"].isin(KIDNEY_CELL_IDS).any(), "Kidney cells leaked into nonkidney!"
    assert not (nonkid_df["lineage"].fillna("").str.lower() == "kidney").any(), "Kidney lineage leaked into nonkidney!"

    pan_x0_mm = np.load(SRC_ALIGNED / "lincs_pan_aligned_X0.npy", mmap_mode="r")
    pan_dx_mm = np.load(SRC_ALIGNED / "lincs_pan_aligned_deltaX.npy", mmap_mode="r")
    kc_x0_mm = np.load(SRC_ALIGNED / "lincs_kidney_ctrl_aligned_X0.npy", mmap_mode="r")
    kc_dx_mm = np.load(SRC_ALIGNED / "lincs_kidney_ctrl_aligned_deltaX.npy", mmap_mode="r")

    nonkid_stats = process_cohort("nonkidney", nonkid_df, pan_x0_mm, pan_dx_mm, kc_x0_mm, kc_dx_mm, scale_factor, ref_sorted, OUT_DIR)
    kid_stats = process_cohort("kidney", kid_df, pan_x0_mm, pan_dx_mm, kc_x0_mm, kc_dx_mm, scale_factor, ref_sorted, OUT_DIR)

    # Copy shared gene space & pathway matrices
    for fn in ["core_gene_space.parquet", "decoupler_progeny.parquet", "l1000_loss_mask.npy", "l1000_soft_loss_mask.npy"]:
        shutil.copy2(SRC_ALIGNED / fn, OUT_DIR / fn)

    summary = {
        "raw_lincs_rows": int(n_raw),
        "clean_total_rows": int(nonkid_stats["rows"] + kid_stats["rows"]),
        "restored_scale_factor": scale_factor,
        "filters": {
            "time_h": [6.0, 24.0],
            "qc_replicate_corr_min": 0.2,
            "dose_uM": "> 0",
            "cytotoxicity_flag": False,
            "valid_rdkit_smiles": True,
            "x0_baseline_scale": "UniCure LINCS L3 control rank-quantile [2.07, 15.0]",
        },
        "kidney_cell_ids": sorted(KIDNEY_CELL_IDS),
        "nonkidney": nonkid_stats,
        "kidney": kid_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(OUT_DIR / "cleaning_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Clean] Done in {time.time() - t0:.2f}s. Summary saved to {OUT_DIR / 'cleaning_summary.json'}")


if __name__ == "__main__":
    main()
