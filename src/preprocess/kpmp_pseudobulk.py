"""Tier 3: Aggregate KPMP & Susztak single-cell / single-nucleus atlases into modality-separated Pseudo-Bulk profiles.

Explicitly separates scRNA-seq (scRNA_pb) and snRNA-seq (snRNA_pb) and aggregates linear-scale counts
by (donor_id, disease_group, assay_type, cell_type) with >= 50 cells per group -> log1p(CPM).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess.schema import standardize_obs_df, validate_obs_df

# Standard nephron & interstitial cell types (10-12 classes + myeloid)
SUBCLASS_L1_TO_CELLTYPE = {
    "POD": "Podocyte",
    "PT": "Proximal_Tubule",
    "TAL": "Thick_Ascending_Limb",
    "DCT": "Distal_Convoluted_Tubule",
    "CNT": "Connecting_Tubule",
    "PC": "Collecting_Duct_PC",
    "IC": "Collecting_Duct_IC",
    "EC": "Endothelial",
    "FIB": "Fibroblast",
    "DTL": "Descending_Thin_Limb",
    "ATL": "Ascending_Thin_Limb",
    "PEC": "Parietal_Epithelial",
}

SUBCLASS_L2_OVERRIDE = {
    "MC": "Mesangial",
    "VSMC/P": "VSMC_Pericyte",
    "VSMC": "VSMC_Pericyte",
    "dVSMC": "VSMC_Pericyte",
    "MAC-M2": "Macrophage",
    "ncMON": "Monocyte_Macrophage",
    "cDC": "Dendritic_Cell",
    "pDC": "Dendritic_Cell",
    "cycMNP": "Macrophage",
    "EC-GC": "Glomerular_Endothelial",
}

GSE211785_CLUSTER_TO_CELLTYPE = {
    "PT_S1": "Proximal_Tubule",
    "PT_S2": "Proximal_Tubule",
    "PT_S3": "Proximal_Tubule",
    "iPT": "Proximal_Tubule",
    "C_TAL": "Thick_Ascending_Limb",
    "M_TAL": "Thick_Ascending_Limb",
    "Macula_Densa": "Thick_Ascending_Limb",
    "DCT1": "Distal_Convoluted_Tubule",
    "DCT2": "Distal_Convoluted_Tubule",
    "CNT": "Connecting_Tubule",
    "PC": "Collecting_Duct_PC",
    "IC_A": "Collecting_Duct_IC",
    "IC_B": "Collecting_Duct_IC",
    "Podo": "Podocyte",
    "PEC": "Parietal_Epithelial",
    "DTL": "Descending_Thin_Limb",
    "ATL": "Ascending_Thin_Limb",
    "Endo_Peritubular": "Endothelial",
    "Enod_Lym": "Endothelial",
    "Endo_GC": "Glomerular_Endothelial",
    "Fib": "Fibroblast",
    "MyoFib": "Fibroblast",
    "GS_Stromal": "Fibroblast",
    "Mes": "Mesangial",
    "VSMC/Pericyte": "VSMC_Pericyte",
    "Mac": "Macrophage",
    "CD14_Mono": "Macrophage",
    "CD16_Mono": "Macrophage",
    "cDC": "Dendritic_Cell",
    "pDC": "Dendritic_Cell",
}


def map_kpmp_cell_type(obs: pd.DataFrame) -> pd.Series:
    l1 = obs["subclass.l1"].astype(str)
    l2 = obs["subclass.l2"].astype(str) if "subclass.l2" in obs.columns else pd.Series("", index=obs.index)
    mapped = l1.map(SUBCLASS_L1_TO_CELLTYPE).fillna("Other_Renal")
    override = l2.map(SUBCLASS_L2_OVERRIDE)
    return override.fillna(mapped)


def _finalize_pseudobulk_outputs(
    pb_rows: list[np.ndarray],
    obs_records: list[dict],
    var_out: pd.DataFrame,
    out_h5ad: Path,
    out_obs_parquet: Path,
    tag: str,
) -> pd.DataFrame:
    mat = np.vstack(pb_rows).astype(np.float32)
    obs_df = standardize_obs_df(pd.DataFrame(obs_records))
    summary = validate_obs_df(obs_df)

    obs_indexed = obs_df.set_index("sample_id", drop=False)
    obs_indexed.index.name = "index"
    pb_adata = ad.AnnData(X=mat, obs=obs_indexed, var=var_out)

    out_h5ad.parent.mkdir(parents=True, exist_ok=True)
    pb_adata.write_h5ad(out_h5ad, compression="gzip")
    obs_df.to_parquet(out_obs_parquet, index=False)
    print(f"[{tag}] Saved {pb_adata.shape} -> {out_h5ad}", flush=True)
    print(f"[{tag}] Summary: {summary}", flush=True)
    return obs_df


def aggregate_kpmp_gse183276(
    h5ad_path: Path,
    out_h5ad: Path,
    out_obs_parquet: Path,
    min_cells: int = 50,
) -> pd.DataFrame:
    print(f"[KPMP] Reading {h5ad_path} ...", flush=True)
    adata = ad.read_h5ad(h5ad_path)
    obs = adata.obs.copy()

    if adata.raw is not None:
        X_raw = adata.raw.X
        var_df = adata.raw.var.copy()
    else:
        X_raw = adata.X
        var_df = adata.var.copy()

    if not sparse.issparse(X_raw):
        X_raw = sparse.csr_matrix(X_raw)
    else:
        X_raw = X_raw.tocsr()

    susp = obs["suspension_type"].astype(str).str.lower()
    obs["assay_track"] = np.where(susp == "nucleus", "snRNA_pb", np.where(susp == "cell", "scRNA_pb", "unknown"))

    cond_l1 = obs["condition.l1"].astype(str)
    obs["disease_group"] = cond_l1
    obs["std_cell_type"] = map_kpmp_cell_type(obs)

    valid_mask = (
        (obs["assay_track"].isin(["scRNA_pb", "snRNA_pb"]))
        & (~obs["std_cell_type"].isin(["Other_Renal"]))
        & (obs["donor_id"].notna())
    )
    obs_v = obs[valid_mask].copy()
    obs_v["_row_idx"] = np.flatnonzero(valid_mask)

    group_cols = ["donor_id", "disease_group", "assay_track", "std_cell_type"]
    grouped = obs_v.groupby(group_cols, observed=True)

    pb_rows = []
    obs_records = []
    for (donor, disease, atype, ctype), grp in grouped:
        n_cells = len(grp)
        if n_cells < min_cells:
            continue
        idx = grp["_row_idx"].to_numpy()
        summed = np.asarray(X_raw[idx].sum(axis=0)).ravel().astype(np.float64)
        total = summed.sum()
        if total <= 0:
            continue
        cpm = (summed / total) * 1e6
        pb_rows.append(np.log1p(cpm).astype(np.float32))

        cond2_mode = str(grp["condition.l2"].mode().iloc[0]) if "condition.l2" in grp.columns else disease
        bg_stim = "basal" if disease == "Ref" else cond2_mode
        sample_id = f"KPMP_GSE183276_{donor}_{disease}_{atype}_{ctype}".replace(" ", "_").replace("/", "_")
        obs_records.append({
            "sample_id": sample_id,
            "data_tier": "tier3",
            "study_id": "GSE183276_KPMP",
            "plate_or_batch_id": f"{atype}_{disease}",
            "control_sample_id": "NA",
            "cell_id": f"KPMP_{ctype}_{disease}",
            "cell_rrid": f"PRIMARY_{ctype.upper()}",
            "cell_parent_id": f"DONOR_KPMP_{donor}",
            "cell_type": ctype,
            "lineage": "Kidney",
            "species": "Homo sapiens",
            "is_kidney": True,
            "is_cancer": False,
            "assay_type": atype,
            "background_stimulus": bg_stim,
            "differentiation_state": "primary_tissue",
            "inchikey": "NA",
            "inchikey_14": "NA",
            "canonical_smiles": "NA",
            "murcko_scaffold": "NA",
            "butina_cluster": "NA",
            "dose_uM": np.nan,
            "log10_dose": np.nan,
            "time_h": np.nan,
            "n_replicates_or_cells": int(n_cells),
            "qc_replicate_corr": np.nan,
            "tas": np.nan,
            "cytotoxicity_flag": False,
            "source_accession": "GSE183276",
            "license": "CC-BY-4.0",
            "split_fold": "baseline_pool",
        })

    var_out = pd.DataFrame(index=var_df.index.astype(str))
    var_out["ensembl_id"] = var_df.index.astype(str)
    var_out["gene_symbol"] = var_df["feature_name"].astype(str).values if "feature_name" in var_df.columns else var_df.index.astype(str)
    if "feature_biotype" in var_df.columns:
        var_out["feature_biotype"] = var_df["feature_biotype"].astype(str).values

    return _finalize_pseudobulk_outputs(pb_rows, obs_records, var_out, out_h5ad, out_obs_parquet, "KPMP")


def aggregate_kpmp_gse211785(
    h5ad_path: Path,
    meta_path: Path,
    out_h5ad: Path,
    out_obs_parquet: Path,
    min_cells: int = 50,
    chunk_size: int = 20000,
) -> pd.DataFrame:
    """Aggregate Susztak GSE211785 RNA cells (StudyName==1, SC_RNA/SN_RNA) from backed AnnData.raw."""
    print(f"[GSE211785] Inspecting backed {h5ad_path} ...", flush=True)
    adata = ad.read_h5ad(h5ad_path, backed="r")
    obs = adata.obs.copy()

    meta = pd.read_csv(meta_path, index_col=0)
    orig_to_group = meta.groupby("orig_ident")["group"].first().to_dict()

    # Keep only Susztak GSE211785 RNA cells (StudyName==1; StudyName==0 overlaps KPMP GSE183276)
    tech_str = obs["tech"].astype(str)
    obs["assay_track"] = np.where(
        tech_str == "SN_RNA",
        "snRNA_pb",
        np.where(tech_str == "SC_RNA", "scRNA_pb", "unknown"),
    )
    obs["disease_group"] = obs["orig_ident"].astype(str).map(orig_to_group).fillna("Unknown")
    obs["donor_id"] = obs["orig_ident"].astype(str).str.replace(r"\.(SC|SN)$", "", regex=True)
    obs["std_cell_type"] = obs["Cluster_Idents_New2"].astype(str).map(GSE211785_CLUSTER_TO_CELLTYPE).fillna("Other_Renal")

    valid_mask = (
        (obs["StudyName"] == 1)
        & (obs["assay_track"].isin(["scRNA_pb", "snRNA_pb"]))
        & (obs["disease_group"] != "Unknown")
        & (~obs["std_cell_type"].isin(["Other_Renal"]))
    )
    obs_v = obs[valid_mask].copy()
    obs_v["_row_idx"] = np.flatnonzero(valid_mask)
    print(f"[GSE211785] Valid RNA cells: {len(obs_v):,} across {obs_v['donor_id'].nunique()} donors", flush=True)

    group_cols = ["donor_id", "disease_group", "assay_track", "std_cell_type"]
    grouped = obs_v.groupby(group_cols, observed=True)

    # Filter eligible groups first and assign group ids per selected row for fast single-pass accumulation
    eligible_keys = []
    eligible_counts = []
    row_indices = []
    row_group_ids = []
    for key, grp in grouped:
        n_cells = len(grp)
        if n_cells < min_cells:
            continue
        gid = len(eligible_keys)
        eligible_keys.append(key)
        eligible_counts.append(n_cells)
        idx = grp["_row_idx"].to_numpy()
        row_indices.append(idx)
        row_group_ids.append(np.full(n_cells, gid, dtype=np.int32))

    all_rows = np.concatenate(row_indices)
    all_gids = np.concatenate(row_group_ids)
    order = np.argsort(all_rows)
    all_rows = all_rows[order]
    all_gids = all_gids[order]

    n_groups = len(eligible_keys)
    n_genes = adata.raw.shape[1]
    sums = np.zeros((n_groups, n_genes), dtype=np.float64)

    print(f"[GSE211785] Streaming {len(all_rows):,} cells into {n_groups} pseudobulk groups x {n_genes} genes ...", flush=True)
    for start in range(0, len(all_rows), chunk_size):
        end = min(start + chunk_size, len(all_rows))
        idx_chunk = all_rows[start:end]
        gid_chunk = all_gids[start:end]
        block = adata.raw.X[idx_chunk]
        if sparse.issparse(block):
            block = block.tocsr().copy()
            # raw.X is log1p(CP10K); invert to linear CP10K counts on nonzeros
            block.data = np.expm1(block.data).astype(np.float64)
            # Build (n_groups, len_chunk) indicator matrix to accumulate all groups in one sparse matmul
            ind = sparse.csr_matrix(
                (np.ones(len(gid_chunk), dtype=np.float64), (gid_chunk, np.arange(len(gid_chunk)))),
                shape=(n_groups, len(gid_chunk)),
            )
            sums += (ind @ block).toarray()
        else:
            lin = np.expm1(np.asarray(block, dtype=np.float64))
            np.add.at(sums, gid_chunk, lin)

    pb_rows = []
    obs_records = []
    for gid, (donor, disease, atype, ctype) in enumerate(eligible_keys):
        summed = sums[gid]
        total = summed.sum()
        if total <= 0:
            continue
        cpm = (summed / total) * 1e6
        pb_rows.append(np.log1p(cpm).astype(np.float32))

        bg_stim = "basal" if disease == "Control" else disease
        sample_id = f"GSE211785_{donor}_{disease}_{atype}_{ctype}".replace(" ", "_").replace("/", "_")
        obs_records.append({
            "sample_id": sample_id,
            "data_tier": "tier3",
            "study_id": "GSE211785_Susztak",
            "plate_or_batch_id": f"{atype}_{disease}",
            "control_sample_id": "NA",
            "cell_id": f"GSE211785_{ctype}_{disease}",
            "cell_rrid": f"PRIMARY_{ctype.upper()}",
            "cell_parent_id": f"DONOR_GSE211785_{donor}",
            "cell_type": ctype,
            "lineage": "Kidney",
            "species": "Homo sapiens",
            "is_kidney": True,
            "is_cancer": False,
            "assay_type": atype,
            "background_stimulus": bg_stim,
            "differentiation_state": "primary_tissue",
            "inchikey": "NA",
            "inchikey_14": "NA",
            "canonical_smiles": "NA",
            "murcko_scaffold": "NA",
            "butina_cluster": "NA",
            "dose_uM": np.nan,
            "log10_dose": np.nan,
            "time_h": np.nan,
            "n_replicates_or_cells": int(eligible_counts[gid]),
            "qc_replicate_corr": np.nan,
            "tas": np.nan,
            "cytotoxicity_flag": False,
            "source_accession": "GSE211785",
            "license": "CC-BY-4.0",
            "split_fold": "baseline_pool",
        })

    raw_var = adata.raw.var.copy()
    var_out = pd.DataFrame(index=raw_var.index.astype(str))
    var_out["gene_symbol"] = raw_var.index.astype(str)

    return _finalize_pseudobulk_outputs(pb_rows, obs_records, var_out, out_h5ad, out_obs_parquet, "GSE211785")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gse183276", "gse211785", "all"], default="gse183276")
    ap.add_argument("--h5ad", default="/public/home/dongb/RenalPerturbNet/data/raw/kpmp/kpmp_4cd166f1.h5ad")
    ap.add_argument("--out-h5ad", default="/public/home/dongb/RenalPerturbNet/data/interim/tier3_renal_baselines/kpmp_gse183276_pseudobulk.h5ad")
    ap.add_argument("--out-obs", default="/public/home/dongb/RenalPerturbNet/data/interim/tier3_renal_baselines/kpmp_gse183276_obs.parquet")
    ap.add_argument("--gse211785-h5ad", default="/public/home/dongb/RenalPerturbNet/data/raw/kpmp/GSE211785_Susztak_KPMP_SC_SN_ATAC_merged_PostSCVI_final.h5ad")
    ap.add_argument("--gse211785-meta", default="/public/home/dongb/RenalPerturbNet/data/raw/kpmp/GSE211785_metadata.txt.gz")
    ap.add_argument("--gse211785-out-h5ad", default="/public/home/dongb/RenalPerturbNet/data/interim/tier3_renal_baselines/kpmp_gse211785_pseudobulk.h5ad")
    ap.add_argument("--gse211785-out-obs", default="/public/home/dongb/RenalPerturbNet/data/interim/tier3_renal_baselines/kpmp_gse211785_obs.parquet")
    ap.add_argument("--min-cells", type=int, default=50)
    args = ap.parse_args()

    if args.dataset in ("gse183276", "all"):
        aggregate_kpmp_gse183276(Path(args.h5ad), Path(args.out_h5ad), Path(args.out_obs), min_cells=args.min_cells)
    if args.dataset in ("gse211785", "all"):
        aggregate_kpmp_gse211785(
            Path(args.gse211785_h5ad),
            Path(args.gse211785_meta),
            Path(args.gse211785_out_h5ad),
            Path(args.gse211785_out_obs),
            min_cells=args.min_cells,
        )
