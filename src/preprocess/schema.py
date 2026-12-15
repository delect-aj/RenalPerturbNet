"""Unified standardized metadata schema and validation utilities for RenalPerturbNet."""
from __future__ import annotations

from typing import Iterable
import numpy as np
import pandas as pd

SCHEMA_COLUMNS = [
    "sample_id",
    "data_tier",
    "study_id",
    "plate_or_batch_id",
    "control_sample_id",
    "cell_id",
    "cell_rrid",
    "cell_parent_id",
    "cell_type",
    "lineage",
    "species",
    "is_kidney",
    "is_cancer",
    "assay_type",
    "background_stimulus",
    "differentiation_state",
    "inchikey",
    "inchikey_14",
    "canonical_smiles",
    "murcko_scaffold",
    "butina_cluster",
    "dose_uM",
    "log10_dose",
    "time_h",
    "n_replicates_or_cells",
    "qc_replicate_corr",
    "tas",
    "cytotoxicity_flag",
    "source_accession",
    "license",
    "split_fold",
]

VALID_TIERS = {"tier1", "tier2a", "tier2b", "tier3"}
VALID_ASSAY_TYPES = {
    "l1000_l3",
    "bulk_rnaseq",
    "scRNA_pb",
    "snRNA_pb",
}
VALID_SPLITS = {
    "unassigned",
    "pretrain",
    "renal_train",
    "renal_val",
    "cond_tuple_test",
    "ood_drug_test",
    "ood_cell_test",
    "double_ood_test",
    "baseline_pool",
    "external_validation",
}


def empty_schema_df() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in SCHEMA_COLUMNS})


def standardize_obs_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all 31 schema columns exist with canonical types and column order."""
    out = df.copy()
    defaults = {
        "sample_id": "",
        "data_tier": "tier1",
        "study_id": "",
        "plate_or_batch_id": "NA",
        "control_sample_id": "NA",
        "cell_id": "",
        "cell_rrid": "NA",
        "cell_parent_id": "NA",
        "cell_type": "Unknown",
        "lineage": "Unknown",
        "species": "Homo sapiens",
        "is_kidney": False,
        "is_cancer": False,
        "assay_type": "bulk_rnaseq",
        "background_stimulus": "basal",
        "differentiation_state": "NA",
        "inchikey": "NA",
        "inchikey_14": "NA",
        "canonical_smiles": "NA",
        "murcko_scaffold": "NA",
        "butina_cluster": "NA",
        "dose_uM": np.nan,
        "log10_dose": np.nan,
        "time_h": np.nan,
        "n_replicates_or_cells": 1,
        "qc_replicate_corr": np.nan,
        "tas": np.nan,
        "cytotoxicity_flag": False,
        "source_accession": "",
        "license": "Open-Access",
        "split_fold": "unassigned",
    }
    for col in SCHEMA_COLUMNS:
        if col not in out.columns:
            out[col] = defaults[col]

    str_cols = [
        "sample_id", "data_tier", "study_id", "plate_or_batch_id", "control_sample_id",
        "cell_id", "cell_rrid", "cell_parent_id", "cell_type", "lineage", "species",
        "assay_type", "background_stimulus", "differentiation_state", "inchikey",
        "inchikey_14", "canonical_smiles", "murcko_scaffold", "butina_cluster",
        "source_accession", "license", "split_fold",
    ]
    for c in str_cols:
        out[c] = out[c].fillna(defaults[c]).astype(str)

    for c in ("is_kidney", "is_cancer", "cytotoxicity_flag"):
        out[c] = out[c].fillna(False).astype(bool)

    for c in ("dose_uM", "log10_dose", "time_h", "qc_replicate_corr", "tas"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float32)

    out["n_replicates_or_cells"] = (
        pd.to_numeric(out["n_replicates_or_cells"], errors="coerce")
        .fillna(1)
        .astype(np.int32)
    )

    return out[SCHEMA_COLUMNS]


def validate_obs_df(df: pd.DataFrame, allow_duplicate_sample_id: bool = False) -> dict:
    """Validate schema completeness, allowed enums, and key invariants."""
    missing_cols = [c for c in SCHEMA_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing schema columns: {missing_cols}")
    if not allow_duplicate_sample_id and df["sample_id"].duplicated().any():
        dups = df[df["sample_id"].duplicated()]["sample_id"].head(5).tolist()
        raise ValueError(f"Duplicate sample_id detected: {dups}")

    bad_tiers = set(df["data_tier"].unique()) - VALID_TIERS
    if bad_tiers:
        raise ValueError(f"Invalid data_tier values: {bad_tiers}")

    bad_assays = set(df["assay_type"].unique()) - VALID_ASSAY_TYPES
    if bad_assays:
        raise ValueError(f"Invalid assay_type values: {bad_assays}")

    bad_splits = set(df["split_fold"].unique()) - VALID_SPLITS
    if bad_splits:
        raise ValueError(f"Invalid split_fold values: {bad_splits}")

    return {
        "n_rows": int(len(df)),
        "tiers": df["data_tier"].value_counts().to_dict(),
        "assays": df["assay_type"].value_counts().to_dict(),
        "n_unique_inchikey14": int(df.loc[df["inchikey_14"] != "NA", "inchikey_14"].nunique()),
        "n_unique_cell_parent": int(df["cell_parent_id"].nunique()),
        "n_kidney": int(df["is_kidney"].sum()),
        "n_non_cancer": int((~df["is_cancer"]).sum()),
    }
