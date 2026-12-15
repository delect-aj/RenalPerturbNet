"""Assemble unified 31-column Phase 1 metadata table across all datasets, enforce deduplication, and emit QC audit."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/public/home/dongb/RenalPerturbNet/src")
from preprocess.schema import SCHEMA_COLUMNS, standardize_obs_df, validate_obs_df

DATA = Path("/public/home/dongb/RenalPerturbNet/data")
INTERIM = DATA / "interim"
PROC = DATA / "processed"
QC_OUT = Path("/public/home/dongb/RenalPerturbNet/outputs/qc_reports")
PROC.mkdir(parents=True, exist_ok=True)
QC_OUT.mkdir(parents=True, exist_ok=True)


def build_tier1_and_tier2b_from_lincs_meta() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert LINCS paired instances (or MODZ if extracted) into Tier 1 + isolated Tier 2B tables."""
    modz_obs = INTERIM / "tier1_lincs2020/l1000_l3_modz_obs.parquet"
    if modz_obs.exists():
        df = pd.read_parquet(modz_obs)
        # Route kidney immortalized/cancer cells (HA1E, HEK293, HEK293T, NKDBA, RCC10RGB) to Tier 2B
        t2b_mask = df["cell_id"].isin({"HA1E", "HEK293", "HEK293T", "NKDBA", "RCC10RGB", "786O", "ACHN", "CAKI1", "A498"})
        t2b = df[t2b_mask].copy()
        t2b["data_tier"] = "tier2b"
        t2b["split_fold"] = "unassigned"
        t1 = df[~t2b_mask].copy()
        return t1, t2b

    # Before level3_beta_trt_cp finishes extracting, aggregate paired metadata by (cell_rrid, inchikey_14, dose_uM, time_h)
    inst = pd.read_parquet(INTERIM / "tier1_lincs2020/l1000_paired_instances_meta.parquet")
    grp_cols = ["cell_rrid", "inchikey_14", "dose_uM", "time_h"]
    agg = (
        inst.groupby(grp_cols, sort=False)
        .agg(
            cell_id=("cell_iname", "first"),
            cell_parent_id=("cell_parent_id", "first"),
            lineage=("lineage", "first"),
            is_kidney=("is_kidney", "first"),
            is_cancer=("is_cancer", "first"),
            inchikey=("inchikey", "first"),
            canonical_smiles=("canonical_smiles", "first"),
            murcko_scaffold=("murcko_scaffold", "first"),
            butina_cluster=("butina_cluster", "first"),
            log10_dose=("log10_dose", "first"),
            ctl_group_key=("ctl_group_key", "first"),
            n_reps=("sample_id", "size"),
            cc_q75=("cc_q75", "median"),
            tas=("tas", "median"),
        )
        .reset_index()
    )
    agg["sample_id"] = (
        "LINCS2020_" + agg["cell_rrid"] + "_" + agg["inchikey_14"] + "_"
        + agg["dose_uM"].map(lambda x: f"{x:.6g}uM") + "_" + agg["time_h"].map(lambda x: f"{x:.4g}h")
    )
    agg["data_tier"] = np.where(
        agg["cell_id"].isin({"HA1E", "HEK293", "HEK293T", "NKDBA", "RCC10RGB", "786O", "ACHN", "CAKI1", "A498"}),
        "tier2b",
        "tier1",
    )
    agg["study_id"] = "LINCS2020"
    agg["plate_or_batch_id"] = agg["ctl_group_key"]
    agg["control_sample_id"] = "DMSO_MEDIAN_" + agg["ctl_group_key"]
    agg["cell_type"] = agg["lineage"]
    agg["species"] = "Homo sapiens"
    agg["assay_type"] = "l1000_l3"
    agg["background_stimulus"] = "basal"
    agg["differentiation_state"] = "NA"
    agg["n_replicates_or_cells"] = agg["n_reps"]
    agg["qc_replicate_corr"] = agg["cc_q75"]
    agg["cytotoxicity_flag"] = False
    agg["source_accession"] = "CMap_LINCS2020_Level3"
    agg["license"] = "NIH-Open"
    agg["split_fold"] = np.where(agg["data_tier"] == "tier2b", "unassigned", "pretrain")

    full = standardize_obs_df(agg)
    return full[full["data_tier"] == "tier1"].copy(), full[full["data_tier"] == "tier2b"].copy()


def main() -> None:
    t0 = time.time()
    frames = []

    t1_lincs, t2b_lincs = build_tier1_and_tier2b_from_lincs_meta()
    t2b_lincs.to_parquet(INTERIM / "tier2_renal_perturb/tier2b_renal_control_obs.parquet", index=False)
    frames.extend([t1_lincs, t2b_lincs])

    # Tier 2A
    t2a_obs = INTERIM / "tier2_renal_perturb/tier2a_renal_perturb_obs.parquet"
    if t2a_obs.exists():
        frames.append(pd.read_parquet(t2a_obs))

    # Tier 3
    for fn in [
        "kpmp_gse183276_obs.parquet",
        "kpmp_gse211785_obs.parquet",
        "geo_kidney_bulk_obs.parquet",
    ]:
        p = INTERIM / "tier3_renal_baselines" / fn
        if p.exists():
            frames.append(pd.read_parquet(p))

    master = standardize_obs_df(pd.concat(frames, ignore_index=True))

    # Cross-tier global deduplication check on perturbation tuples (prefer tier2a > tier2b > tier1)
    tier_rank = {"tier2a": 0, "tier2b": 1, "tier1": 2, "tier3": 3}
    master["_trank"] = master["data_tier"].map(tier_rank)
    pert_mask = master["inchikey_14"] != "NA"
    n_before = len(master)
    pert_df = (
        master[pert_mask]
        .sort_values("_trank")
        .drop_duplicates(subset=["study_id", "cell_rrid", "inchikey_14", "dose_uM", "time_h", "background_stimulus", "differentiation_state", "plate_or_batch_id"], keep="first")
    )
    non_pert_df = master[~pert_mask]
    master = pd.concat([pert_df, non_pert_df], ignore_index=True).drop(columns=["_trank"])
    n_dedup_removed = n_before - len(master)

    summary = validate_obs_df(master)
    master.to_parquet(PROC / "phase1_master_obs.parquet", index=False)

    # Detailed audit
    chem_df = pd.read_parquet(INTERIM / "chem/standardized_compounds.parquet")

    audit = {
        "schema_validation": summary,
        "deduplicated_removed": int(n_dedup_removed),
        "chem_master": {
            "total_standardized_records": int(len(chem_df)),
            "unique_inchikey14": int(chem_df["inchikey_14"].nunique()),
            "unique_butina_clusters": int(chem_df["butina_cluster"].nunique()),
        },
        "tier_breakdown": master.groupby("data_tier").agg(
            n_samples=("sample_id", "size"),
            n_studies=("study_id", "nunique"),
            n_cells=("cell_parent_id", "nunique"),
            n_inchikey14=("inchikey_14", lambda s: int((s != "NA").sum() and s[s != "NA"].nunique())),
            n_non_cancer=("is_cancer", lambda s: int((~s).sum())),
            n_kidney=("is_kidney", "sum"),
        ).to_dict(orient="index"),
        "async_status": {
            "lincs_l3_modz_extracted": (INTERIM / "tier1_lincs2020/l1000_l3_modz_deltaX.npy").exists(),
            "lincs_l3_dmso_x0_extracted": (INTERIM / "tier1_lincs2020/l1000_plate_dmso_x0.npy").exists(),
            "kpmp_gse211785_extracted": (INTERIM / "tier3_renal_baselines/kpmp_gse211785_obs.parquet").exists(),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    (QC_OUT / "phase1_data_audit.json").write_text(json.dumps(audit, indent=2))
    md_lines = [
        "# RenalPerturbNet Phase 1 Data Audit Report",
        "",
        f"- **Master Schema Rows**: `{summary['n_rows']:,}` (dedup removed: `{n_dedup_removed}`)",
        f"- **Chemical Master**: `{audit['chem_master']['unique_inchikey14']:,}` unique `inchikey_14` skeletons across `{audit['chem_master']['unique_butina_clusters']:,}` Butina clusters (Tanimoto <= 0.4)",
        "",
        "## Tier Breakdown",
        "| Tier | Samples | Studies | Unique Cell/Donor Parents | Unique Compounds | Non-Cancer Samples | Kidney Samples |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tier in ["tier1", "tier2a", "tier2b", "tier3"]:
        if tier in audit["tier_breakdown"]:
            d = audit["tier_breakdown"][tier]
            md_lines.append(
                f"| `{tier}` | {d['n_samples']:,} | {d['n_studies']:,} | {d['n_cells']:,} | {d['n_inchikey14']:,} | {d['n_non_cancer']:,} | {d['n_kidney']:,} |"
            )
    md_lines.extend([
        "",
        "## Async Extraction Status",
        f"- `lincs_l3_dmso_x0_extracted`: `{audit['async_status']['lincs_l3_dmso_x0_extracted']}`",
        f"- `lincs_l3_modz_extracted`: `{audit['async_status']['lincs_l3_modz_extracted']}`",
        f"- `kpmp_gse211785_extracted`: `{audit['async_status']['kpmp_gse211785_extracted']}`",
    ])
    (QC_OUT / "phase1_data_audit.md").write_text("\n".join(md_lines) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
