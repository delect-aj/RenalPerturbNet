"""Standardize all compounds across LINCS2020 and Repurposing Hub."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/public/home/dongb/RenalPerturbNet/src")
from preprocess.chem_standardize import ChemStandardizer, assign_butina_clusters

RAW = Path("/public/home/dongb/RenalPerturbNet/data/raw")
OUT = Path("/public/home/dongb/RenalPerturbNet/data/interim/chem")
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    std = ChemStandardizer()
    raw_rows = []

    # 1. LINCS 2020 compoundinfo_beta.txt
    lincs_comp = pd.read_csv(RAW / "lincs2020/compoundinfo_beta.txt", sep="\t", dtype=str, low_memory=False)
    for pid, grp in lincs_comp.groupby("pert_id", sort=False):
        smis = grp["canonical_smiles"].dropna().tolist()
        names = grp["cmap_name"].dropna().tolist()
        if smis:
            raw_rows.append({
                "source": "LINCS2020",
                "source_compound_id": str(pid),
                "compound_name": str(names[0]) if names else str(pid),
                "raw_smiles": str(smis[0]),
            })

    # 2. Broad Repurposing Hub (for virtual screening & drug name lookup)
    repurp = pd.read_csv(RAW / "annotations/repurposing_samples.txt", sep="\t", comment="!", dtype=str, low_memory=False)
    for _, row in repurp.dropna(subset=["smiles"]).drop_duplicates(subset=["pert_iname"]).iterrows():
        raw_rows.append({
            "source": "REPURPOSING_HUB",
            "source_compound_id": str(row.get("broad_id", row["pert_iname"])),
            "compound_name": str(row["pert_iname"]),
            "raw_smiles": str(row["smiles"]),
        })

    print(f"[chem_master] Collected {len(raw_rows):,} raw compound records. Standardizing...", flush=True)

    std_records = []
    excluded_counts = {}
    for rec in raw_rows:
        res = std.standardize_smiles(rec["raw_smiles"])
        if res is None:
            excluded_counts[rec["source"]] = excluded_counts.get(rec["source"], 0) + 1
            continue
        std_records.append({**rec, **res})

    df = pd.DataFrame(std_records)
    print(f"[chem_master] Valid organic small molecules: {len(df):,} | Excluded (inorganic/metal/MW/invalid): {excluded_counts}", flush=True)

    # Global Butina clustering on unique inchikey_14 (Tanimoto <= 0.4)
    print(f"[chem_master] Clustering {df['inchikey_14'].nunique():,} unique inchikey_14 skeletons via Butina...", flush=True)
    clusters = assign_butina_clusters(df, smiles_col="canonical_smiles", key_col="inchikey_14", tanimoto_cutoff=0.4)
    df = df.merge(clusters[["inchikey_14", "butina_cluster"]], on="inchikey_14", how="left")

    df.to_parquet(OUT / "standardized_compounds.parquet", index=False)
    clusters.to_parquet(OUT / "unique_inchikey14_butina.parquet", index=False)
    print(f"[chem_master] Saved -> {OUT / 'standardized_compounds.parquet'} ({df['inchikey_14'].nunique():,} unique skeletons, {clusters['butina_cluster'].nunique():,} Butina clusters) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
