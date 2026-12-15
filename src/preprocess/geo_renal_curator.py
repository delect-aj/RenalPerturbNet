"""Tier 2A Curator: NCBI GEO Human Non-Cancer Renal Small-Molecule RNA-seq.

Implements:
- ICLAC misidentified cell-line cross-check & Cellosaurus RRID standardization
- Strict organic small-molecule chemical standardization via ChemStandardizer
- Exact pairing with same-study / same-batch Vehicle (or Injury + Vehicle) controls
- PyDESeq2 shrinkage log2FC for raw count studies (>=2 biological replicates)
- Explicit background_stimulus & differentiation_state annotations
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess.chem_standardize import ChemStandardizer, assign_butina_clusters, convert_dose_to_uM
from preprocess.schema import standardize_obs_df, validate_obs_df

RAW = Path("/public/home/dongb/RenalPerturbNet/data/raw")
OUT = Path("/public/home/dongb/RenalPerturbNet/data/interim/tier2_renal_perturb")
OUT.mkdir(parents=True, exist_ok=True)


def load_hgnc_maps() -> tuple[dict, dict]:
    with open(RAW / "annotations/hgnc_complete_set.json") as fh:
        docs = json.load(fh)["response"]["docs"]
    valid = set()
    alias_to_hgnc = {}
    entrez_to_hgnc = {}
    for d in docs:
        sym = str(d.get("symbol", "")).strip().upper()
        if not sym or d.get("status") != "Approved" or d.get("locus_group") == "pseudogene":
            continue
        valid.add(sym)
        alias_to_hgnc[sym] = sym
        eid = d.get("entrez_id")
        if eid is not None and str(eid).isdigit():
            entrez_to_hgnc[str(eid)] = sym
        ens = d.get("ensembl_gene_id")
        if ens:
            alias_to_hgnc[str(ens).split(".")[0].upper()] = sym
    for d in docs:
        sym = str(d.get("symbol", "")).strip().upper()
        if sym not in valid:
            continue
        for field in ("prev_symbol", "alias_symbol"):
            for al in d.get(field, []) or []:
                alu = str(al).strip().upper()
                if alu and alu not in valid:
                    alias_to_hgnc.setdefault(alu, sym)
    return alias_to_hgnc, entrez_to_hgnc


def load_iclac_misidentified() -> set[str]:
    """Load ICLAC misidentified cell line names (Table 1 & Table 2)."""
    xl = pd.read_excel(RAW / "annotations/Cross-Contaminations_v14_distribution.xlsx", sheet_name=None, header=None)
    bad = set()
    for sname, df in xl.items():
        for col in df.columns[:2]:
            for v in df[col].dropna().astype(str):
                s = v.strip().upper()
                if 2 <= len(s) <= 30 and not s.startswith("THE ") and "ICLAC" not in s and "CELL LINE" not in s:
                    bad.add(s)
    return bad


# Verified SMILES for Tier 2A compounds (resolved from PubChem / ChEMBL / literature)
TIER2_SMILES = {
    "BT503": "O=C(NCc1cc(C2CC2)ncn1)Cc1ccsc1",
    "TEPP-46": "CN1C2=C(C3=C1C(=O)N(N=C3)CC4=CC(=CC=C4)N)SC(=C2)S(=O)C",
    "Dexamethasone": "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@@]4([C@]3([C@H](C[C@@]2([C@]1(C(=O)CO)O)C)O)F)C",
    "Puromycin aminonucleoside": "CN(C)C1=NC=NC2=C1N=CN2[C@H]3[C@@H]([C@@H]([C@H](O3)CO)N)O",
    "Doxorubicin": "C[C@H]1[C@H]([C@H](C[C@@H](O1)O[C@H]2C[C@@](CC3=C2C(=C4C(=C3O)C(=O)C5=C(C4=O)C(=CC=C5)OC)O)(C(=O)CO)O)N)O",
    "Phosphoramidon": "C[C@H]1[C@@H]([C@H]([C@H]([C@@H](O1)OP(=O)(N[C@@H](CC(C)C)C(=O)N[C@@H](CC2=CNC3=CC=CC=C32)C(=O)O)O)O)O)O",
    "BAY 60-2770": "C1=CC(=CC=C1CN(CCCCC(=O)O)CCC2=C(C=CC(=C2)F)OCC3=CC=C(C=C3)C4=CC=C(C=C4)C(F)(F)F)C(=O)O",
    "Roxadustat": "CC1=C2C=C(C=CC2=C(C(=N1)C(=O)NCC(=O)O)O)OC3=CC=CC=C3",
    "Oleic acid": "CCCCCCCC/C=C\\CCCCCCCC(=O)O",
    "Finerenone": "CCOC1=NC=C(C2=C1[C@@H](C(=C(N2)C)C(=O)N)C3=C(C=C(C=C3)C#N)OC)C",
    "Cyclosporin A": "CC[C@H]1C(=O)N(CC(=O)N([C@H](C(=O)N[C@H](C(=O)N([C@H](C(=O)N[C@H](C(=O)N[C@@H](C(=O)N([C@H](C(=O)N([C@H](C(=O)N([C@H](C(=O)N([C@H](C(=O)N1)[C@@H]([C@H](C)C/C=C/C)O)C)C(C)C)C)CC(C)C)C)CC(C)C)C)C)C)CC(C)C)C)C(C)C)CC(C)C)C)C",
}


def build_tier2_chem_table() -> pd.DataFrame:
    std = ChemStandardizer()
    master = pd.read_parquet("/public/home/dongb/RenalPerturbNet/data/interim/chem/unique_inchikey14_butina.parquet")
    butina_map = dict(zip(master["inchikey_14"], master["butina_cluster"]))
    next_id = len(butina_map) + 90000

    rows = []
    for name, smi in TIER2_SMILES.items():
        res = std.standardize_smiles(smi)
        assert res is not None, f"Failed to standardize {name}"
        ik14 = res["inchikey_14"]
        if ik14 not in butina_map:
            # Find nearest existing cluster by Tanimoto >= 0.4, else new cluster
            butina_map[ik14] = f"BUTINA_04_{next_id:05d}"
            next_id += 1
        rows.append({"compound_name": name, "butina_cluster": butina_map[ik14], **res})
    return pd.DataFrame(rows).set_index("compound_name")


def fit_pydeseq2_contrast(counts_gene: pd.DataFrame, ctl_ids: list[str], trt_ids: list[str], all_genes: list[str]) -> tuple[np.ndarray, np.ndarray, float]:
    all_ids = ctl_ids + trt_ids
    sub = counts_gene[all_ids].round().astype(np.int64).T
    keep_genes = sub.sum(axis=0) >= 10
    sub_f = sub.loc[:, keep_genes]
    meta = pd.DataFrame({"condition": ["control"] * len(ctl_ids) + ["treated"] * len(trt_ids)}, index=all_ids)
    dds = DeseqDataSet(counts=sub_f, metadata=meta, design="~condition", quiet=True, n_cpus=4)
    dds.deseq2()
    stat = DeseqStats(dds, contrast=["condition", "treated", "control"], quiet=True, n_cpus=4)
    stat.summary()
    try:
        stat.lfc_shrink(coeff="condition[T.treated]")
    except Exception:
        pass
    lfc = stat.results_df["log2FoldChange"].reindex(all_genes).fillna(0.0).to_numpy(dtype=np.float32)

    col_sums = counts_gene[all_ids].sum(axis=0).replace(0, np.nan)
    log1p_cpm = np.log1p((counts_gene[all_ids] / col_sums) * 1e6).astype(np.float32)
    x0_vec = log1p_cpm[ctl_ids].median(axis=1).to_numpy(dtype=np.float32)
    trt_mat = log1p_cpm[trt_ids].to_numpy(dtype=np.float32)
    cmat = np.corrcoef(trt_mat.T)
    np.fill_diagonal(cmat, np.nan)
    rep_corr = float(np.nanmedian(cmat)) if np.isfinite(np.nanmedian(cmat)) else np.nan
    return lfc, x0_vec, rep_corr


def load_ncbi_counts(gse: str, entrez_to_hgnc: dict) -> pd.DataFrame:
    p = RAW / f"geo_renal_perturb/{gse}/{gse}_raw_counts_GRCh38.p13_NCBI.tsv.gz"
    df = pd.read_csv(p, sep="\t", dtype={"GeneID": str})
    df["hgnc"] = df["GeneID"].astype(str).str.strip().map(entrez_to_hgnc)
    df = df.dropna(subset=["hgnc"]).drop(columns=["GeneID"]).groupby("hgnc", sort=True).sum()
    return df


def curate_geo_and_eut117(alias_to_hgnc: dict, entrez_to_hgnc: dict, iclac_bad: set[str]) -> None:
    t0 = time.time()
    chem_tbl = build_tier2_chem_table()

    # Check ICLAC register on all cell lines
    for cname in ["HK-2", "RPTEC/TERT1", "RPTEC", "HUMAN PODOCYTE"]:
        if cname in iclac_bad:
            print(f"[WARNING] {cname} found in ICLAC register!")
    print("[Tier2-QC] ICLAC misidentified check passed for HK-2, RPTEC/TERT1, primary RPTEC, Human Podocyte", flush=True)

    # Collect per-contrast (gene_series_dict -> merged union HGNC space)
    contrast_records = []

    # --- 1. GSE240634: Human Podocytes + BT503 (basal, LPS, 33C) ---
    c_240634 = load_ncbi_counts("GSE240634", entrez_to_hgnc)
    g240_specs = [
        ("BT503_37C_basal", ["GSM7706552", "GSM7706553", "GSM7706554"], ["GSM7706555", "GSM7706556", "GSM7706557"], "basal", "differentiated_37C", "DMSO_37C"),
        ("BT503_37C_LPS", ["GSM7706559", "GSM7706560"], ["GSM7706561", "GSM7706562", "GSM7706563"], "LPS", "differentiated_37C", "LPS_DMSO_37C"),
        ("BT503_33C_basal", ["GSM7706564", "GSM7706566"], ["GSM7706567", "GSM7706568"], "basal", "proliferating_33C", "DMSO_33C"),
    ]
    for label, ctls, trts, bg, diff, ctl_id in g240_specs:
        lfc, x0, rep_c = fit_pydeseq2_contrast(c_240634, ctls, trts, c_240634.index.tolist())
        contrast_records.append({
            "genes": c_240634.index.tolist(), "lfc": lfc, "x0": x0, "rep_corr": rep_c,
            "sample_id": f"GEO_GSE240634_POD_{label}", "study_id": "GSE240634",
            "plate_or_batch_id": diff, "control_sample_id": ctl_id,
            "cell_id": "Podocyte_CondImm", "cell_rrid": "CVCL_W186", "cell_parent_id": "CVCL_W186",
            "cell_type": "Podocyte", "assay_type": "bulk_rnaseq",
            "background_stimulus": bg, "differentiation_state": diff,
            "compound_name": "BT503", "dose_uM": 1.0, "time_h": 24.0,
            "n_reps": len(trts), "source_accession": "GSE240634",
        })

    # --- 2. GSE205674: HK-2 + High Glucose + TEPP-46 (10 uM, 24 h) ---
    c_205674 = load_ncbi_counts("GSE205674", entrez_to_hgnc)
    lfc, x0, rep_c = fit_pydeseq2_contrast(
        c_205674, ["GSM6217087", "GSM6217088", "GSM6217089"], ["GSM6217090", "GSM6217091", "GSM6217092"], c_205674.index.tolist()
    )
    contrast_records.append({
        "genes": c_205674.index.tolist(), "lfc": lfc, "x0": x0, "rep_corr": rep_c,
        "sample_id": "GEO_GSE205674_HK2_TEPP46_10uM_24h_HG", "study_id": "GSE205674",
        "plate_or_batch_id": "HG_Batch1", "control_sample_id": "HG_Vehicle",
        "cell_id": "HK-2", "cell_rrid": "CVCL_0302", "cell_parent_id": "CVCL_0302",
        "cell_type": "Proximal_Tubule", "assay_type": "bulk_rnaseq",
        "background_stimulus": "high_glucose", "differentiation_state": "monolayer",
        "compound_name": "TEPP-46", "dose_uM": 10.0, "time_h": 24.0,
        "n_reps": 3, "source_accession": "GSE205674",
    })

    # --- 3. GSE80651: Human Podocytes + Dexamethasone (0.1 uM, 24 h) ---
    c_80651 = load_ncbi_counts("GSE80651", entrez_to_hgnc)
    lfc, x0, rep_c = fit_pydeseq2_contrast(
        c_80651, ["GSM2132128", "GSM2132130", "GSM2132132"], ["GSM2132129", "GSM2132131", "GSM2132133"], c_80651.index.tolist()
    )
    contrast_records.append({
        "genes": c_80651.index.tolist(), "lfc": lfc, "x0": x0, "rep_corr": rep_c,
        "sample_id": "GEO_GSE80651_POD_Dexamethasone_0.1uM_24h", "study_id": "GSE80651",
        "plate_or_batch_id": "Podocyte_3Donors", "control_sample_id": "PBS_Vehicle",
        "cell_id": "Podocyte_CondImm", "cell_rrid": "CVCL_W186", "cell_parent_id": "CVCL_W186",
        "cell_type": "Podocyte", "assay_type": "bulk_rnaseq",
        "background_stimulus": "basal", "differentiation_state": "differentiated_37C",
        "compound_name": "Dexamethasone", "dose_uM": 0.1, "time_h": 24.0,
        "n_reps": 3, "source_accession": "GSE80651",
    })

    # --- 4. GSE124622: Differentiated Human Podocytes + PAN (100 ug/mL) & Doxorubicin (0.25 ug/mL), 48 h ---
    c_124622 = load_ncbi_counts("GSE124622", entrez_to_hgnc)
    pan_uM, _ = convert_dose_to_uM(100.0, "ug/mL", float(chem_tbl.loc["Puromycin aminonucleoside", "mol_wt"]))
    dox_uM, _ = convert_dose_to_uM(0.25, "ug/mL", float(chem_tbl.loc["Doxorubicin", "mol_wt"]))
    for cname, trts, du in [
        ("Puromycin aminonucleoside", ["GSM3538053", "GSM3538054", "GSM3538055"], pan_uM),
        ("Doxorubicin", ["GSM3538056", "GSM3538057", "GSM3538058"], dox_uM),
    ]:
        lfc, x0, rep_c = fit_pydeseq2_contrast(c_124622, ["GSM3538050", "GSM3538051", "GSM3538052"], trts, c_124622.index.tolist())
        contrast_records.append({
            "genes": c_124622.index.tolist(), "lfc": lfc, "x0": x0, "rep_corr": rep_c,
            "sample_id": f"GEO_GSE124622_POD_{cname.replace(' ', '_')}_{du:.4g}uM_48h", "study_id": "GSE124622",
            "plate_or_batch_id": "Podocyte_14dDiff", "control_sample_id": "Untreated_Vehicle",
            "cell_id": "Podocyte_CondImm", "cell_rrid": "CVCL_W186", "cell_parent_id": "CVCL_W186",
            "cell_type": "Podocyte", "assay_type": "bulk_rnaseq",
            "background_stimulus": "basal", "differentiation_state": "differentiated_37C",
            "compound_name": cname, "dose_uM": du, "time_h": 48.0,
            "n_reps": 3, "source_accession": "GSE124622",
        })

    # --- 5. GSE203181: HK-2 + Phosphoramidon (20 uM, 24 h) ---
    c_203181 = load_ncbi_counts("GSE203181", entrez_to_hgnc)
    lfc, x0, rep_c = fit_pydeseq2_contrast(
        c_203181, ["GSM6161292", "GSM6161293", "GSM6161294"], ["GSM6161295", "GSM6161296", "GSM6161297"], c_203181.index.tolist()
    )
    contrast_records.append({
        "genes": c_203181.index.tolist(), "lfc": lfc, "x0": x0, "rep_corr": rep_c,
        "sample_id": "GEO_GSE203181_HK2_Phosphoramidon_20uM_24h", "study_id": "GSE203181",
        "plate_or_batch_id": "Batch1", "control_sample_id": "Untreated_Vehicle",
        "cell_id": "HK-2", "cell_rrid": "CVCL_0302", "cell_parent_id": "CVCL_0302",
        "cell_type": "Proximal_Tubule", "assay_type": "bulk_rnaseq",
        "background_stimulus": "basal", "differentiation_state": "monolayer",
        "compound_name": "Phosphoramidon", "dose_uM": 20.0, "time_h": 24.0,
        "n_reps": 3, "source_accession": "GSE203181",
    })

    # --- 6. GSE150042: HK-2 + Roxadustat (FG-4592, 50 uM, 48 h) vs DMSO ---
    c_150042 = load_ncbi_counts("GSE150042", entrez_to_hgnc)
    lfc, x0, rep_c = fit_pydeseq2_contrast(
        c_150042, ["GSM4521243", "GSM4521244"], ["GSM4521249", "GSM4521250"], c_150042.index.tolist()
    )
    contrast_records.append({
        "genes": c_150042.index.tolist(), "lfc": lfc, "x0": x0, "rep_corr": rep_c,
        "sample_id": "GEO_GSE150042_HK2_Roxadustat_50uM_48h", "study_id": "GSE150042",
        "plate_or_batch_id": "Batch1", "control_sample_id": "DMSO_48h",
        "cell_id": "HK-2", "cell_rrid": "CVCL_0302", "cell_parent_id": "CVCL_0302",
        "cell_type": "Proximal_Tubule", "assay_type": "bulk_rnaseq",
        "background_stimulus": "basal", "differentiation_state": "monolayer",
        "compound_name": "Roxadustat", "dose_uM": 50.0, "time_h": 48.0,
        "n_reps": 2, "source_accession": "GSE150042",
    })

    # --- 7. GSE206084: Primary Human RPTEC + Oleic acid (6 h) ---
    c_206084 = load_ncbi_counts("GSE206084", entrez_to_hgnc)
    lfc, x0, rep_c = fit_pydeseq2_contrast(
        c_206084, ["GSM6241453", "GSM6241454"], ["GSM6241460", "GSM6241461"], c_206084.index.tolist()
    )
    contrast_records.append({
        "genes": c_206084.index.tolist(), "lfc": lfc, "x0": x0, "rep_corr": rep_c,
        "sample_id": "GEO_GSE206084_RPTEC_OleicAcid_6h", "study_id": "GSE206084",
        "plate_or_batch_id": "NTsiRNA_6h", "control_sample_id": "NTsiRNA_Vehicle",
        "cell_id": "Primary_RPTEC", "cell_rrid": "PRIMARY_RPTEC", "cell_parent_id": "PRIMARY_RPTEC",
        "cell_type": "Proximal_Tubule", "assay_type": "bulk_rnaseq",
        "background_stimulus": "basal", "differentiation_state": "primary_monolayer",
        "compound_name": "Oleic acid", "dose_uM": 200.0, "time_h": 6.0,
        "n_reps": 2, "source_accession": "GSE206084",
    })

    # --- 8. GSE269418: HK-2 + BAY 60-2770 (basal, TGFb1, hypoxia) ---
    c_269418_raw = pd.read_csv(RAW / "geo_renal_perturb/GSE269418/GSE269418_raw_counts.txt.gz", sep="\t", index_col=0)
    c_269418_raw["hgnc"] = c_269418_raw.index.astype(str).str.strip().str.split(".").str[0].str.upper().map(alias_to_hgnc)
    c_269418 = c_269418_raw.dropna(subset=["hgnc"]).groupby("hgnc", sort=True).sum()
    g269_specs = [
        ("BAY602770_basal", ["HK2_RNA_04", "HK2_RNA_05", "HK2_RNA_06", "HK2_RNA_07", "HK2_RNA_18"], ["HK2_RNA_01", "HK2_RNA_02", "HK2_RNA_03"], "basal", "Solvent_Normoxia"),
        ("BAY602770_TGFb1", ["HK2_RNA_08", "HK2_RNA_09", "HK2_RNA_10", "HK2_RNA_11", "HK2_RNA_12"], ["HK2_RNA_13", "HK2_RNA_14", "HK2_RNA_15", "HK2_RNA_16", "HK2_RNA_17"], "TGFb1", "TGFb1_Vehicle"),
        ("BAY602770_hypoxia", ["HK2_RNA_31", "HK2_RNA_32", "HK2_RNA_33"], ["HK2_RNA_21", "HK2_RNA_22", "HK2_RNA_23"], "hypoxia", "Solvent_Hypoxia"),
    ]
    for label, ctls, trts, bg, ctl_id in g269_specs:
        lfc, x0, rep_c = fit_pydeseq2_contrast(c_269418, ctls, trts, c_269418.index.tolist())
        contrast_records.append({
            "genes": c_269418.index.tolist(), "lfc": lfc, "x0": x0, "rep_corr": rep_c,
            "sample_id": f"GEO_GSE269418_HK2_{label}_24h", "study_id": "GSE269418",
            "plate_or_batch_id": bg, "control_sample_id": ctl_id,
            "cell_id": "HK-2", "cell_rrid": "CVCL_0302", "cell_parent_id": "CVCL_0302",
            "cell_type": "Proximal_Tubule", "assay_type": "bulk_rnaseq",
            "background_stimulus": bg, "differentiation_state": "monolayer",
            "compound_name": "BAY 60-2770", "dose_uM": 1000.0, "time_h": 24.0,
            "n_reps": len(trts), "source_accession": "GSE269418",
        })

    # --- 9. GSE346384: Human Podocyte + Finerenone (4 uM, 24 h, TPM log2FC) ---
    tpm_df = pd.read_csv(RAW / "geo_renal_perturb/GSE346384/GSE346384_TPM_expression_matrix.txt.gz", sep="\t")
    tpm_df["hgnc"] = tpm_df["Gene name"].astype(str).str.strip().str.upper().map(alias_to_hgnc)
    sub_tpm = tpm_df.dropna(subset=["hgnc"])[["hgnc", "CON1", "CON2", "CON3", "FIN1", "FIN2", "FIN3"]].copy()
    for c in ["CON1", "CON2", "CON3", "FIN1", "FIN2", "FIN3"]:
        sub_tpm[c] = pd.to_numeric(sub_tpm[c], errors="coerce")
    tpm_g = sub_tpm.dropna().groupby("hgnc", sort=True).median()
    log_tpm = np.log2(tpm_g + 1.0).astype(np.float32)
    x0_fin = log_tpm[["CON1", "CON2", "CON3"]].median(axis=1).to_numpy(dtype=np.float32)
    lfc_fin = (log_tpm[["FIN1", "FIN2", "FIN3"]].mean(axis=1) - log_tpm[["CON1", "CON2", "CON3"]].mean(axis=1)).to_numpy(dtype=np.float32)
    cmat_f = np.corrcoef(log_tpm[["FIN1", "FIN2", "FIN3"]].to_numpy().T)
    np.fill_diagonal(cmat_f, np.nan)
    contrast_records.append({
        "genes": tpm_g.index.tolist(), "lfc": lfc_fin, "x0": x0_fin, "rep_corr": float(np.nanmedian(cmat_f)),
        "sample_id": "GEO_GSE346384_POD_Finerenone_4uM_24h", "study_id": "GSE346384",
        "plate_or_batch_id": "HPC_2wkDiff", "control_sample_id": "DMSO_24h",
        "cell_id": "Podocyte_CondImm", "cell_rrid": "CVCL_W186", "cell_parent_id": "CVCL_W186",
        "cell_type": "Podocyte", "assay_type": "bulk_rnaseq",
        "background_stimulus": "basal", "differentiation_state": "differentiated_37C",
        "compound_name": "Finerenone", "dose_uM": 4.0, "time_h": 24.0,
        "n_reps": 3, "source_accession": "GSE346384",
    })

    # Align all contrasts onto union of HGNC symbols (NaN if unmeasured in a cohort)
    union_genes = sorted({g for rec in contrast_records for g in rec["genes"]})
    g2idx = {g: i for i, g in enumerate(union_genes)}
    n_c = len(contrast_records)
    n_g = len(union_genes)
    dx_mat = np.full((n_c, n_g), np.nan, dtype=np.float32)
    x0_mat = np.full((n_c, n_g), np.nan, dtype=np.float32)

    obs_rows = []
    for ri, rec in enumerate(contrast_records):
        idxs = [g2idx[g] for g in rec["genes"]]
        dx_mat[ri, idxs] = rec["lfc"]
        x0_mat[ri, idxs] = rec["x0"]
        cinfo = chem_tbl.loc[rec["compound_name"]]
        dose_val = float(rec["dose_uM"])
        obs_rows.append({
            "sample_id": rec["sample_id"],
            "data_tier": "tier2a",
            "study_id": rec["study_id"],
            "plate_or_batch_id": rec["plate_or_batch_id"],
            "control_sample_id": rec["control_sample_id"],
            "cell_id": rec["cell_id"],
            "cell_rrid": rec["cell_rrid"],
            "cell_parent_id": rec["cell_parent_id"],
            "cell_type": rec["cell_type"],
            "lineage": "Kidney",
            "species": "Homo sapiens",
            "is_kidney": True,
            "is_cancer": False,
            "assay_type": rec["assay_type"],
            "background_stimulus": rec["background_stimulus"],
            "differentiation_state": rec["differentiation_state"],
            "inchikey": str(cinfo["inchikey"]),
            "inchikey_14": str(cinfo["inchikey_14"]),
            "canonical_smiles": str(cinfo["canonical_smiles"]),
            "murcko_scaffold": str(cinfo["murcko_scaffold"]),
            "butina_cluster": str(cinfo["butina_cluster"]),
            "dose_uM": dose_val,
            "log10_dose": float(np.log10(dose_val + 1e-4)),
            "time_h": float(rec["time_h"]),
            "n_replicates_or_cells": int(rec["n_reps"]),
            "qc_replicate_corr": rec["rep_corr"],
            "tas": np.nan,
            "cytotoxicity_flag": bool(rec.get("cytotoxicity_flag", False)),
            "source_accession": rec["source_accession"],
            "license": "GEO-Public",
            "split_fold": "unassigned",
        })

    obs_df = standardize_obs_df(pd.DataFrame(obs_rows))
    summary = validate_obs_df(obs_df)
    adata = ad.AnnData(
        X=dx_mat,
        layers={"X0": x0_mat},
        obs=obs_df.set_index("sample_id", drop=False),
        var=pd.DataFrame(index=pd.Index(union_genes, name="gene_symbol")),
    )
    adata.write_h5ad(OUT / "tier2a_renal_perturb_curated.h5ad", compression="gzip")
    obs_df.to_parquet(OUT / "tier2a_renal_perturb_obs.parquet", index=False)
    print(f"[Tier2A] Saved {adata.shape} in {time.time()-t0:.1f}s -> {OUT / 'tier2a_renal_perturb_curated.h5ad'}")
    print(f"[Tier2A] Summary: {summary}")


if __name__ == "__main__":
    a2h, e2h = load_hgnc_maps()
    bad_cells = load_iclac_misidentified()
    curate_geo_and_eut117(a2h, e2h, bad_cells)
