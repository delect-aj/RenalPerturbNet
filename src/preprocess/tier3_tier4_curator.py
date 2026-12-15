"""Human Kidney Bulk RNA-seq Baselines curator (NCBI GEO: GSE139061, GSE142025)."""
from __future__ import annotations

import gzip
import json
import re
import sys
import tarfile
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess.schema import standardize_obs_df, validate_obs_df

RAW = Path("/public/home/dongb/RenalPerturbNet/data/raw")
OUT_T3 = Path("/public/home/dongb/RenalPerturbNet/data/interim/tier3_renal_baselines")
OUT_T3.mkdir(parents=True, exist_ok=True)


def build_hgnc_maps() -> tuple[dict, dict, dict]:
    """Return (symbol_alias_to_hgnc, entrez_to_hgnc, ensembl_to_hgnc)."""
    with open(RAW / "annotations/hgnc_complete_set.json") as fh:
        hgnc_docs = json.load(fh)["response"]["docs"]

    valid_symbols = set()
    alias_to_hgnc = {}
    entrez_to_hgnc = {}
    ensembl_to_hgnc = {}

    for doc in hgnc_docs:
        sym = str(doc.get("symbol", "")).strip().upper()
        if not sym or doc.get("status") != "Approved":
            continue
        if str(doc.get("locus_group", "")) in ("pseudogene",):
            continue
        valid_symbols.add(sym)
        alias_to_hgnc[sym] = sym
        entrez = doc.get("entrez_id")
        if entrez is not None and str(entrez).isdigit():
            entrez_to_hgnc[str(entrez)] = sym
        ens = doc.get("ensembl_gene_id")
        if ens:
            ensembl_to_hgnc[str(ens).split(".")[0]] = sym

    for doc in hgnc_docs:
        sym = str(doc.get("symbol", "")).strip().upper()
        if sym not in valid_symbols:
            continue
        for field in ("prev_symbol", "alias_symbol"):
            for al in doc.get(field, []) or []:
                alu = str(al).strip().upper()
                if alu and alu not in valid_symbols:
                    alias_to_hgnc.setdefault(alu, sym)

    ncbi_df = pd.read_csv(
        RAW / "annotations/Homo_sapiens.gene_info.gz",
        sep="\t", dtype=str, usecols=["GeneID", "Symbol", "type_of_gene"],
    )
    for gid, sym, tog in zip(ncbi_df["GeneID"], ncbi_df["Symbol"], ncbi_df["type_of_gene"]):
        if tog in ("pseudo", "unknown"):
            continue
        symu = str(sym).strip().upper()
        if symu in valid_symbols:
            entrez_to_hgnc.setdefault(str(gid).strip(), symu)

    print(
        f"[Genes] HGNC valid={len(valid_symbols):,}, Entrez->HGNC={len(entrez_to_hgnc):,}, Ensembl->HGNC={len(ensembl_to_hgnc):,}",
        flush=True,
    )
    return alias_to_hgnc, entrez_to_hgnc, ensembl_to_hgnc


def parse_series_matrix(path: Path) -> tuple[list[dict], pd.DataFrame, str]:
    """Parse GEO series_matrix.txt.gz handling variable characteristic lines per sample."""
    tag_rows = []
    platform_id = ""
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!Sample_geo_accession"):
                tag_rows.append(("gsm", [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]))
            elif line.startswith("!Sample_title"):
                tag_rows.append(("title", [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]))
            elif line.startswith("!Sample_characteristics_ch1"):
                tag_rows.append(("char", [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]))
            elif line.startswith("!Sample_platform_id"):
                vals = [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
                tag_rows.append(("platform", vals))
                if vals:
                    platform_id = vals[0]
            elif line.startswith("!series_matrix_table_begin"):
                break
    n_samples = len(tag_rows[0][1]) if tag_rows else 0
    meta_list = [{"gsm": "", "platform": platform_id, "tags": []} for _ in range(n_samples)]
    for kind, vals in tag_rows:
        for i, v in enumerate(vals):
            if i < n_samples:
                if kind == "gsm":
                    meta_list[i]["gsm"] = v
                elif kind == "platform" and v:
                    meta_list[i]["platform"] = v
                else:
                    meta_list[i]["tags"].append(v)
    return meta_list, pd.DataFrame(), platform_id


def process_geo_bulk_rnaseq(alias_to_hgnc: dict) -> None:
    """Process human kidney Bulk RNA-seq GEO cohorts (GSE142025, GSE139061)."""
    print("[Baselines-GEO] Processing human kidney Bulk RNA-seq GEO cohorts...", flush=True)
    bulk_dir = RAW / "geo_renal_bulk"
    sample_frames = []
    obs_records = []

    for gse, fmt, default_comp in [
        ("GSE142025", "tar", "Whole_Kidney"),
        ("GSE139061", "csv", "Whole_Kidney"),
    ]:
        gdir = bulk_dir / gse
        if not gdir.exists():
            continue
        if fmt == "csv":
            csvs = list(gdir.glob("*.csv*"))
            if not csvs:
                continue
            raw_df = pd.read_csv(csvs[0], index_col=0)
            raw_df.index = [alias_to_hgnc.get(str(i).strip().upper()) for i in raw_df.index]
            raw_df = raw_df[raw_df.index.notna()].groupby(level=0).median()
            raw_df = raw_df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
            col_sums = raw_df.sum(axis=0).replace(0, np.nan)
            gene_df = np.log1p((raw_df / col_sums) * 1e6)
            col_names = []
            for c in gene_df.columns:
                sid = f"{gse}_{c}".replace(" ", "_")
                col_names.append(sid)
                cl = str(c).lower()
                bg = "basal" if any(k in cl for k in ("ref", "ctrl", "control", "norm")) else "AKI"
                obs_records.append({
                    "sample_id": sid, "data_tier": "tier3", "study_id": gse,
                    "plate_or_batch_id": "RNAseq", "control_sample_id": "NA",
                    "cell_id": f"Kidney_{default_comp}_{bg}",
                    "cell_rrid": f"PRIMARY_BULK_{default_comp.upper()}",
                    "cell_parent_id": f"DONOR_{gse}_{c}",
                    "cell_type": default_comp, "lineage": "Kidney", "species": "Homo sapiens",
                    "is_kidney": True, "is_cancer": False, "assay_type": "bulk_rnaseq",
                    "background_stimulus": bg, "differentiation_state": "primary_tissue",
                    "n_replicates_or_cells": 1, "source_accession": gse, "license": "GEO-Public",
                    "split_fold": "baseline_pool",
                })
            gene_df.columns = col_names
            sample_frames.append(gene_df)
            print(f"  [{gse}/RNAseqCSV] samples={gene_df.shape[1]}, genes={gene_df.shape[0]}", flush=True)
        else:
            ext = gdir / "extracted"
            if not ext.exists() and (gdir / "raw.tar").exists():
                with tarfile.open(gdir / "raw.tar") as tf:
                    tf.extractall(ext)
            mat_path = gdir / "matrix.txt.gz"
            smeta = {}
            if mat_path.exists():
                ml, _, _ = parse_series_matrix(mat_path)
                smeta = {m["gsm"]: " | ".join(m["tags"]).lower() for m in ml}
            cols_dict = {}
            for p in sorted(ext.glob("*.txt.gz")):
                m = re.match(r"^(GSM\d+)", p.name)
                gsm = m.group(1) if m else p.stem
                sub = pd.read_csv(p, sep="\t", header=None, names=["gene", "val"], compression="gzip", dtype=str)
                sub["val"] = pd.to_numeric(sub["val"], errors="coerce")
                if sub["val"].notna().sum() < 5000:
                    sub = pd.read_csv(p, sep="\t", compression="gzip")
                    sub.columns = ["gene", "val"] + list(sub.columns[2:])
                    sub["val"] = pd.to_numeric(sub["val"], errors="coerce")
                sub["hgnc"] = sub["gene"].astype(str).str.strip().str.upper().map(alias_to_hgnc)
                s = sub.dropna(subset=["hgnc", "val"]).groupby("hgnc")["val"].median()
                if len(s) >= 5000:
                    cols_dict[gsm] = s
            if cols_dict:
                raw_df = pd.DataFrame(cols_dict).fillna(0.0)
                col_sums = raw_df.sum(axis=0).replace(0, np.nan)
                gene_df = np.log1p((raw_df / col_sums) * 1e6)
                col_names = []
                for gsm in gene_df.columns:
                    sid = f"{gse}_{gsm}"
                    col_names.append(sid)
                    txt = smeta.get(gsm, gsm.lower())
                    bg = "basal" if any(k in txt for k in ("control", "normal", "healthy")) else "DKD"
                    obs_records.append({
                        "sample_id": sid, "data_tier": "tier3", "study_id": gse,
                        "plate_or_batch_id": "RNAseq", "control_sample_id": "NA",
                        "cell_id": f"Kidney_{default_comp}_{bg}",
                        "cell_rrid": f"PRIMARY_BULK_{default_comp.upper()}",
                        "cell_parent_id": f"DONOR_{gse}_{gsm}",
                        "cell_type": default_comp, "lineage": "Kidney", "species": "Homo sapiens",
                        "is_kidney": True, "is_cancer": False, "assay_type": "bulk_rnaseq",
                        "background_stimulus": bg, "differentiation_state": "primary_tissue",
                        "n_replicates_or_cells": 1, "source_accession": gse, "license": "GEO-Public",
                        "split_fold": "baseline_pool",
                    })
                gene_df.columns = col_names
                sample_frames.append(gene_df)
                print(f"  [{gse}/RNAseqTar] samples={gene_df.shape[1]}, genes={gene_df.shape[0]}", flush=True)

    all_df = pd.concat(sample_frames, axis=1)
    obs_df = standardize_obs_df(pd.DataFrame(obs_records))
    obs_df = obs_df.drop_duplicates(subset=["sample_id"]).reset_index(drop=True)
    all_df = all_df[obs_df["sample_id"].tolist()]
    validate_obs_df(obs_df)

    adata = ad.AnnData(
        X=all_df.to_numpy(dtype=np.float32).T,
        obs=obs_df.set_index("sample_id", drop=False),
        var=pd.DataFrame(index=all_df.index.astype(str)),
    )
    adata.write_h5ad(OUT_T3 / "geo_kidney_bulk_baselines.h5ad", compression="gzip")
    obs_df.to_parquet(OUT_T3 / "geo_kidney_bulk_obs.parquet", index=False)
    print(f"[Baselines-GEO] Saved {adata.shape} across {obs_df['study_id'].nunique()} studies", flush=True)


def main() -> None:
    t0 = time.time()
    alias_to_hgnc, _, _ = build_hgnc_maps()
    process_geo_bulk_rnaseq(alias_to_hgnc)
    print(f"[Baselines-GEO] Completed in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
