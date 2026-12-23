#!/usr/bin/env python3
"""Download-consumer & cleaner for real human kidney perturbation datasets:
  - S-RHER312 (EUT128): RPTEC/TERT1 EPA Reference Chemicals Dose-Response (TempO-Seq WT v2.1)
  - S-RHER313 (EUT117): RPTEC/TERT1 Classic Nephrotoxicants/Tool Drugs (TempO-Seq WT v2.0)
  - GSE215254: Human RPTEC/TERT1 3D Kidney Tubuloids vs 2D Monolayer (DESeq2 RNA-seq)

Produces:
  /home/dongbiao/RenalPerturbNet/data/processed/human_kidney_perturb/
    rptec_obs.parquet, rptec_X0_978.npy, rptec_dX_978.npy, rptec_X0_1134.npy, rptec_dX_1134.npy,
    measured_mask_978.npy, measured_mask_1134.npy, cleaning_audit.json,
    gse215254_obs.parquet (plus matrices if usable)
  /home/dongbiao/RenalPerturbNet/RenCure/cache/rptec_mol_features.npz
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
RAW_DIR = Path("/home/dongbiao/RenalPerturbNet/data/raw/human_kidney_perturb")
OUT_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/human_kidney_perturb")
PROC_GTEX_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/gse92743_gtex_paired")
LINCS_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/lincs_clean")
UPSTREAM_CACHE = Path("/home/dongbiao/RenalPerturbNet/results/benchmark/cache")
RENCURE_CACHE = RENCURE_ROOT / "cache"
sys.path.insert(0, str(RENCURE_ROOT))

from src.data.features import LANDMARK_DIM, compute_rdkit_desc_20, load_core_gene_space

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

# HGNC-verified symbol aliases mapping core_gene_space.parquet -> TempO-Seq ProbeManifest
HGNC_ALIAS_TO_MANIFEST: Dict[str, str] = {
    "ACP3": "ACPP",
    "BLTP2": "KIAA0100",
    "CCNP": "CNTD2",
    "CFAP144": "FAM183A",
    "COXFA4L2": "NDUFA4L2",
    "EEIG1": "FAM102A",
    "ENTREP2": "FAM189A1",
    "EPCIP": "C21orf62",
    "GARRE1": "KIAA0355",
    "GFUS": "TSTA3",
    "IRAG1": "MRVI1",
    "IRX2-DT": "C5orf38",
    "NHERF2": "SLC9A3R2",
    "NOPCHAP1": "C12orf45",
    "ODAD2": "ARMC4",
    "PALS1": "MPP5",
    "PELATON": "SMIM25",
    "PRMT2IP": "C15orf39",
    "SKIC2": "SKIV2L",
    "SKIC8": "WDR61",
    "SLC60A1": "MFSD4A",
    "SLC66A1LP": "SLC66A1L",
    "SLC75A1": "MFSD10",
    "TASL": "CXorf21",
    "ZBTB35": "ZNF131",
}

NAME_OVERRIDES: Dict[str, str] = {
    "CDDOMe": "Bardoxolone methyl",
    "CISPLATIN": "Cisplatin",
    "Cisplatin": "Cisplatin",
    "AMPHOTERICIN B": "Amphotericin B",
    "ARISTOLOCHIC ACID": "Aristolochic acid I",
    "CYCLOSPORIN A": "Cyclosporin A",
    "CYCLOSPORINA": "Cyclosporin A",
    "TACROLIMUS": "Tacrolimus",
    "TUNICAMYCIN": "Tunicamycin",
    "GENTAMICIN": "Gentamicin",
    "GENTAMICIN SULFATE": "Gentamicin",
    "OCHRATOXIN A": "Ochratoxin A",
    "ROTENONE": "Rotenone",
    "OMEPRAZOLE": "Omeprazole",
    "BORDETELLA": "",
    "ACTIVIN A": "",
    "BONE MORPHOGENETIC PROTEIN 4": "",
    "EGF": "",
    "HGF": "",
    "IL-1B": "",
    "IL1B": "",
    "IL-6": "",
    "IL6": "",
    "TGF-B": "",
    "TGFB1": "",
    "TNF-A": "",
    "TNFA": "",
    "IFNG": "",
    "IFN-GAMMA": "",
}


def _col_idx(ref: str) -> int:
    n = 0
    for ch in ref:
        if ch.isalpha():
            n = n * 26 + (ord(ch.upper()) - 64)
        else:
            break
    return n - 1


def read_xlsx_sheet(path: Path, sheet_name: Optional[str] = None, sheet_idx: int = 1) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rmap = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        target = None
        for idx, s in enumerate(wb.findall(".//m:sheet", NS), 1):
            nm = s.attrib.get("name")
            if (sheet_name and nm == sheet_name) or (sheet_name is None and idx == sheet_idx):
                rid = s.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
                t = rmap[rid].lstrip("/")
                target = t if t.startswith("xl/") else "xl/" + t
                break
        if target is None:
            raise ValueError(f"Sheet {sheet_name}/{sheet_idx} not found in {path}")

        ss: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sroot = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sroot.findall(".//m:si", NS):
                ss.append("".join(t.text or "" for t in si.findall(".//m:t", NS)))

        sroot = ET.fromstring(z.read(target))
        rows = []
        for r in sroot.findall(".//m:row", NS):
            d: Dict[int, str] = {}
            for c in r.findall("m:c", NS):
                ci = _col_idx(c.attrib.get("r", "A1"))
                t = c.attrib.get("t")
                if t == "inlineStr":
                    val = "".join(x.text or "" for x in c.findall(".//m:t", NS))
                else:
                    v = c.find("m:v", NS)
                    if v is None or v.text is None:
                        val = ""
                    elif t == "s":
                        val = ss[int(v.text)]
                    else:
                        val = v.text
                d[ci] = val
            rows.append(d)
    if not rows:
        return pd.DataFrame()
    max_c = max((max(r.keys()) + 1 if r else 0) for r in rows)
    mat = [["" for _ in range(max_c)] for _ in range(len(rows))]
    for i, r in enumerate(rows):
        for ci, v in r.items():
            mat[i][ci] = v
    return pd.DataFrame(mat[1:], columns=[str(x).strip() for x in mat[0]])


def load_temposeq_gene_matrix(counts_csv: Path, manifest_xlsx: Path) -> Tuple[List[str], pd.DataFrame]:
    """Load TempO-Seq raw probe counts CSV and sum probes into unique HGNC gene symbols."""
    man = read_xlsx_sheet(manifest_xlsx, sheet_idx=1)
    probe_col = "PROBE_NAME" if "PROBE_NAME" in man.columns else man.columns[2]
    gene_col = "GENE_SYMBOL" if "GENE_SYMBOL" in man.columns else man.columns[1]
    probe_to_gene = dict(zip(man[probe_col].astype(str).str.strip(), man[gene_col].astype(str).str.strip()))

    with open(counts_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        sample_cols = header[1:]
        n_s = len(sample_cols)
        gene_sums: Dict[str, np.ndarray] = {}
        n_probes = 0
        n_mapped = 0
        for row in reader:
            if not row:
                continue
            pname = row[0].strip()
            n_probes += 1
            g = probe_to_gene.get(pname)
            if not g:
                # Fallback: strip trailing _digits
                g = re.sub(r"_\d+$", "", pname)
            if not g:
                continue
            n_mapped += 1
            vals = np.fromiter((float(x) if x else 0.0 for x in row[1 : 1 + n_s]), dtype=np.float32, count=n_s)
            if g in gene_sums:
                gene_sums[g] += vals
            else:
                gene_sums[g] = vals
    print(f"  [{counts_csv.name}] probes={n_probes}, mapped={n_mapped}, unique_genes={len(gene_sums)}, samples={n_s}", flush=True)
    genes = sorted(gene_sums.keys())
    mat = np.vstack([gene_sums[g] for g in genes])  # (G, N)
    df = pd.DataFrame(mat, index=genes, columns=sample_cols)
    return sample_cols, df


def map_log2cpm_to_core(gene_df: pd.DataFrame, lm_genes: List[str], nonlm_genes: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert raw counts (G x N) -> log2(CPM+1) and align onto (978 LM, 1134 non-LM)."""
    raw = gene_df.to_numpy(dtype=np.float64)
    totals = raw.sum(axis=0)  # (N,)
    cpm = raw * (1e6 / np.maximum(totals[None, :], 1.0))
    log2cpm = np.log2(cpm + 1.0).astype(np.float32)
    g2r = {g: i for i, g in enumerate(gene_df.index.astype(str))}

    def extract(targets: List[str]):
        out = np.zeros((len(totals), len(targets)), dtype=np.float32)
        mask = np.zeros(len(targets), dtype=bool)
        for j, tg in enumerate(targets):
            if tg in g2r:
                out[:, j] = log2cpm[g2r[tg]]
                mask[j] = True
            else:
                ali = HGNC_ALIAS_TO_MANIFEST.get(tg)
                if ali and ali in g2r:
                    out[:, j] = log2cpm[g2r[ali]]
                    mask[j] = True
        return out, mask

    X_978, m_978 = extract(lm_genes)
    X_1134, m_1134 = extract(nonlm_genes)
    return X_978, X_1134, m_978, m_1134, totals.astype(np.float64)


def resolve_chemicals_pubchem(names: List[str], cache_path: Path) -> Dict[str, dict]:
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    updated = False
    for raw_nm in sorted(set(names)):
        if raw_nm in cache and cache[raw_nm].get("ok") is not None:
            continue
        q = NAME_OVERRIDES.get(raw_nm.strip(), NAME_OVERRIDES.get(raw_nm.strip().upper(), raw_nm.strip()))
        if not q:
            cache[raw_nm] = {"ok": False, "query": "", "err": "excluded_biologic"}
            updated = True
            continue
        q_enc = urllib.parse.quote(q, safe="")
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q_enc}/property/CanonicalSMILES,IsomericSMILES,InChIKey,Title/JSON"
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                props = json.loads(r.read().decode())["PropertyTable"]["Properties"][0]
            smi = props.get("IsomericSMILES") or props.get("SMILES") or props.get("CanonicalSMILES")
            cache[raw_nm] = {
                "ok": True, "query": q, "smiles": smi,
                "inchikey": props.get("InChIKey"), "title": props.get("Title"), "cid": props.get("CID"),
            }
        except Exception as e:
            cache[raw_nm] = {"ok": False, "query": q, "err": str(e)}
        updated = True
        time.sleep(0.18)
    if updated:
        cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True))
    return cache


def standardize_organic_smiles(smi: str) -> Tuple[Optional[str], Optional[str], Optional[str], str]:
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return None, None, None, "invalid_smiles"
    lfc = rdMolStandardize.LargestFragmentChooser()
    mol_d = lfc.choose(mol)
    has_c = any(a.GetAtomicNum() == 6 for a in mol_d.GetAtoms())
    if not has_c:
        return None, None, None, "inorganic_no_carbon"
    can_smi = Chem.MolToSmiles(mol_d, isomericSmiles=True, canonical=True)
    ik = Chem.MolToInchiKey(mol_d)
    ik14 = ik.split("-")[0] if ik else ""
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol_d, includeChirality=False)
    except Exception:
        scaf = ""
    return can_smi, ik, ik14, "ok:" + scaf


def mean_pairwise_corr(mat: np.ndarray, mask: np.ndarray) -> float:
    if len(mat) < 2:
        return float("nan")
    x = mat[:, mask].astype(np.float64)
    xc = x - x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(xc, axis=1, keepdims=True)
    valid = (norms[:, 0] > 1e-12)
    if valid.sum() < 2:
        return float("nan")
    xu = xc[valid] / norms[valid]
    cmat = xu @ xu.T
    iu = np.triu_indices(len(xu), k=1)
    return float(np.nanmean(cmat[iu]))


def process_eut128(lm_genes: List[str], nonlm_genes: List[str], pubchem_cache_p: Path, audit: dict):
    print("\n=== Processing S-RHER312 (EUT128) ===", flush=True)
    base = RAW_DIR / "S-RHER312"
    meta = read_xlsx_sheet(base / "EUT128_RH3R-data-template-v0.3.xlsx", sheet_name="Data")
    sample_cols, gdf = load_temposeq_gene_matrix(
        base / "EUT128_RNA-Seq_Counts_per_gene_per_sample_raw.csv",
        base / "EUT128_RNA-Seq_ProbeManifest_homo_sapiens_wt_v2.1.xlsx",
    )
    X978_all, X1134_all, m978, m1134, totals = map_log2cpm_to_core(gdf, lm_genes, nonlm_genes)
    s2i = {s: i for i, s in enumerate(sample_cols)}

    meta["sample"] = meta["sample"].astype(str).str.strip()
    meta = meta[meta["sample"].isin(s2i)].copy().reset_index(drop=True)
    meta["row_idx"] = [s2i[s] for s in meta["sample"]]
    meta["total_counts"] = totals[meta["row_idx"].to_numpy()]
    meta["item"] = meta["item"].astype(str).str.strip()
    meta["plate"] = meta["experimental_plate"].astype(str).str.strip()
    meta["time_h"] = pd.to_numeric(meta["time_value"], errors="coerce").fillna(24.0)
    meta["dose_uM"] = pd.to_numeric(meta["conc_value"], errors="coerce")
    meta["conc_unit"] = meta["conc_unit"].astype(str).str.strip()

    # Drop NOCELL/MAQC & low-depth
    before = len(meta)
    meta = meta[(meta["item"] != "MAQC") & (~meta["sample"].str.contains("NOCELL")) & (meta["total_counts"] >= 100000)].copy()
    print(f"  EUT128 kept {len(meta)}/{before} cell samples (depth>=100k, excl MAQC/NOCELL)", flush=True)

    # Plate vehicle controls: DMSO for organic compounds, Medium for Cisplatin
    ctrl_dmso = {}
    ctrl_med = {}
    for pl, grp in meta[meta["item"] == "DMSO"].groupby("plate"):
        idx = grp["row_idx"].to_numpy()
        ctrl_dmso[pl] = (X978_all[idx].mean(axis=0), X1134_all[idx].mean(axis=0))
    for pl, grp in meta[meta["item"] == "Medium"].groupby("plate"):
        idx = grp["row_idx"].to_numpy()
        ctrl_med[pl] = (X978_all[idx].mean(axis=0), X1134_all[idx].mean(axis=0))

    treated = meta[~meta["item"].isin(["DMSO", "Medium"])].copy()
    # Keep µM/uM entries
    treated = treated[treated["conc_unit"].isin(["µM", "uM", "um"]) & treated["dose_uM"].notna() & (treated["dose_uM"] > 0)].copy()

    chem_names = sorted(treated["item"].unique().tolist())
    pc = resolve_chemicals_pubchem(chem_names, pubchem_cache_p)

    # Build valid chemical map
    chem_map = {}
    excluded = {}
    for nm in chem_names:
        rec = pc.get(nm, {})
        if not rec.get("ok"):
            excluded[nm] = rec.get("err", "lookup_failed")
            continue
        can_smi, ik, ik14, status = standardize_organic_smiles(rec["smiles"])
        if can_smi is None:
            excluded[nm] = status
            continue
        chem_map[nm] = {
            "canonical_smiles": can_smi,
            "inchikey": ik,
            "inchikey_14": ik14,
            "murcko_scaffold": status[3:],
            "title": rec.get("title", nm),
        }
    audit["S-RHER312"] = {
        "raw_samples": before,
        "qc_samples": int(len(meta)),
        "n_dmso_plates": len(ctrl_dmso),
        "n_medium_plates": len(ctrl_med),
        "n_valid_organic_chemicals": len(chem_map),
        "excluded_chemicals": excluded,
    }

    records, rx0_978, rdx_978, rx0_1134, rdx_1134 = [], [], [], [], []
    treated = treated[treated["item"].isin(chem_map)].copy()
    treated["ik14"] = [chem_map[nm]["inchikey_14"] for nm in treated["item"]]
    treated["dose_key"] = treated["dose_uM"].round(6)

    for (ik14, dk, th), grp in treated.groupby(["ik14", "dose_key", "time_h"]):
        nm0 = grp["item"].iloc[0]
        use_med = (nm0 == "Cisplatin")
        cmap = ctrl_med if use_med else ctrl_dmso
        x0s_9, dxs_9, x0s_11, dxs_11 = [], [], [], []
        for _, row in grp.iterrows():
            pl = row["plate"]
            if pl not in cmap:
                continue
            ri = int(row["row_idx"])
            c9, c11 = cmap[pl]
            x0s_9.append(c9)
            dxs_9.append(X978_all[ri] - c9)
            x0s_11.append(c11)
            dxs_11.append(X1134_all[ri] - c11)
        if not dxs_9:
            continue
        x0_9 = np.vstack(x0s_9); dx_9 = np.vstack(dxs_9)
        x0_11 = np.vstack(x0s_11); dx_11 = np.vstack(dxs_11)
        cinfo = chem_map[nm0]
        records.append({
            "study": "S-RHER312",
            "condition_id": f"EUT128_{ik14}_{dk}uM_{int(th)}h",
            "item_name": nm0,
            "inchikey_14": ik14,
            "inchikey": cinfo["inchikey"],
            "canonical_smiles": cinfo["canonical_smiles"],
            "murcko_scaffold": cinfo["murcko_scaffold"],
            "dose_uM": float(dk),
            "time_h": float(th),
            "n_replicates": int(len(dx_9)),
            "qc_replicate_corr_978": mean_pairwise_corr(dx_9, m978),
            "qc_replicate_corr_1134": mean_pairwise_corr(dx_11, m1134),
            "solvent_ctrl": "Medium" if use_med else "DMSO",
        })
        rx0_978.append(x0_9.mean(axis=0))
        rdx_978.append(dx_9.mean(axis=0))
        rx0_1134.append(x0_11.mean(axis=0))
        rdx_1134.append(dx_11.mean(axis=0))

    print(f"  EUT128 produced {len(records)} conditions, {len(chem_map)} valid organic compounds (excluded={len(excluded)})", flush=True)
    return pd.DataFrame(records), np.vstack(rx0_978), np.vstack(rdx_978), np.vstack(rx0_1134), np.vstack(rdx_1134), m978, m1134


def process_eut117(lm_genes: List[str], nonlm_genes: List[str], pubchem_cache_p: Path, audit: dict, epa_to_dtx: Dict[str, str]):
    """Parse S-RHER313 counts CSV (HVK003: RPTEC/TERT1 EPAxxx at 30 uM + Cyclosporin A dose-response)."""
    print("\n=== Processing S-RHER313 (HVK003 CSV, mapped via EUT128 EPA->DTXSID) ===", flush=True)
    base = RAW_DIR / "S-RHER313"
    sample_cols, gdf = load_temposeq_gene_matrix(
        base / "EUT117_RNA-Seq_Counts_per_gene_per_sample_raw.csv",
        base / "EUT117_RNA-Seq_ProbeManifest_homo_sapiens_wt_v2.0.xlsx",
    )
    X978_all, X1134_all, m978, m1134, totals = map_log2cpm_to_core(gdf, lm_genes, nonlm_genes)

    rows = []
    for ri, sname in enumerate(sample_cols):
        sn = sname.replace("_repeat", "")
        parts = sn.split("_")
        if len(parts) < 6 or parts[2] != "RPTECTERT1":
            continue
        item_raw = "_".join(parts[3:-3]).strip()
        dose_tok = parts[-3].strip()
        plate = parts[-1].strip()
        try:
            dose_val = float(dose_tok)
        except ValueError:
            dose_val = np.nan
        # Note: in HVK003, CSA doses encoded as integers (e.g. 1, 5, 10, 25, 50) or 015 for 0.15% DMSO
        rows.append({
            "sample": sname, "row_idx": ri, "total_counts": float(totals[ri]),
            "item_raw": item_raw, "dose_tok": dose_tok, "dose_uM": dose_val,
            "plate": plate, "time_h": 24.0,
        })
    meta = pd.DataFrame(rows)
    before = len(meta)
    meta = meta[meta["total_counts"] >= 100000].copy()
    print(f"  HVK003 kept {len(meta)}/{before} RPTEC cell samples (depth>=100k)", flush=True)

    # Plate-matched DMSO/Medium controls
    ctrl_dmso, ctrl_med = {}, {}
    for pl, grp in meta[meta["item_raw"].str.upper() == "DMSO"].groupby("plate"):
        idx = grp["row_idx"].to_numpy(dtype=int)
        ctrl_dmso[pl] = (X978_all[idx].mean(axis=0), X1134_all[idx].mean(axis=0))
    for pl, grp in meta[meta["item_raw"].str.upper() == "MEDIUM"].groupby("plate"):
        idx = grp["row_idx"].to_numpy(dtype=int)
        ctrl_med[pl] = (X978_all[idx].mean(axis=0), X1134_all[idx].mean(axis=0))
    # Global DMSO fallback if a plate lacks DMSO
    g_dmso_idx = meta[meta["item_raw"].str.upper() == "DMSO"]["row_idx"].to_numpy(dtype=int)
    g_dmso = (X978_all[g_dmso_idx].mean(axis=0), X1134_all[g_dmso_idx].mean(axis=0)) if len(g_dmso_idx) else None

    # Map item_raw -> canonical lookup name (DTXSID via EUT128 or Cyclosporin A)
    def map_item(it: str) -> Optional[str]:
        if it.upper() in ("DMSO", "MEDIUM"):
            return None
        if it in epa_to_dtx:
            return epa_to_dtx[it]
        if it.upper() == "CSA":
            return "Cyclosporin A"
        return None

    meta["mapped_item"] = [map_item(x) for x in meta["item_raw"]]
    treated = meta[meta["mapped_item"].notna() & meta["dose_uM"].notna() & (meta["dose_uM"] > 0)].copy()

    chem_names = sorted(treated["mapped_item"].unique().tolist())
    pc = resolve_chemicals_pubchem(chem_names, pubchem_cache_p)

    chem_map, excluded = {}, {}
    for nm in chem_names:
        rec = pc.get(nm, {})
        if not rec.get("ok"):
            excluded[nm] = rec.get("err", "lookup_failed")
            continue
        can_smi, ik, ik14, status = standardize_organic_smiles(rec["smiles"])
        if can_smi is None:
            excluded[nm] = status
            continue
        chem_map[nm] = {
            "canonical_smiles": can_smi, "inchikey": ik,
            "inchikey_14": ik14, "murcko_scaffold": status[3:],
            "title": rec.get("title", nm),
        }

    # Audit unmapped EPAxxx codes
    unmapped_epa = sorted(set(meta[meta["item_raw"].str.startswith("EPA") & meta["mapped_item"].isna()]["item_raw"]))
    audit["S-RHER313"] = {
        "note": "HVK003 counts CSV contains 300 EPAxxx + CSA; 150 EPAxxx mapped to DTXSID via EUT128 metadata + CSA mapped to Cyclosporin A",
        "raw_samples": before,
        "qc_samples": int(len(meta)),
        "n_dmso_plates": len(ctrl_dmso),
        "n_unmapped_epa_codes": len(unmapped_epa),
        "n_valid_organic_chemicals": len(chem_map),
        "excluded_chemicals": excluded,
        "csa_doses_raw": sorted(treated[treated["item_raw"].str.upper() == "CSA"]["dose_uM"].unique().tolist()),
    }

    treated = treated[treated["mapped_item"].isin(chem_map)].copy()
    treated["ik14"] = [chem_map[nm]["inchikey_14"] for nm in treated["mapped_item"]]
    treated["dose_key"] = treated["dose_uM"].round(6)

    records, rx0_978, rdx_978, rx0_1134, rdx_1134 = [], [], [], [], []
    for (ik14, dk, th), grp in treated.groupby(["ik14", "dose_key", "time_h"]):
        nm0 = grp["mapped_item"].iloc[0]
        x0s_9, dxs_9, x0s_11, dxs_11 = [], [], [], []
        solv_used = "DMSO"
        for _, row in grp.iterrows():
            pl = row["plate"]
            if pl in ctrl_dmso:
                c9, c11 = ctrl_dmso[pl]; solv_used = "DMSO"
            elif g_dmso is not None:
                c9, c11 = g_dmso; solv_used = "DMSO_global_fallback"
            else:
                continue
            ri = int(row["row_idx"])
            x0s_9.append(c9); dxs_9.append(X978_all[ri] - c9)
            x0s_11.append(c11); dxs_11.append(X1134_all[ri] - c11)
        if not dxs_9:
            continue
        x0_9 = np.vstack(x0s_9); dx_9 = np.vstack(dxs_9)
        x0_11 = np.vstack(x0s_11); dx_11 = np.vstack(dxs_11)
        cinfo = chem_map[nm0]
        records.append({
            "study": "S-RHER313",
            "condition_id": f"HVK003_{ik14}_{dk}uM_{int(th)}h",
            "item_name": nm0,
            "inchikey_14": ik14,
            "inchikey": cinfo["inchikey"],
            "canonical_smiles": cinfo["canonical_smiles"],
            "murcko_scaffold": cinfo["murcko_scaffold"],
            "dose_uM": float(dk),
            "time_h": float(th),
            "n_replicates": int(len(dx_9)),
            "qc_replicate_corr_978": mean_pairwise_corr(dx_9, m978),
            "qc_replicate_corr_1134": mean_pairwise_corr(dx_11, m1134),
            "solvent_ctrl": solv_used,
        })
        rx0_978.append(x0_9.mean(axis=0))
        rdx_978.append(dx_9.mean(axis=0))
        rx0_1134.append(x0_11.mean(axis=0))
        rdx_1134.append(dx_11.mean(axis=0))

    print(f"  HVK003 produced {len(records)} conditions, {len(chem_map)} valid organic compounds (CSA doses={audit['S-RHER313']['csa_doses_raw']})", flush=True)
    return pd.DataFrame(records), np.vstack(rx0_978), np.vstack(rdx_978), np.vstack(rx0_1134), np.vstack(rdx_1134), m978, m1134


def build_combined_mol_features(obs_all: pd.DataFrame, extra_obs: Optional[pd.DataFrame] = None) -> None:
    print("\n=== Building rptec_mol_features.npz ===", flush=True)
    dfs = [obs_all[["inchikey_14", "canonical_smiles"]]]
    if extra_obs is not None and len(extra_obs):
        dfs.append(extra_obs[["inchikey_14", "canonical_smiles"]])
    uniq_df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["inchikey_14"]).reset_index(drop=True)
    uniq_smis = sorted(uniq_df["canonical_smiles"].astype(str).unique().tolist())

    # Reuse LINCS Uni-Mol embeddings where available
    u_lincs = np.load(UPSTREAM_CACHE / "unimol_512_by_ik14.npz", allow_pickle=True)
    ik_lincs = u_lincs["inchikey_14"].astype(str).tolist()
    emb_lincs = u_lincs["emb_512"].astype(np.float32)
    lincs_map = {k: emb_lincs[i] for i, k in enumerate(ik_lincs)}

    all_iks = uniq_df["inchikey_14"].astype(str).tolist()
    all_smi_for_ik = uniq_df["canonical_smiles"].astype(str).tolist()
    emb_out = np.zeros((len(all_iks), 512), dtype=np.float32)
    new_pos, new_smis = [], []
    reused = 0
    for i, (ik, smi) in enumerate(zip(all_iks, all_smi_for_ik)):
        if ik in lincs_map:
            emb_out[i] = lincs_map[ik]
            reused += 1
        else:
            new_pos.append(i)
            new_smis.append(smi)

    print(f"  Uni-Mol: reused={reused}, new_to_encode={len(new_smis)}", flush=True)
    if new_smis:
        from unimol_tools import UniMolRepr
        clf = UniMolRepr(data_type="molecule", remove_hs=False)
        res = clf.get_repr(new_smis, return_atomic_reprs=False)
        cls_repr = np.asarray(res["cls_repr"], dtype=np.float32)
        assert cls_repr.shape == (len(new_smis), 512)
        for pos, vec in zip(new_pos, cls_repr):
            emb_out[pos] = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    # ECFP4 (2048)
    ecfp4 = np.zeros((len(uniq_smis), 2048), dtype=np.uint8)
    for i, smi in enumerate(uniq_smis):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            ecfp4[i] = np.frombuffer(bv.ToBitString().encode("ascii"), dtype=np.uint8) - ord("0")

    # RDKit 20d using exact LINCS scaler
    rd_raw = compute_rdkit_desc_20(uniq_smis)
    rd_lincs = np.load(RENCURE_CACHE / "rdkit_desc_cache.npz", allow_pickle=True)
    p_lo = rd_lincs["p_lo"].astype(np.float32)
    p_hi = rd_lincs["p_hi"].astype(np.float32)
    d_mean = rd_lincs["desc_mean"].astype(np.float32)
    d_std = np.maximum(rd_lincs["desc_std"].astype(np.float32), 1e-6)
    rd_clip = np.clip(rd_raw, p_lo, p_hi)
    rd_z = np.clip((rd_clip - d_mean) / d_std, -10.0, 10.0).astype(np.float32)
    rd_z = np.nan_to_num(rd_z, nan=0.0, posinf=10.0, neginf=-10.0)

    assert np.isfinite(emb_out).all() and np.isfinite(rd_z).all()
    out_p = RENCURE_CACHE / "rptec_mol_features.npz"
    np.savez_compressed(
        out_p,
        inchikey_14=np.array(all_iks, dtype=object),
        emb_512=emb_out,
        smiles=np.array(uniq_smis, dtype=object),
        ecfp4=ecfp4,
        rdkit_z=rd_z,
    )
    print(f"  Saved {out_p} (iks={len(all_iks)}, smiles={len(uniq_smis)})", flush=True)


def inspect_gse215254(audit: dict) -> None:
    print("\n=== Inspecting GSE215254 ===", flush=True)
    base = RAW_DIR / "GSE215254"
    xlsx_p = base / "GSE215254_423_DESEQ.xlsx"
    with zipfile.ZipFile(xlsx_p) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        sheets = [s.attrib.get("name") for s in wb.findall(".//m:sheet", NS)]
    print(f"  GSE215254 sheets ({len(sheets)}):", sheets[:20], flush=True)
    audit["GSE215254_sheets"] = sheets


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    core_df = load_core_gene_space()
    lm_genes = core_df.iloc[:LANDMARK_DIM]["gene_symbol"].astype(str).tolist()
    cb = torch.load(RENCURE_ROOT / "outputs/checkpoints/stageB_gse92743_b1b2_seed42.pt", map_location="cpu", weights_only=False)
    tgt_idx = cb["tgt_idx"].astype(int)
    nonlm_genes = core_df.iloc[tgt_idx]["gene_symbol"].astype(str).tolist()

    nk_iks = set(pd.read_parquet(LINCS_DIR / "lincs_nonkidney_obs.parquet")["inchikey_14"].astype(str).unique())
    k_obs = pd.read_parquet(LINCS_DIR / "lincs_kidney_obs.parquet")
    k_iks = set(k_obs[k_obs["cell_id"].astype(str) != "HPTEC"]["inchikey_14"].astype(str).unique())
    all_lincs_iks = nk_iks | k_iks

    pubchem_cache_p = RENCURE_CACHE / "pubchem_resolved_cache.json"
    audit: dict = {}

    df128, x0_9_128, dx_9_128, x0_11_128, dx_11_128, m9_128, m11_128 = process_eut128(lm_genes, nonlm_genes, pubchem_cache_p, audit)
    m128_tmp = read_xlsx_sheet(RAW_DIR / "S-RHER312/EUT128_RH3R-data-template-v0.3.xlsx", sheet_name="Data")
    epa_to_dtx = {str(e).strip(): str(i).strip() for e, i in zip(m128_tmp["experiment"], m128_tmp["item"]) if str(e).strip().startswith("EPA")}
    df117, x0_9_117, dx_9_117, x0_11_117, dx_11_117, m9_117, m11_117 = process_eut117(lm_genes, nonlm_genes, pubchem_cache_p, audit, epa_to_dtx)

    obs = pd.concat([df128, df117], ignore_index=True)
    X0_978 = np.vstack([x0_9_128, x0_9_117]).astype(np.float32)
    dX_978 = np.vstack([dx_9_128, dx_9_117]).astype(np.float32)
    X0_1134 = np.vstack([x0_11_128, x0_11_117]).astype(np.float32)
    dX_1134 = np.vstack([dx_11_128, dx_11_117]).astype(np.float32)

    m978 = (m9_128 & m9_117)
    m1134 = (m11_128 & m11_117)

    obs["pert_norm_978"] = np.linalg.norm(dX_978[:, m978], axis=1).astype(np.float32)
    obs["pert_norm_1134"] = np.linalg.norm(dX_1134[:, m1134], axis=1).astype(np.float32)
    obs["in_lincs_nk_flag"] = obs["inchikey_14"].isin(nk_iks)
    obs["in_lincs_k_flag"] = obs["inchikey_14"].isin(k_iks)
    obs["in_lincs_flag"] = obs["inchikey_14"].isin(all_lincs_iks)

    assert np.isfinite(X0_978).all() and np.isfinite(dX_978).all()
    assert np.isfinite(X0_1134).all() and np.isfinite(dX_1134).all()

    # Check basal X0 correlation vs GTEx v8 Kidney - Cortex
    df_g = np.load(PROC_GTEX_DIR / "gse92743_gtex_aligned.npz")
    kid_mask = df_g["tissues"].astype(str) == "Kidney - Cortex"
    gtex_kid_978 = df_g["Y_gtex_v8_2113"][kid_mask, :LANDMARK_DIM].mean(axis=0)
    r_basal = float(np.corrcoef(X0_978[:, m978].mean(axis=0), gtex_kid_978[m978])[0, 1])

    obs.to_parquet(OUT_DIR / "rptec_obs.parquet", index=False)
    np.save(OUT_DIR / "rptec_X0_978.npy", X0_978)
    np.save(OUT_DIR / "rptec_dX_978.npy", dX_978)
    np.save(OUT_DIR / "rptec_X0_1134.npy", X0_1134)
    np.save(OUT_DIR / "rptec_dX_1134.npy", dX_1134)
    np.save(OUT_DIR / "measured_mask_978.npy", m978)
    np.save(OUT_DIR / "measured_mask_1134.npy", m1134)

    build_combined_mol_features(obs)
    inspect_gse215254(audit)

    audit["combined"] = {
        "n_conditions": int(len(obs)),
        "n_unique_drugs": int(obs["inchikey_14"].nunique()),
        "n_lincs_overlap_drugs": int(obs[obs["in_lincs_flag"]]["inchikey_14"].nunique()),
        "n_novel_drugs": int(obs[~obs["in_lincs_flag"]]["inchikey_14"].nunique()),
        "n_conditions_eut128": int((obs["study"] == "S-RHER312").sum()),
        "n_conditions_eut117": int((obs["study"] == "S-RHER313").sum()),
        "measured_978_eut128": int(m9_128.sum()),
        "measured_978_eut117": int(m9_117.sum()),
        "measured_978_shared": int(m978.sum()),
        "measured_1134_eut128": int(m11_128.sum()),
        "measured_1134_eut117": int(m11_117.sum()),
        "measured_1134_shared": int(m1134.sum()),
        "qc_rep_corr_978_mean": round(float(obs["qc_replicate_corr_978"].dropna().mean()), 4),
        "qc_rep_corr_978_median": round(float(obs["qc_replicate_corr_978"].dropna().median()), 4),
        "qc_rep_corr_1134_mean": round(float(obs["qc_replicate_corr_1134"].dropna().mean()), 4),
        "qc_rep_corr_1134_median": round(float(obs["qc_replicate_corr_1134"].dropna().median()), 4),
        "basal_x0_r_vs_gtex_kidney": round(r_basal, 4),
    }
    (OUT_DIR / "cleaning_audit.json").write_text(json.dumps(audit, indent=2))
    print("\n=== FINAL AUDIT ===")
    print(json.dumps(audit["combined"], indent=2), flush=True)


if __name__ == "__main__":
    main()
