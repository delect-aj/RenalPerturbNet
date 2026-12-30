#!/usr/bin/env python3
"""Scheme B Step 2b: Extract RPTEC/TERT1 TempO-Seq WT X0 & dX matrices on core_gene_space_compact.parquet.
Uses HGNC canonicalization so 100% of compact non-LM genes map cleanly in BOTH EUT128 and EUT117.
"""
from __future__ import annotations

import csv
import json
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path("/public/home/dongb/RenalPerturbNet")
RAW_DIR = ROOT / "data/raw/human_kidney_perturb"
OUT_DIR = ROOT / "data/processed/human_kidney_perturb"
DATA_HEALTHY = ROOT / "data/processed/healthy_kidney_scheme_b/healthy_kidney_pretrain_scheme_b.npz"

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def build_hgnc_sym_map() -> Dict[str, str]:
    raw = json.loads((ROOT / "data/raw/annotations/hgnc_complete_set.json").read_text())
    docs = raw["response"]["docs"] if "response" in raw else raw
    sym_map: Dict[str, str] = {}
    for d in docs:
        if d.get("status") != "Approved":
            continue
        sym = str(d.get("symbol", "")).strip()
        if sym:
            sym_map[sym.upper()] = sym
    for d in docs:
        if d.get("status") != "Approved":
            continue
        sym = str(d.get("symbol", "")).strip()
        for prev in (d.get("prev_symbol") or []):
            u = str(prev).strip().upper()
            if u and u not in sym_map:
                sym_map[u] = sym
    for d in docs:
        if d.get("status") != "Approved":
            continue
        sym = str(d.get("symbol", "")).strip()
        for ali in (d.get("alias_symbol") or []):
            u = str(ali).strip().upper()
            if u and u not in sym_map:
                sym_map[u] = sym
    return sym_map


def _col_idx(ref: str) -> int:
    n = 0
    for ch in ref:
        if ch.isalpha():
            n = n * 26 + (ord(ch.upper()) - 64)
        else:
            break
    return n - 1


def read_xlsx_sheet(path: Path, sheet_name: Optional[str] = None, sheet_idx: int = 1) -> pd.DataFrame:
    with zipfile.ZipFile(path, "r") as z:
        sst: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", NS):
                sst.append("".join(t.text or "" for t in si.findall(".//m:t", NS)))
        target = f"xl/worksheets/sheet{sheet_idx}.xml"
        if sheet_name is not None and "xl/workbook.xml" in z.namelist():
            wb = ET.fromstring(z.read("xl/workbook.xml"))
            rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
            rid_to_target = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
            for sh in wb.findall(".//m:sheet", NS):
                if sh.attrib.get("name") == sheet_name:
                    rid = sh.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
                    t = rid_to_target[rid].lstrip("/")
                    target = t if t.startswith("xl/") else f"xl/{t}"
                    break
        ws = ET.fromstring(z.read(target))
        rows = []
        max_col = 0
        for row in ws.findall(".//m:sheetData/m:row", NS):
            rdict: Dict[int, str] = {}
            for c in row.findall("m:c", NS):
                ci = _col_idx(c.attrib.get("r", "A1"))
                max_col = max(max_col, ci + 1)
                t = c.attrib.get("t", "")
                if t == "inlineStr":
                    val = "".join(x.text or "" for x in c.findall(".//m:t", NS))
                else:
                    v = c.find("m:v", NS)
                    val = "" if (v is None or v.text is None) else (sst[int(v.text)] if t == "s" else v.text)
                rdict[ci] = val
            rows.append(rdict)
    mat = [[r.get(j, "") for j in range(max_col)] for r in rows]
    return pd.DataFrame(mat[1:], columns=mat[0])


def load_temposeq_gene_matrix(counts_csv: Path, manifest_xlsx: Path) -> Tuple[List[str], pd.DataFrame]:
    mf = read_xlsx_sheet(manifest_xlsx, sheet_idx=1)
    pcol = [c for c in mf.columns if "probe" in c.lower() and "name" in c.lower()][0]
    gcol = [c for c in mf.columns if "gene" in c.lower() and "symbol" in c.lower()][0]
    probe_to_gene = {
        str(p).strip(): str(g).strip()
        for p, g in zip(mf[pcol], mf[gcol])
        if str(p).strip() and str(g).strip()
    }
    with open(counts_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        sample_cols = header[1:]
        n_s = len(sample_cols)
        gene_sums: Dict[str, np.ndarray] = {}
        for row in reader:
            if not row:
                continue
            pname = row[0].strip()
            g = probe_to_gene.get(pname) or re.sub(r"_\d+$", "", pname)
            if not g:
                continue
            vals = np.fromiter((float(x) if x else 0.0 for x in row[1 : 1 + n_s]), dtype=np.float32, count=n_s)
            if g in gene_sums:
                gene_sums[g] += vals
            else:
                gene_sums[g] = vals
    genes = sorted(gene_sums.keys())
    mat = np.vstack([gene_sums[g] for g in genes])
    df = pd.DataFrame(mat, index=genes, columns=sample_cols)
    print(f"  [{counts_csv.name}] unique_genes={len(genes)}, samples={n_s}", flush=True)
    return sample_cols, df


def map_log2cpm(gene_df: pd.DataFrame, lm_genes: List[str], nonlm_genes: List[str], sym_map: Dict[str, str]):
    raw = gene_df.to_numpy(dtype=np.float64)
    totals = raw.sum(axis=0)
    cpm = raw * (1e6 / np.maximum(totals[None, :], 1.0))
    log2cpm = np.log2(cpm + 1.0).astype(np.float32)

    g2r_exact = {g: i for i, g in enumerate(gene_df.index.astype(str))}
    g2r_canon: Dict[str, int] = {}
    for i, g in enumerate(gene_df.index.astype(str)):
        c = sym_map.get(g.strip().upper(), g.strip())
        if c not in g2r_canon:
            g2r_canon[c] = i

    def extract(targets: List[str], use_canon: bool = True):
        out = np.zeros((len(totals), len(targets)), dtype=np.float32)
        mask = np.zeros(len(targets), dtype=bool)
        for j, tg in enumerate(targets):
            if tg in g2r_exact:
                out[:, j] = log2cpm[g2r_exact[tg]]
                mask[j] = True
            elif use_canon:
                c = sym_map.get(tg.strip().upper(), tg.strip())
                if c in g2r_canon:
                    out[:, j] = log2cpm[g2r_canon[c]]
                    mask[j] = True
        return out, mask

    X_lm, m_lm = extract(lm_genes, use_canon=False)
    X_nl, m_nl = extract(nonlm_genes, use_canon=True)
    return X_lm, X_nl, m_lm, m_nl, totals


def main() -> None:
    t0 = time.time()
    print("=== RenCure Scheme B Step 2b: RPTEC Multi-Gene TempO-Seq WT Extraction ===", flush=True)
    sym_map = build_hgnc_sym_map()
    d_h = np.load(DATA_HEALTHY, allow_pickle=True)
    lm_genes = d_h["lm_genes"].astype(str).tolist()
    nonlm_genes = d_h["nonlm_genes"].astype(str).tolist()
    D_nl = len(nonlm_genes)
    print(f"Loaded compact gene space: 978 LM + {D_nl} non-LM", flush=True)

    obs = pd.read_parquet(OUT_DIR / "rptec_obs.parquet")
    N = len(obs)
    item_to_ik14 = dict(zip(obs["item_name"].astype(str), obs["inchikey_14"].astype(str)))

    # --- S-RHER312 (EUT128) ---
    base128 = RAW_DIR / "S-RHER312"
    m128_raw = read_xlsx_sheet(base128 / "EUT128_RH3R-data-template-v0.3.xlsx", sheet_name="Data")
    epa_to_dtx = {
        str(e).strip(): str(i).strip()
        for e, i in zip(m128_raw["experiment"], m128_raw["item"])
        if str(e).strip().startswith("EPA")
    }
    sc128, gdf128 = load_temposeq_gene_matrix(
        base128 / "EUT128_RNA-Seq_Counts_per_gene_per_sample_raw.csv",
        base128 / "EUT128_RNA-Seq_ProbeManifest_homo_sapiens_wt_v2.1.xlsx",
    )
    X9_128, Xnl_128, m9_128, mnl_128, tot128 = map_log2cpm(gdf128, lm_genes, nonlm_genes, sym_map)
    s2i128 = {s: i for i, s in enumerate(sc128)}

    m128 = m128_raw.copy()
    m128["sample"] = m128["sample"].astype(str).str.strip()
    m128 = m128[m128["sample"].isin(s2i128)].copy().reset_index(drop=True)
    m128["row_idx"] = [s2i128[s] for s in m128["sample"]]
    m128["total_counts"] = tot128[m128["row_idx"].to_numpy()]
    m128["item"] = m128["item"].astype(str).str.strip()
    m128["plate"] = m128["experimental_plate"].astype(str).str.strip()
    m128["time_h"] = pd.to_numeric(m128["time_value"], errors="coerce").fillna(24.0)
    m128["dose_uM"] = pd.to_numeric(m128["conc_value"], errors="coerce")
    m128["conc_unit"] = m128["conc_unit"].astype(str).str.strip()
    m128 = m128[(m128["item"] != "MAQC") & (~m128["sample"].str.contains("NOCELL")) & (m128["total_counts"] >= 100000)].copy()

    ctrl_dmso_128 = {pl: (X9_128[g["row_idx"].to_numpy()].mean(0), Xnl_128[g["row_idx"].to_numpy()].mean(0))
                     for pl, g in m128[m128["item"] == "DMSO"].groupby("plate")}
    ctrl_med_128 = {pl: (X9_128[g["row_idx"].to_numpy()].mean(0), Xnl_128[g["row_idx"].to_numpy()].mean(0))
                    for pl, g in m128[m128["item"] == "Medium"].groupby("plate")}

    tr128 = m128[~m128["item"].isin(["DMSO", "Medium"]) & m128["conc_unit"].isin(["µM", "uM", "um"]) & m128["dose_uM"].notna() & (m128["dose_uM"] > 0)].copy()
    tr128 = tr128[tr128["item"].isin(item_to_ik14)].copy()
    tr128["ik14"] = [item_to_ik14[nm] for nm in tr128["item"]]
    tr128["dose_key"] = tr128["dose_uM"].round(6)

    cond_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for (ik14, dk, th), grp in tr128.groupby(["ik14", "dose_key", "time_h"]):
        nm0 = grp["item"].iloc[0]
        cmap = ctrl_med_128 if nm0 == "Cisplatin" else ctrl_dmso_128
        x09, dx9, x0n, dxn = [], [], [], []
        for _, row in grp.iterrows():
            pl = row["plate"]
            if pl not in cmap:
                continue
            ri = int(row["row_idx"])
            c9, cn = cmap[pl]
            x09.append(c9); dx9.append(X9_128[ri] - c9)
            x0n.append(cn); dxn.append(Xnl_128[ri] - cn)
        if dx9:
            cid = f"EUT128_{ik14}_{dk}uM_{int(th)}h"
            cond_map[cid] = (np.mean(x09, 0), np.mean(dx9, 0), np.mean(x0n, 0), np.mean(dxn, 0))

    # --- S-RHER313 (EUT117 / HVK003) ---
    base117 = RAW_DIR / "S-RHER313"
    sc117, gdf117 = load_temposeq_gene_matrix(
        base117 / "EUT117_RNA-Seq_Counts_per_gene_per_sample_raw.csv",
        base117 / "EUT117_RNA-Seq_ProbeManifest_homo_sapiens_wt_v2.0.xlsx",
    )
    X9_117, Xnl_117, m9_117, mnl_117, tot117 = map_log2cpm(gdf117, lm_genes, nonlm_genes, sym_map)
    rows117 = []
    for ri, sname in enumerate(sc117):
        sn = sname.replace("_repeat", "")
        parts = sn.split("_")
        if len(parts) < 6 or parts[2] != "RPTECTERT1":
            continue
        item_raw = "_".join(parts[3:-3]).strip()
        try:
            dose_val = float(parts[-3].strip())
        except ValueError:
            dose_val = np.nan
        rows117.append({
            "row_idx": ri, "total_counts": float(tot117[ri]),
            "item_raw": item_raw, "dose_uM": dose_val,
            "plate": parts[-1].strip(), "time_h": 24.0,
        })
    m117 = pd.DataFrame(rows117)
    m117 = m117[m117["total_counts"] >= 100000].copy()
    ctrl_dmso_117 = {pl: (X9_117[g["row_idx"].to_numpy(int)].mean(0), Xnl_117[g["row_idx"].to_numpy(int)].mean(0))
                     for pl, g in m117[m117["item_raw"].str.upper() == "DMSO"].groupby("plate")}
    g_dmso_idx = m117[m117["item_raw"].str.upper() == "DMSO"]["row_idx"].to_numpy(int)
    g_dmso_117 = (X9_117[g_dmso_idx].mean(0), Xnl_117[g_dmso_idx].mean(0))

    def map_it117(it: str) -> Optional[str]:
        if it.upper() in ("DMSO", "MEDIUM"):
            return None
        if it in epa_to_dtx:
            return epa_to_dtx[it]
        if it.upper() == "CSA":
            return "Cyclosporin A"
        return None

    m117["mapped_item"] = [map_it117(x) for x in m117["item_raw"]]
    tr117 = m117[m117["mapped_item"].isin(item_to_ik14) & m117["dose_uM"].notna() & (m117["dose_uM"] > 0)].copy()
    tr117["ik14"] = [item_to_ik14[nm] for nm in tr117["mapped_item"]]
    tr117["dose_key"] = tr117["dose_uM"].round(6)

    for (ik14, dk, th), grp in tr117.groupby(["ik14", "dose_key", "time_h"]):
        x09, dx9, x0n, dxn = [], [], [], []
        for _, row in grp.iterrows():
            pl = row["plate"]
            c9, cn = ctrl_dmso_117.get(pl, g_dmso_117)
            ri = int(row["row_idx"])
            x09.append(c9); dx9.append(X9_117[ri] - c9)
            x0n.append(cn); dxn.append(Xnl_117[ri] - cn)
        if dx9:
            cid = f"HVK003_{ik14}_{dk}uM_{int(th)}h"
            cond_map[cid] = (np.mean(x09, 0), np.mean(dx9, 0), np.mean(x0n, 0), np.mean(dxn, 0))

    # Align 100% row-for-row with rptec_obs.parquet
    X0_9_chk = np.zeros((N, 978), dtype=np.float32)
    dX_9_chk = np.zeros((N, 978), dtype=np.float32)
    X0_nl = np.zeros((N, D_nl), dtype=np.float32)
    dX_nl = np.zeros((N, D_nl), dtype=np.float32)
    missing = []
    by_ik = {}
    for k, v in cond_map.items():
        parts = k.split("_")
        pref, ik, du, th = parts[0], parts[1], float(parts[2][:-2]), parts[3]
        by_ik.setdefault((pref, ik, th), []).append((du, k, v))

    for i, row in obs.iterrows():
        cid = str(row["condition_id"])
        if cid in cond_map:
            X0_9_chk[i], dX_9_chk[i], X0_nl[i], dX_nl[i] = cond_map[cid]
        else:
            parts = cid.split("_")
            pref, ik, du, th = parts[0], parts[1], float(parts[2][:-2]), parts[3]
            cands = by_ik.get((pref, ik, th), [])
            best = min(cands, key=lambda x: abs(x[0] - du)) if cands else None
            if best is not None and abs(best[0] - du) < 1e-3:
                print(f"  [Fuzzy dose match] {cid} -> {best[1]}", flush=True)
                X0_9_chk[i], dX_9_chk[i], X0_nl[i], dX_nl[i] = best[2]
            else:
                missing.append(cid)

    assert len(missing) == 0, f"Missing {len(missing)} condition_ids: {missing[:5]}"

    v1_x0 = np.load(OUT_DIR / "rptec_X0_978.npy")
    v1_dx = np.load(OUT_DIR / "rptec_dX_978.npy")
    m978_both = m9_128 & m9_117
    diff_x0 = float(np.max(np.abs(X0_9_chk[:, m978_both] - v1_x0[:, m978_both])))
    diff_dx = float(np.max(np.abs(dX_9_chk[:, m978_both] - v1_dx[:, m978_both])))
    mask_nl = (mnl_128 & mnl_117).astype(bool)
    print(f"[Parity Check vs v1 978] max|X0_diff|={diff_x0:.2e}, max|dX_diff|={diff_dx:.2e}", flush=True)
    print(f"[Non-LM Measured Mask] EUT128={int(mnl_128.sum())}/{D_nl}, EUT117={int(mnl_117.sum())}/{D_nl}, BOTH={int(mask_nl.sum())}/{D_nl}", flush=True)
    assert diff_x0 < 1e-4 and diff_dx < 1e-4

    np.save(OUT_DIR / "rptec_X0_nonlm_scheme_b.npy", X0_nl)
    np.save(OUT_DIR / "rptec_dX_nonlm_scheme_b.npy", dX_nl)
    np.save(OUT_DIR / "measured_mask_nonlm_scheme_b.npy", mask_nl)
    print(f"Done in {time.time()-t0:.1f}s -> saved rptec_*_nonlm_compact.npy", flush=True)


if __name__ == "__main__":
    main()
