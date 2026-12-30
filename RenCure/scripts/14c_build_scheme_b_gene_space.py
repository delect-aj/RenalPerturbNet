#!/usr/bin/env python3
"""Build Refined Scheme B Disease-Core Compact Gene Space (~2,500-2,800 genes)
and KPMP ∪ Wilson (+ HUO) Pure Healthy Human Kidney Pretraining Atlas.

Fixes 1, 2, 3:
  - Fix 1: Compact ~2,500-2,800 disease-core vocabulary: 978 LM + 4-disease Top-300 consensus DEGs
           + 100% renal_modules.yaml + 5 KPMP cell-type disease signatures + Susztak/renal anchors.
  - Fix 2: Case-insensitive UPPER(symbol) -> Canonical HGNC canonicalization everywhere.
  - Fix 3: Decouples Stage B1 predictable space (KPMP ∪ Wilson) from TempO-Seq WT measurability
           so sc-only disease genes (~41 genes) are predicted via Stage B1 causal difference!
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import anndata as ad
import numpy as np
import openpyxl
import pandas as pd
import yaml

ROOT = Path("/public/home/dongb/RenalPerturbNet")
STORE = Path("/public/home/dongb/agent/renalkb/store/annotations/raw")
SC_DIR = STORE / "sc_human"
OUT_LINCS = ROOT / "data/processed/lincs_clean"
OUT_HEALTHY = ROOT / "data/processed/healthy_kidney_scheme_b"
OUT_HEALTHY.mkdir(parents=True, exist_ok=True)
SIG_JSON = ROOT / "results/drug_repurposing/cache/disease_signatures.json"

COMP_NAMES = ["sc_PT", "sc_POD", "sc_FIB", "sc_EC", "sc_MC", "sc_TAL", "sc_DCT", "sc_CD", "sc_IMM"]
COMP_TO_ID = {c: i for i, c in enumerate(COMP_NAMES)}

CLASSIC_ANCHORS = [
    "NPHS1", "NPHS2", "PODXL", "WT1", "SYNPO", "KIRREL1", "CD2AP", "ACTN4", "INF2", "TRPC6",
    "COL4A3", "COL4A4", "COL4A5", "LAMB2", "PLA2R1", "THSD7A", "PTPRO", "MAFB", "TCF21",
    "COL1A1", "COL1A2", "COL3A1", "FN1", "POSTN", "LUM", "DCN", "BGN", "TIMP1", "MMP2", "MMP7",
    "TGFB1", "TGFBR1", "SMAD3", "CCN2", "SERPINE1", "PDGFRB", "ACTA2", "VIM", "FAP",
    "PPARGC1A", "PPARA", "PPARG", "CPT1A", "ACOX1", "HADHB", "SLC5A2", "SLC22A6", "SLC22A8",
    "SLC34A1", "SLC12A1", "SLC12A3", "AQP1", "AQP2", "CUBN", "LRP2", "UMOD", "EGF", "KL",
    "HAVCR1", "LCN2", "SPP1", "VCAM1", "SOX9", "PROM1", "HNF4A", "HNF1B", "PAX8",
    "NR3C2", "HSD11B2", "ACE", "ACE2", "AGTR1", "AGTR2", "REN",
    "ISG15", "MX1", "IFIT1", "IFIT3", "IFI6", "IFI27", "IFI44", "IFI44L", "OAS1", "STAT1",
    "IRF7", "CXCL9", "CXCL10", "C1QA", "C1QB", "C1QC", "C3", "CFB", "CFH", "CD46", "CCL2",
    "TNF", "IL1B", "IL6", "NFKB1", "RELA", "CD68", "CD163", "CSF1R", "TYROBP", "FCER1G",
]


def build_hgnc_maps() -> Tuple[Dict[str, str], Dict[str, str]]:
    raw = json.loads((ROOT / "data/raw/annotations/hgnc_complete_set.json").read_text())
    docs = raw["response"]["docs"] if "response" in raw else raw
    sym_map: Dict[str, str] = {}
    ensg_map: Dict[str, str] = {}
    for d in docs:
        if d.get("status") != "Approved":
            continue
        sym = str(d.get("symbol", "")).strip()
        if not sym:
            continue
        sym_map[sym.upper()] = sym
        ensg = str(d.get("ensembl_gene_id") or "").strip().split(".")[0]
        if ensg:
            ensg_map[ensg] = sym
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
    return sym_map, ensg_map


def canon(g: str, sym_map: Dict[str, str], ensg_map: Dict[str, str]) -> str:
    s = str(g).strip()
    if not s:
        return ""
    if s.startswith("ENSG"):
        return ensg_map.get(s.split(".")[0], s)
    return sym_map.get(s.upper(), s)


def map_compartment(ct: str) -> Optional[str]:
    s = str(ct).lower()
    if any(k in s for k in ["podocyte", "pod"]):
        return "sc_POD"
    if any(k in s for k in ["mesangial", "mc", "vsmc", "pericyte"]):
        return "sc_MC"
    if any(k in s for k in ["fibroblast", "myofib", "stroma", "interstitial", "fib"]):
        return "sc_FIB"
    if any(k in s for k in ["endothelial", "endo", "genc", "ec-", "pec", "avr", "dvr"]):
        return "sc_EC"
    if any(k in s for k in ["proximal", "pt-", "pt_", "apt", "pt "]) or s in ("pt", "pct", "pst"):
        return "sc_PT"
    if any(k in s for k in ["thick ascending", "tal", "loop of henle", "loh", "dtl", "atl"]):
        return "sc_TAL"
    if any(k in s for k in ["distal convoluted", "dct", "connecting", "cnt"]):
        return "sc_DCT"
    if any(k in s for k in ["collecting", "principal", "intercalated", "cd-", "pc", "ic-a", "ic-b", "ica", "icb"]):
        return "sc_CD"
    if any(k in s for k in ["macrophage", "monocyte", "t cell", "b cell", "nk", "dendritic", "mast", "plasma", "leukocyte", "immune", "lymph", "neutrophil", "myeloid"]):
        return "sc_IMM"
    return None


def extract_healthy_metacells(sym_map: Dict[str, str], ensg_map: Dict[str, str]):
    specs = [
        ("KPMP", SC_DIR / "kpmp_4cd166f1.h5ad", 0),
        ("Wilson", SC_DIR / "wilson_dkd_473d2e1c.h5ad", 1),
        ("HUO", SC_DIR / "human_ureteral_obstruction_0fe5eee4.h5ad", 2),
    ]
    atlas_records = []
    for name, path, proc_id in specs:
        t1 = time.time()
        print(f"[{name}] Reading {path.name}...", flush=True)
        a = ad.read_h5ad(path)
        obs = a.obs.copy()
        X_raw = a.raw.X if a.raw is not None else a.X
        var_df = a.raw.var if a.raw is not None else a.var
        raw_syms = var_df["feature_name"].astype(str).tolist() if "feature_name" in var_df.columns else var_df.index.astype(str).tolist()
        canon_syms = [canon(s, sym_map, ensg_map) for s in raw_syms]
        seen_g: Dict[str, int] = {}
        keep_cols, keep_names = [], []
        for idx_g, g in enumerate(canon_syms):
            if g and g not in seen_g:
                seen_g[g] = idx_g
                keep_cols.append(idx_g)
                keep_names.append(g)
        keep_cols_arr = np.array(keep_cols, dtype=np.int64)

        dis_col = "disease" if "disease" in obs.columns else None
        is_norm = obs[dis_col].astype(str).str.lower().isin(["normal", "healthy", "control"]).to_numpy() if dis_col else np.ones(len(obs), dtype=bool)
        donor_col = "donor_id" if "donor_id" in obs.columns else "sample_id"
        ct_col = "cell_type" if "cell_type" in obs.columns else obs.columns[0]

        obs_n = obs.iloc[np.where(is_norm)[0]].copy()
        obs_n["_row"] = np.where(is_norm)[0]
        obs_n["_comp"] = [map_compartment(c) for c in obs_n[ct_col]]
        obs_n = obs_n[obs_n["_comp"].notna()].copy()

        mc_mats, mc_donors, mc_comps = [], [], []
        rng = np.random.default_rng(42)
        for (dn, cp), grp in obs_n.groupby([donor_col, "_comp"], observed=True):
            ridx = grp["_row"].to_numpy(dtype=np.int64)
            if len(ridx) < 30:
                continue
            rng.shuffle(ridx)
            n_mc = max(1, int(round(len(ridx) / 200.0)))
            for chunk in np.array_split(ridx, n_mc):
                if len(chunk) < 25:
                    continue
                s_vec = np.asarray(X_raw[chunk][:, keep_cols_arr].sum(axis=0)).ravel().astype(np.float64)
                tot = s_vec.sum()
                if tot < 1e4:
                    continue
                mc_mats.append(np.log2(s_vec * (1e6 / tot) + 1.0).astype(np.float32))
                mc_donors.append(f"{name}_{dn}")
                mc_comps.append(COMP_TO_ID[cp])

        M = np.vstack(mc_mats)
        print(f"  [{name}] Healthy MetaCells={M.shape}, donors={len(set(mc_donors))} ({time.time()-t1:.1f}s)", flush=True)
        atlas_records.append({
            "name": name, "proc_id": proc_id, "genes": keep_names, "mat": M,
            "donors": mc_donors, "comps": mc_comps,
        })
    return atlas_records


def extract_susztak_genes(sym_map: Dict[str, str], ensg_map: Dict[str, str]) -> List[str]:
    sus_dir = STORE / "susztak"
    counts: Counter = Counter()
    for fname, sheets in [
        ("41588_2021_909_MOESM4_ESM.xlsx", ["Table S5", "Table S18", "Table S19", "Table S20", "Table S22", "Table S25"]),
        ("41591_2025_3872_MOESM3_ESM.xlsx", ["Table S16", "Table S17", "Table S18", "Table S22", "Table S23", "Table S26", "Table S28"]),
    ]:
        wb = openpyxl.load_workbook(sus_dir / fname, read_only=True, data_only=True)
        for sh in sheets:
            if sh not in wb.sheetnames:
                continue
            rows = list(wb[sh].iter_rows(max_row=600, values_only=True))
            if not rows:
                continue
            sym_cols, ensg_cols = [], []
            for r in rows[:5]:
                for j, v in enumerate(r):
                    if v is None:
                        continue
                    vl = str(v).strip().lower()
                    if any(k in vl for k in ["gene_name", "gene name", "symbol", "egene", "hgnc", "gene"]) and "id" not in vl and "ensembl" not in vl:
                        sym_cols.append(j)
                    if "ensembl" in vl or "ensg" in vl or vl == "gene_id":
                        ensg_cols.append(j)
            seen = set()
            for r in rows[1:]:
                for j in sym_cols:
                    if j < len(r) and r[j] is not None and str(r[j]).strip().upper() in sym_map:
                        seen.add(sym_map[str(r[j]).strip().upper()])
                for j in ensg_cols:
                    if j < len(r) and r[j] is not None and str(r[j]).strip().split(".")[0] in ensg_map:
                        seen.add(ensg_map[str(r[j]).strip().split(".")[0]])
            for g in seen:
                counts[g] += 1
        wb.close()
    return [g for g, _ in counts.most_common()]


def main() -> None:
    t0 = time.time()
    print("=== RenCure Scheme B Refined: Disease-Core Compact Gene Space (~2,500-2,800) ===", flush=True)
    sym_map, ensg_map = build_hgnc_maps()

    v1_gs = pd.read_parquet(OUT_LINCS / "core_gene_space.parquet")
    lm_df = v1_gs[v1_gs["is_l1000_landmark"]].sort_values("gene_index") if "gene_index" in v1_gs.columns else v1_gs.iloc[:978]
    lm_genes = lm_df["gene_symbol"].astype(str).tolist()
    assert len(lm_genes) == 978
    lm_canon_set = {canon(g, sym_map, ensg_map) for g in lm_genes} | set(lm_genes)

    atlas_recs = extract_healthy_metacells(sym_map, ensg_map)
    # Fix 3: Predictable space = KPMP ∪ Wilson ∪ HUO (decoupled from TempO-Seq WT!)
    sc_union = set(atlas_recs[0]["genes"]) | set(atlas_recs[1]["genes"]) | set(atlas_recs[2]["genes"])
    eligible = sc_union - lm_canon_set
    print(f"[Eligible SC Non-LM Universe] (KPMP ∪ Wilson ∪ HUO) \\ LM = {len(eligible)} genes", flush=True)

    selected: List[Tuple[str, str]] = []
    sel_set: Set[str] = set()

    def add_genes(cands: List[str], tag: str, cap: Optional[int] = None) -> int:
        added = 0
        for g_raw in cands:
            g = canon(g_raw, sym_map, ensg_map)
            if not g or g in lm_canon_set or g in sel_set or g not in eligible:
                continue
            selected.append((g, tag))
            sel_set.add(g)
            added += 1
            if cap is not None and added >= cap:
                break
        print(f"  + [{tag:26s}] added {added:4d} (total non-LM = {len(selected)})", flush=True)
        return added

    # 1. renal_modules.yaml (100% mandatory!)
    rm = yaml.safe_load(Path("/public/home/dongb/agent/renalkb/config/renal_modules.yaml").read_text())
    rm_genes = sorted({g for mod in rm["modules"].values() for g in (mod["genes"] if isinstance(mod, dict) and "genes" in mod else mod)})
    add_genes(rm_genes, "renal_modules_core")

    # 2. Four-disease consensus Top-300 DEGs union (up_150 + down_150 across DKD, CKD_Fibrosis, LN, FSGS)
    sigs = json.loads(SIG_JSON.read_text())
    dis_genes: List[str] = []
    for dname in ["DKD", "CKD_Fibrosis", "LN", "FSGS"]:
        sd = sigs["diseases"][dname]
        glist = list(sd["up_150"]) + list(sd["down_150"])
        dis_genes.extend(glist)
        # Audit coverage right away
        cov = sum(1 for x in glist if canon(x, sym_map, ensg_map) in (sc_union | lm_canon_set))
        miss = [x for x in glist if canon(x, sym_map, ensg_map) not in (sc_union | lm_canon_set)]
        print(f"  [Audit {dname:12s}] Top-300 in (SC ∪ LM): {cov}/300 ({100*cov/300:.2f}%), miss={miss}", flush=True)
    add_genes(dis_genes, "disease_4d_top300")

    # 3. 5 KPMP cell-type disease signatures (up_100 + down_100 -> ~600 unique non-LM)
    kpmp_ranked: Dict[str, float] = {}
    for ct_name, sd in sigs["kpmp_celltypes"].items():
        tmap = sd.get("t_stat_map", {})
        for g_raw in list(sd["up_150"]) + list(sd["down_150"]):
            gc = canon(g_raw, sym_map, ensg_map)
            sc_val = abs(float(tmap.get(g_raw, 1.0)))
            kpmp_ranked[gc] = max(kpmp_ranked.get(gc, 0.0), sc_val)
    kpmp_ordered = [g for g, _ in sorted(kpmp_ranked.items(), key=lambda x: -x[1])]
    add_genes(kpmp_ordered, "kpmp_5lineage_top150", cap=580)

    # 4. Classic renal anchors + Susztak causal targets (~200 non-LM)
    add_genes(CLASSIC_ANCHORS, "classic_renal_anchors")
    sus_genes = extract_susztak_genes(sym_map, ensg_map)
    add_genes(sus_genes, "susztak_causal", cap=160)

    nonlm_genes = [g for g, _ in selected]
    nonlm_tags = [t for _, t in selected]
    D_nl = len(nonlm_genes)
    print(f"\n[Final Scheme B Refined Space] 978 LM + {D_nl} non-LM = {978 + D_nl} total genes!", flush=True)

    rows_gs = [{"gene_idx": i, "gene_symbol": g, "is_l1000_landmark": True, "source_tag": "l1000_landmark"} for i, g in enumerate(lm_genes)]
    rows_gs += [{"gene_idx": 978 + i, "gene_symbol": g, "is_l1000_landmark": False, "source_tag": t} for i, (g, t) in enumerate(zip(nonlm_genes, nonlm_tags))]
    pd.DataFrame(rows_gs).to_parquet(OUT_LINCS / "core_gene_space_scheme_b.parquet", index=False)

    # Align Healthy MetaCells onto (978 LM, D_nl non-LM) with per-atlas observation mask Y_obs_mask
    X_lm_list, Y_nl_list, Y_obs_list = [], [], []
    all_donors, all_comps, all_procs = [], [], []
    lm_canon = [canon(g, sym_map, ensg_map) for g in lm_genes]

    for rec in atlas_recs:
        g2c = {g: i for i, g in enumerate(rec["genes"])}
        M = rec["mat"]
        n_s = len(M)
        xl = np.zeros((n_s, 978), dtype=np.float32)
        for j, g in enumerate(lm_canon):
            if g in g2c:
                xl[:, j] = M[:, g2c[g]]
        yn = np.zeros((n_s, D_nl), dtype=np.float32)
        ym = np.zeros((n_s, D_nl), dtype=np.float32)
        for j, g in enumerate(nonlm_genes):
            if g in g2c:
                yn[:, j] = M[:, g2c[g]]
                ym[:, j] = 1.0
        X_lm_list.append(xl); Y_nl_list.append(yn); Y_obs_list.append(ym)
        all_donors.extend(rec["donors"])
        all_comps.extend(rec["comps"])
        all_procs.extend([rec["proc_id"]] * n_s)

    X_lm = np.vstack(X_lm_list)
    Y_nl = np.vstack(Y_nl_list)
    Y_obs = np.vstack(Y_obs_list)
    donors_arr = np.array(all_donors, dtype=object)
    comps_arr = np.array(all_comps, dtype=np.int64)
    procs_arr = np.array(all_procs, dtype=np.int64)
    lm_in_sc = (X_lm.sum(axis=0) > 0).astype(bool)

    uniq_d = sorted(set(all_donors))
    rng = np.random.default_rng(42)
    perm_d = rng.permutation(uniq_d)
    va_set, te_set = set(perm_d[:6]), set(perm_d[6:12])
    splits = np.array(["val" if d in va_set else ("test" if d in te_set else "train") for d in all_donors])
    dcnt = Counter(all_donors)
    dweights = np.array([1.0 / np.sqrt(dcnt[d]) for d in all_donors], dtype=np.float32)

    tr_m = (splits == "train")
    snr_mask = np.zeros((len(COMP_NAMES), D_nl), dtype=np.float32)
    for c in range(len(COMP_NAMES)):
        idx = np.where(tr_m & (comps_arr == c))[0]
        if len(idx) < 5:
            continue
        obs_c = Y_obs[idx] > 0.5
        yc = Y_nl[idx]
        n_obs = obs_c.sum(axis=0)
        nz_rate = ((yc > 0.05) & obs_c).sum(axis=0) / np.maximum(n_obs, 1)
        std_c = np.array([yc[obs_c[:, j], j].std() if n_obs[j] >= 4 else 0.0 for j in range(D_nl)])
        snr_mask[c] = ((n_obs >= 4) & (nz_rate > 0.20) & (std_c > 0.15)).astype(np.float32)

    print(f"[Healthy Atlas] N={len(X_lm)} MetaCells, {len(uniq_d)} donors | LM={int(lm_in_sc.sum())}/978 | mean Y_obs={Y_obs.mean():.4f}", flush=True)
    np.savez_compressed(
        OUT_HEALTHY / "healthy_kidney_pretrain_scheme_b.npz",
        X_lm=X_lm, Y_nonlm=Y_nl, Y_obs_mask=Y_obs,
        lm_genes=np.array(lm_genes), nonlm_genes=np.array(nonlm_genes),
        lm_in_sc=lm_in_sc, donor_id=donors_arr,
        compartment_id=comps_arr, procurement_id=procs_arr,
        split=splits, snr_mask=snr_mask, donor_sample_weight=dweights,
        compartments=np.array(COMP_NAMES), procurements=np.array(["KPMP_living", "Wilson_living", "HUO_living"]),
    )
    print(f"Done in {time.time()-t0:.1f}s -> saved healthy_kidney_pretrain_scheme_b.npz", flush=True)


if __name__ == "__main__":
    main()
