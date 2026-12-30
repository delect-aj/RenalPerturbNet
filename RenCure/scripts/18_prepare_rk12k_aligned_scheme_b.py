#!/usr/bin/env python3
"""RenCure-v3 Step 0: Prepare Strictly Pert_ID-Aligned, Zero-Leakage Multi-Context
Training Caches on the Refined Scheme B Gene Space (978 LM + 1,717 Ext = 2,695 -> 2,689).

Outputs:
  1. /public/home/dongb/RenalPerturbNet/data/processed/renalkb_v3/rk_v3_scheme_b.npz
     - 4 compound-context drug-level perturbation matrices aggregated by inchikey_14 after
       strict pert_id joining of cp_index.parquet and chem/compounds.parquet:
         * pan          (N_pan ~ 9,871,  n_sigs weighted)
         * renal_epi    (N_epi ~ 5,250,  n_renal_sigs weighted)
         * renal_immune (N_imm ~ 496,    n_immune_sigs weighted)
         * renal_endo   (N_end ~ 167,    n_endo_sigs weighted)
     - Target gene vector: 972 measured LM + 1,717 Ext = 2,689 Scheme B genes
       (in_12k_mask: 972/972 LM + 1,378/1,717 Ext = 2,350 supervised by 12k; 339 sc-only).
     - Gene confidence weights g_conf_w (LM=1.0, BING=0.85, nonBING_inf=0.45, no12k=0.0).
     - Molecular features via ik14 (Uni-Mol 512) & lincs_clean canonical_smiles (ECFP4 2048 + RDKit 20).
     - Strict zero-leakage split masks: is_val_drug (531 Stage 1 val_drugs) & is_rptec_test (31).
     - MOA-regex is_cytotoxic flag enabling 1:1 non-cytotoxic replay in Stage 2-v3.
  2. /public/home/dongb/RenalPerturbNet/data/processed/renalkb_v3/genetic_causal_scheme_b.npz
     - 31,082 genetic consensus perturbations (genetic_consensus.npy) aligned onto
       (dx_lm_978, dx_nl_1717, nl_in_12k_mask, sample_weight by pert_type/n_sigs).
  3. /public/home/dongb/RenalPerturbNet/data/processed/kidney_multistate_v3/multistate_kidney_scheme_b.npz
     - Extended Stage B1-v3 single-cell/nuclei pseudobulk atlas combining living healthy donors
       with unsupervised disease-activated states (CKD, DKD, AKI, UUO) from KPMP + Wilson + HUO
       for exact 9-compartment expression dynamics (strictly donor-disjoint train/val/test split,
       ZERO disease or drug classification labels used in training).
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path("/public/home/dongb/RenalPerturbNet")
RK = Path("/public/home/dongb/agent/renalkb/store")
SC_DIR = RK / "annotations/raw/sc_human"
LINCS_DIR = ROOT / "data/processed/lincs_clean"
RPTEC_DIR = ROOT / "data/processed/human_kidney_perturb"
HEALTHY_NPZ = ROOT / "data/processed/healthy_kidney_scheme_b/healthy_kidney_pretrain_scheme_b.npz"
BENCH_CACHE = ROOT / "results/benchmark/cache"
RENCURE_CACHE = ROOT / "RenCure/cache"
SPLITS_DIR = ROOT / "RenCure/splits"

OUT_RK = ROOT / "data/processed/renalkb_v3"
OUT_SC = ROOT / "data/processed/kidney_multistate_v3"
OUT_RK.mkdir(parents=True, exist_ok=True)
OUT_SC.mkdir(parents=True, exist_ok=True)

COMP_NAMES = ["sc_PT", "sc_POD", "sc_FIB", "sc_EC", "sc_MC", "sc_TAL", "sc_DCT", "sc_CD", "sc_IMM"]
COMP_TO_ID = {c: i for i, c in enumerate(COMP_NAMES)}

CYTOTOXIC_RE = re.compile(
    r"tubulin|microtubule|topoisomerase|dna\s*(?:intercal|alkylat|synthesis|polymerase|crosslink|damage)|"
    r"mitotic|aurora|plk|kinesin|cdk|proteasome|hsp90|alkylating|antimetabolite|anthracycline|"
    r"vinca|taxane|platinum|camptothecin|cytotoxic|antineoplastic",
    re.IGNORECASE,
)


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


def prepare_rk_multicontext(sym_map: Dict[str, str], ensg_map: Dict[str, str]) -> Dict[str, object]:
    t0 = time.time()
    print("[1/3] Preparing pert_id-aligned 4-context 12k dataset...", flush=True)

    dh = np.load(HEALTHY_NPZ, allow_pickle=True)
    lm_978 = [canon(g, sym_map, ensg_map) for g in dh["lm_genes"].astype(str)]
    nl_1717 = [canon(g, sym_map, ensg_map) for g in dh["nonlm_genes"].astype(str)]
    m978 = np.load(RPTEC_DIR / "measured_mask_978.npy").astype(bool)
    lm_972 = [g for g, ok in zip(lm_978, m978) if ok]
    genes_2689 = lm_972 + nl_1717
    assert len(lm_972) == 972 and len(nl_1717) == 1717 and len(genes_2689) == 2689

    gu = pd.read_parquet(RK / "genes/gene_universe.parquet")
    gids = np.load(RK / "matrices/gene_ids.npy", allow_pickle=True).astype(str)
    assert np.array_equal(gu["entrez_id"].astype(str).to_numpy(), gids)
    assert np.array_equal(gu["matrix_col_idx"].to_numpy(), np.arange(len(gu)))

    e2s = {str(e): canon(s, sym_map, ensg_map) for e, s in zip(gu["entrez_id"], gu["symbol"])}
    e2lm = {str(e): int(x) for e, x in zip(gu["entrez_id"], gu["is_landmark"])}
    e2bing = {str(e): int(x) for e, x in zip(gu["entrez_id"], gu["is_bing"])}
    sym2col: Dict[str, Tuple[int, int, int]] = {}
    for col_i, gid in enumerate(gids):
        s = e2s.get(gid, "")
        if s and s not in sym2col:
            sym2col[s] = (col_i, e2lm.get(gid, 0), e2bing.get(gid, 0))

    col_2689 = np.full(len(genes_2689), -1, dtype=np.int64)
    in_12k_mask = np.zeros(len(genes_2689), dtype=bool)
    g_conf_w = np.zeros(len(genes_2689), dtype=np.float32)
    for j, g in enumerate(genes_2689):
        if g in sym2col:
            ci, is_l, is_b = sym2col[g]
            col_2689[j] = ci
            in_12k_mask[j] = True
            if j < 972 or is_l == 1:
                g_conf_w[j] = 1.00
            elif is_b == 1:
                g_conf_w[j] = 0.85
            else:
                g_conf_w[j] = 0.45

    col_978 = np.array([sym2col[g][0] if g in sym2col else -1 for g in lm_978], dtype=np.int64)
    assert (col_978 >= 0).all(), "Expected 100% of 978 LM in RK 12k"
    print(f"  Gene map: LM={int(in_12k_mask[:972].sum())}/972 | Ext={int(in_12k_mask[972:].sum())}/1717 | Total 12k={int(in_12k_mask.sum())}/2689", flush=True)

    # CRITICAL FIX: Join cp_index and compounds strictly by pert_id (row orders differ!)
    cp = pd.read_parquet(RK / "cp_index.parquet")
    comp = pd.read_parquet(RK / "chem/compounds.parquet")
    assert np.array_equal(cp["matrix_row_idx"].to_numpy(), np.arange(len(cp)))
    p2ik = comp.set_index("pert_id")["inchikey14"].astype(str).to_dict()
    p2rk_smi = comp.set_index("pert_id")["canonical_smiles"].astype(str).to_dict()
    cp["ik14"] = cp["pert_id"].map(p2ik).astype(str)
    cp["rk_smi"] = cp["pert_id"].map(p2rk_smi).astype(str)

    # Load molecular feature tables
    u_npz = np.load(BENCH_CACHE / "unimol_512_by_ik14.npz", allow_pickle=True)
    u_ik2i = {str(k): i for i, k in enumerate(u_npz["inchikey_14"])}
    u_mat = u_npz["emb_512"].astype(np.float32)

    fp_npz = np.load(BENCH_CACHE / "fingerprints_cache.npz", allow_pickle=True)
    rd_npz = np.load(RENCURE_CACHE / "rdkit_desc_cache.npz", allow_pickle=True)
    fp_smis = fp_npz["smiles"].astype(str).tolist()
    assert fp_smis == rd_npz["smiles"].astype(str).tolist()
    smi2i = {s: i for i, s in enumerate(fp_smis)}
    ecfp_mat = fp_npz["ecfp4"].astype(np.uint8)
    rd_mat = rd_npz["desc_z"].astype(np.float32)

    # Prefer lincs_clean canonical_smiles mapping (covers 9,871 / 9,888!) with RK smiles fallback
    lk = pd.read_parquet(LINCS_DIR / "lincs_kidney_obs.parquet", columns=["inchikey_14", "canonical_smiles"])
    lnk = pd.read_parquet(LINCS_DIR / "lincs_nonkidney_obs.parquet", columns=["inchikey_14", "canonical_smiles"])
    lincs_all = pd.concat([lnk, lk], ignore_index=True).dropna(subset=["inchikey_14", "canonical_smiles"])
    lincs_ik2smi = lincs_all.groupby("inchikey_14")["canonical_smiles"].first().to_dict()

    # Load MOA metadata for is_cytotoxic replay flag
    cyto_iks = set()
    rep_drugs_p = ROOT / "data/raw/annotations/repurposing_drugs.txt"
    rep_samp_p = ROOT / "data/raw/annotations/repurposing_samples.txt"
    if rep_drugs_p.exists() and rep_samp_p.exists():
        rd_df = pd.read_csv(rep_drugs_p, sep="\t", comment="!", low_memory=False)
        rs_df = pd.read_csv(rep_samp_p, sep="\t", comment="!", low_memory=False)
        moa_map = rd_df.set_index("pert_iname")["moa"].astype(str).to_dict()
        ik_col = "InChIKey" if "InChIKey" in rs_df.columns else [c for c in rs_df.columns if "inchi" in c.lower()][0]
        nm_col = "pert_iname" if "pert_iname" in rs_df.columns else [c for c in rs_df.columns if "iname" in c.lower()][0]
        for nm, ik in zip(rs_df[nm_col].astype(str), rs_df[ik_col].astype(str)):
            if len(ik) >= 14 and CYTOTOXIC_RE.search(moa_map.get(nm, "")):
                cyto_iks.add(ik[:14])

    # Load splits to enforce zero leakage
    sp1 = np.load(SPLITS_DIR / "stage1_fulllincs_split.npz", allow_pickle=True)
    val_drugs_set = set(sp1["val_drugs"].astype(str).tolist())
    rp_obs = pd.read_parquet(RPTEC_DIR / "rptec_obs.parquet")
    rp_sp = json.loads((RPTEC_DIR / "rptec_train_val_test_split.json").read_text())
    rp_te_set = set(rp_obs.iloc[rp_sp["test_idx"]]["inchikey_14"].astype(str).tolist())
    rp_va_set = set(rp_obs.iloc[rp_sp["val_idx"]]["inchikey_14"].astype(str).tolist())

    # Map valid ik14 with all 3 molecular descriptors available
    cp_valid = cp[cp["ik14"].str.len() == 14].copy()
    valid_ik_info: Dict[str, Tuple[int, int]] = {}
    for ik in sorted(cp_valid["ik14"].unique()):
        ui = u_ik2i.get(ik, -1)
        smi = str(lincs_ik2smi.get(ik, ""))
        si = smi2i.get(smi, -1)
        if si < 0:
            rks = cp_valid.loc[cp_valid["ik14"] == ik, "rk_smi"].iloc[0]
            si = smi2i.get(str(rks), -1)
        if ui >= 0 and si >= 0:
            valid_ik_info[ik] = (ui, si)

    unique_iks = sorted(valid_ik_info.keys())
    N_u = len(unique_iks)
    ik2u = {ik: i for i, ik in enumerate(unique_iks)}
    unimol_u = np.vstack([u_mat[valid_ik_info[ik][0]] for ik in unique_iks]).astype(np.float32)
    ecfp4_u = np.vstack([ecfp_mat[valid_ik_info[ik][1]] for ik in unique_iks]).astype(np.uint8)
    rdkit_u = np.vstack([rd_mat[valid_ik_info[ik][1]] for ik in unique_iks]).astype(np.float32)
    is_val_u = np.array([ik in val_drugs_set for ik in unique_iks], dtype=bool)
    is_rptec_te_u = np.array([ik in rp_te_set for ik in unique_iks], dtype=bool)
    is_rptec_va_u = np.array([ik in rp_va_set for ik in unique_iks], dtype=bool)
    is_cyto_u = np.array([ik in cyto_iks for ik in unique_iks], dtype=bool)

    print(
        f"  Aligned unique drugs={N_u} | val_drugs={int(is_val_u.sum())} | "
        f"rptec_test={int(is_rptec_te_u.sum())} | cyto={int(is_cyto_u.sum())}",
        flush=True,
    )

    # Aggregate each context matrix by inchikey_14 weighted by context signature count
    cp_filt = cp_valid[cp_valid["ik14"].isin(ik2u)].copy()
    cp_filt["u_idx"] = cp_filt["ik14"].map(ik2u).astype(np.int64)
    k_cols = col_2689[in_12k_mask]
    k_dest = np.where(in_12k_mask)[0]

    ctx_specs = [
        ("pan", "pan_cp_zscore.npy", "n_sigs"),
        ("renal_epi", "renal_epi_cp_zscore.npy", "n_renal_sigs"),
        ("renal_immune", "renal_immune_cp_zscore.npy", "n_immune_sigs"),
        ("renal_endo", "renal_endo_cp_zscore.npy", "n_endo_sigs"),
    ]
    ctx_arrays = {}
    for cname, mfile, wcol in ctx_specs:
        mat_mm = np.load(RK / "matrices" / mfile, mmap_mode="r")
        nz_row = (np.abs(mat_mm[:, :50]).sum(axis=1) > 1e-6)
        sub = cp_filt[nz_row[cp_filt["matrix_row_idx"].to_numpy()]].copy()
        w_raw = np.maximum(sub[wcol].to_numpy(dtype=np.float32), 1.0)
        r_idx = sub["matrix_row_idx"].to_numpy(dtype=np.int64)
        u_ids = sub["u_idx"].to_numpy(dtype=np.int64)

        sum_mat = np.zeros((N_u, len(genes_2689)), dtype=np.float32)
        w_sum = np.zeros(N_u, dtype=np.float32)
        X_slice = np.asarray(mat_mm[r_idx][:, k_cols], dtype=np.float32)
        np.add.at(w_sum, u_ids, w_raw)
        # Scatter-add weighted slices across k_dest (2,350 genes)
        sum_k = np.zeros((N_u, len(k_cols)), dtype=np.float32)
        np.add.at(sum_k, u_ids, X_slice * w_raw[:, None])
        has_ctx = w_sum > 0
        sum_mat[np.ix_(has_ctx, k_dest)] = sum_k[has_ctx] / w_sum[has_ctx, None]
        nz_idx = np.where(has_ctx)[0].astype(np.int64)
        ctx_arrays[f"{cname}_drug_idx"] = nz_idx
        ctx_arrays[f"{cname}_dx2689"] = sum_mat[nz_idx].astype(np.float16)
        ctx_arrays[f"{cname}_weight"] = np.log1p(w_sum[nz_idx]).astype(np.float32)
        print(f"  Context [{cname:12s}]: N_unique={len(nz_idx):4d}, val_overlap={int(is_val_u[nz_idx].sum())}, std_k={float(sum_mat[np.ix_(has_ctx, k_dest)].std()):.4f}", flush=True)

    out_p = OUT_RK / "rk_v3_scheme_b.npz"
    np.savez_compressed(
        out_p,
        inchikey_14=np.array(unique_iks, dtype=object),
        unimol_512=unimol_u,
        ecfp4_2048=ecfp4_u,
        rdkit_20=rdkit_u,
        is_val_drug=is_val_u,
        is_rptec_test=is_rptec_te_u,
        is_rptec_val=is_rptec_va_u,
        is_cytotoxic=is_cyto_u,
        genes_2689=np.array(genes_2689, dtype=object),
        lm_genes_978=np.array(lm_978, dtype=object),
        mask_978=m978,
        in_12k_mask=in_12k_mask,
        g_conf_w=g_conf_w,
        **ctx_arrays,
    )
    print(f"  Saved {out_p} in {time.time() - t0:.1f}s", flush=True)
    return {
        "genes_2689": genes_2689,
        "lm_978": lm_978,
        "m978": m978,
        "nl_1717": nl_1717,
        "col_978": col_978,
        "col_nl": col_2689[972:],
        "in_12k_nl": in_12k_mask[972:],
    }


def prepare_genetic_causal(info: dict) -> None:
    t0 = time.time()
    print("[2/3] Preparing genetic_consensus.npy causal perturbation pairs...", flush=True)
    gi = pd.read_parquet(RK / "genetic_index.parquet")
    gc = np.load(RK / "matrices/genetic_consensus.npy", mmap_mode="r")
    assert np.array_equal(gi["matrix_row_idx"].to_numpy(), np.arange(len(gi)))

    # Keep reliable perturbation types with finite values
    type_w = {"trt_sh.cgs": 1.25, "trt_oe": 1.00, "trt_xpr": 1.25, "trt_lig": 1.00, "trt_sh": 0.70, "trt_sh.css": 0.80}
    w = gi["pert_type"].map(lambda x: type_w.get(str(x), 0.70)).to_numpy(dtype=np.float32) * np.sqrt(np.maximum(gi["n_sigs"].to_numpy(dtype=np.float32), 1.0))

    dx_lm978 = np.asarray(gc[:, info["col_978"]], dtype=np.float32)
    col_nl = info["col_nl"]
    in_12k_nl = info["in_12k_nl"]
    dx_nl = np.zeros((len(gi), len(col_nl)), dtype=np.float32)
    dx_nl[:, in_12k_nl] = np.asarray(gc[:, col_nl[in_12k_nl]], dtype=np.float32)

    valid = (
        np.isfinite(dx_lm978).all(axis=1)
        & np.isfinite(dx_nl).all(axis=1)
        & (dx_lm978.std(axis=1) > 1e-4)
        & (dx_nl[:, in_12k_nl].std(axis=1) > 1e-4)
    )
    dx_lm978 = dx_lm978[valid].astype(np.float16)
    dx_nl = dx_nl[valid].astype(np.float16)
    w = w[valid]
    pt = gi.loc[valid, "pert_type"].astype(str).to_numpy(dtype=object)

    out_p = OUT_RK / "genetic_causal_scheme_b.npz"
    np.savez_compressed(
        out_p,
        dx_lm978=dx_lm978,
        dx_nl1717=dx_nl,
        nl_in_12k_mask=in_12k_nl,
        sample_weight=w,
        pert_type=pt,
        lm_genes_978=np.array(info["lm_978"], dtype=object),
        nonlm_genes_1717=np.array(info["nl_1717"], dtype=object),
    )
    print(f"  Saved {out_p} (N={len(w)}, LM978 -> 1378 Ext) in {time.time() - t0:.1f}s", flush=True)


def prepare_multistate_kidney(sym_map: Dict[str, str], ensg_map: Dict[str, str], info: dict) -> None:
    t0 = time.time()
    print("[3/3] Preparing multistate kidney scRNA-seq atlas (healthy + unsupervised disease states)...", flush=True)
    dh = np.load(HEALTHY_NPZ, allow_pickle=True)
    lm_978 = info["lm_978"]
    nl_1717 = info["nl_1717"]

    specs = [
        ("KPMP", SC_DIR / "kpmp_4cd166f1.h5ad", 0),
        ("Wilson", SC_DIR / "wilson_dkd_473d2e1c.h5ad", 1),
        ("HUO", SC_DIR / "human_ureteral_obstruction_0fe5eee4.h5ad", 2),
    ]
    X_lm_list, Y_nl_list, Y_obs_list = [], [], []
    all_donors, all_comps, all_procs, all_healthy = [], [], [], []
    rng = np.random.default_rng(42)

    for name, path, proc_id in specs:
        t1 = time.time()
        print(f"  Reading {path.name}...", flush=True)
        a = ad.read_h5ad(path)
        obs = a.obs.copy()
        X_raw = a.raw.X if a.raw is not None else a.X
        var_df = a.raw.var if a.raw is not None else a.var
        raw_syms = var_df["feature_name"].astype(str).tolist() if "feature_name" in var_df.columns else var_df.index.astype(str).tolist()
        canon_syms = [canon(s, sym_map, ensg_map) for s in raw_syms]

        g2c: Dict[str, int] = {}
        for idx_g, g in enumerate(canon_syms):
            if g and g not in g2c:
                g2c[g] = idx_g

        lm_src = np.array([g2c.get(g, -1) for g in lm_978], dtype=np.int64)
        nl_src = np.array([g2c.get(g, -1) for g in nl_1717], dtype=np.int64)
        lm_ok = lm_src >= 0
        nl_ok = nl_src >= 0
        needed_cols = sorted(set(lm_src[lm_ok].tolist() + nl_src[nl_ok].tolist()))
        col_remap = {c: i for i, c in enumerate(needed_cols)}
        needed_arr = np.array(needed_cols, dtype=np.int64)
        lm_loc = np.array([col_remap[c] if c >= 0 else -1 for c in lm_src], dtype=np.int64)
        nl_loc = np.array([col_remap[c] if c >= 0 else -1 for c in nl_src], dtype=np.int64)

        dis_col = "disease" if "disease" in obs.columns else None
        donor_col = "donor_id" if "donor_id" in obs.columns else "sample_id"
        ct_col = "cell_type" if "cell_type" in obs.columns else obs.columns[0]

        obs = obs.copy()
        obs["_row"] = np.arange(len(obs), dtype=np.int64)
        obs["_comp"] = [map_compartment(c) for c in obs[ct_col]]
        obs["_dis"] = obs[dis_col].astype(str).str.lower() if dis_col else "normal"
        obs["_is_hl"] = obs["_dis"].isin(["normal", "healthy", "control"]).to_numpy()
        obs_v = obs[obs["_comp"].notna()].copy()

        # Group by (donor_id, disease, compartment) so each pseudobulk reflects an intact state without leakage
        mc_lm, mc_nl, mc_dn, mc_cp, mc_hl = [], [], [], [], []
        for (dn, dis_s, cp_nm), grp in obs_v.groupby([donor_col, "_dis", "_comp"], observed=True):
            ridx = grp["_row"].to_numpy(dtype=np.int64)
            if len(ridx) < 30:
                continue
            rng.shuffle(ridx)
            n_mc = max(1, min(8, int(round(len(ridx) / 200.0))))
            is_h = bool(grp["_is_hl"].iloc[0])
            for chunk in np.array_split(ridx, n_mc):
                if len(chunk) < 25:
                    continue
                Xc = X_raw[chunk]
                tot = float(np.asarray(Xc.sum()).sum())
                if tot < 1e4:
                    continue
                sub_s = np.asarray(Xc[:, needed_arr].sum(axis=0)).ravel().astype(np.float64)
                log_cpm = np.log2(sub_s * (1e6 / tot) + 1.0).astype(np.float32)

                xl = np.zeros(978, dtype=np.float32)
                xl[lm_ok] = log_cpm[lm_loc[lm_ok]]
                yn = np.zeros(len(nl_1717), dtype=np.float32)
                yn[nl_ok] = log_cpm[nl_loc[nl_ok]]
                mc_lm.append(xl)
                mc_nl.append(yn)
                mc_dn.append(f"{name}_{dn}")
                mc_cp.append(COMP_TO_ID[cp_nm])
                mc_hl.append(is_h)

        M_lm = np.vstack(mc_lm)
        M_nl = np.vstack(mc_nl)
        M_obs = np.repeat(nl_ok[None, :].astype(np.float32), len(M_lm), axis=0)
        X_lm_list.append(M_lm)
        Y_nl_list.append(M_nl)
        Y_obs_list.append(M_obs)
        all_donors.extend(mc_dn)
        all_comps.extend(mc_cp)
        all_procs.extend([proc_id] * len(M_lm))
        all_healthy.extend(mc_hl)
        print(f"    [{name}] Multi-state MetaCells={len(M_lm)} (healthy={sum(mc_hl)}, disease={len(mc_hl)-sum(mc_hl)}), donors={len(set(mc_dn))} ({time.time()-t1:.1f}s)", flush=True)
        del a

    X_lm = np.vstack(X_lm_list)
    Y_nl = np.vstack(Y_nl_list)
    Y_obs = np.vstack(Y_obs_list)
    donors_arr = np.array(all_donors, dtype=object)
    comps_arr = np.array(all_comps, dtype=np.int64)
    procs_arr = np.array(all_procs, dtype=np.int64)
    healthy_arr = np.array(all_healthy, dtype=bool)
    lm_in_sc = (X_lm.sum(axis=0) > 0).astype(bool)

    # Preserve exact same healthy val/test donors where present + stratified donor split for remaining donors
    old_va_te = set(dh["donor_id"][dh["split"] != "train"].astype(str).tolist())
    old_va = set(dh["donor_id"][dh["split"] == "val"].astype(str).tolist())
    old_te = set(dh["donor_id"][dh["split"] == "test"].astype(str).tolist())
    uniq_d = sorted(set(all_donors))
    rem_d = [d for d in uniq_d if d not in old_va_te]
    perm_rem = rng.permutation(rem_d)
    n_va_add = max(1, int(round(0.12 * len(rem_d))))
    n_te_add = max(1, int(round(0.12 * len(rem_d))))
    va_set = old_va | set(perm_rem[:n_va_add])
    te_set = old_te | set(perm_rem[n_va_add:n_va_add + n_te_add])
    splits = np.array(["val" if d in va_set else ("test" if d in te_set else "train") for d in all_donors])

    dcnt = Counter(all_donors)
    dweights = np.array([1.0 / np.sqrt(dcnt[d]) for d in all_donors], dtype=np.float32)

    tr_m = splits == "train"
    snr_mask = np.zeros((len(COMP_NAMES), len(nl_1717)), dtype=np.float32)
    for c in range(len(COMP_NAMES)):
        idx = np.where(tr_m & (comps_arr == c))[0]
        if len(idx) < 5:
            continue
        obs_c = Y_obs[idx] > 0.5
        yc = Y_nl[idx]
        n_obs = obs_c.sum(axis=0)
        nz_rate = ((yc > 0.05) & obs_c).sum(axis=0) / np.maximum(n_obs, 1)
        std_c = np.array([yc[obs_c[:, j], j].std() if n_obs[j] >= 4 else 0.0 for j in range(len(nl_1717))])
        snr_mask[c] = ((n_obs >= 4) & (nz_rate > 0.15) & (std_c > 0.15)).astype(np.float32)

    out_p = OUT_SC / "multistate_kidney_scheme_b.npz"
    np.savez_compressed(
        out_p,
        X_lm=X_lm,
        Y_nonlm=Y_nl,
        Y_obs_mask=Y_obs,
        lm_genes=np.array(lm_978),
        nonlm_genes=np.array(nl_1717),
        lm_in_sc=lm_in_sc,
        donor_id=donors_arr,
        compartment_id=comps_arr,
        procurement_id=procs_arr,
        is_healthy=healthy_arr,
        split=splits,
        snr_mask=snr_mask,
        donor_sample_weight=dweights,
        compartments=np.array(COMP_NAMES),
        procurements=np.array(["KPMP_multi", "Wilson_multi", "HUO_multi"]),
    )
    print(f"  Saved {out_p} (N={len(X_lm)}, donors={len(uniq_d)}, train={(splits=='train').sum()}, val={(splits=='val').sum()}, test={(splits=='test').sum()}) in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    t0 = time.time()
    print("=== RenCure-v3 Step 0: Building Aligned Multi-Context, Genetic & Multistate Caches ===", flush=True)
    sym_map, ensg_map = build_hgnc_maps()
    info = prepare_rk_multicontext(sym_map, ensg_map)
    prepare_genetic_causal(info)
    prepare_multistate_kidney(sym_map, ensg_map, info)
    print(f"=== Step 0 COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
