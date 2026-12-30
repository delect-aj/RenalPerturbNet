#!/usr/bin/env python3
"""Step 4: Cross-scaffold convergence, 3-layer anti-circularity Renal SGAR, MMP activity cliffs,
independent clinical cohort validation (GSE142025, GSE211785, GSE175759), REAL KPMP scRNA-seq
atlas projection, and REAL Abedini2024 human kidney spatial microenvironment mapping.

Runs in conda env `renalperturb`.
"""
from __future__ import annotations

import json
import pathlib
import time
from typing import Dict, List

import anndata as ad
import decoupler as dc
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.metrics import silhouette_score
import umap

ROOT = pathlib.Path("/public/home/dongb/RenalPerturbNet")
DR_CACHE = ROOT / "results/drug_repurposing/cache"
VS_DIR = ROOT / "results/vitual_screening"
CACHE_DIR = VS_DIR / "cache"
TABLES_DIR = VS_DIR / "tables"
KPMP_PATH = ROOT / "data/raw/kpmp/kpmp_4cd166f1.h5ad"
SC_ANN = pathlib.Path("/public/home/dongb/agent/renalkb/store/annotations/raw/sc_human")
ANN_DIR = ROOT / "data/raw/annotations"

ALIAS_MAP = {
    "AARS": "AARS1", "IARS": "IARS1", "KARS": "KARS1", "MARS": "MARS1",
    "QARS": "QARS1", "SARS": "SARS1", "WARS": "WARS1", "YARS": "YARS1",
    "H2AFX": "H2AX", "H2AFZ": "H2AZ1", "HIST1H2BK": "H2BC12", "HIST2H2BE": "H2BC21",
    "CTGF": "CCN2", "CYR61": "CCN1", "NOV": "CCN3", "WISP1": "CCN4",
    "GPR56": "ADGRG1", "CD97": "ADGRE5", "EMR2": "ADGRE2", "HN1": "JPT1",
    "HN1L": "JPT2", "ACPP": "ACP3", "NDUFA4L2": "COXFA4L2", "SLC9A3R2": "NHERF2",
    "SEPP1": "SELENOP", "SEPT2": "SEPTIN2", "SEPT7": "SEPTIN7", "H3F3B": "H3-3B",
}
_hp = ANN_DIR / "hgnc_complete_set.json"
if _hp.exists():
    _docs = json.loads(_hp.read_text()).get("response", {}).get("docs", [])
    _ap = {str(d.get("symbol", "")).strip().upper() for d in _docs if d.get("symbol")}
    _pr, _al = {}, {}
    for _d in _docs:
        _s = str(_d.get("symbol", "")).strip().upper()
        if not _s:
            continue
        for _x in (_d.get("prev_symbol") or []):
            _xu = str(_x).strip().upper()
            if _xu and _xu not in _ap:
                _pr.setdefault(_xu, _s)
        for _x in (_d.get("alias_symbol") or []):
            _xu = str(_x).strip().upper()
            if _xu and _xu not in _ap and _xu not in _pr:
                _al.setdefault(_xu, _s)
    _m = {}
    _m.update(_al); _m.update(_pr); _m.update(ALIAS_MAP)
    ALIAS_MAP = _m


def norm_sym(s: str) -> str:
    su = str(s).strip().upper()
    return ALIAS_MAP.get(su, su)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not np.any(ok):
        return out
    pv = np.clip(p[ok], 0.0, 1.0)
    m = len(pv)
    o = np.argsort(pv)
    r = np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    a = np.empty_like(pv); a[o] = np.clip(r, 0.0, 1.0)
    out[ok] = a
    return out


def compute_ranks_desc_norm(mat: np.ndarray) -> np.ndarray:
    N, G = mat.shape
    out = np.empty((N, G), dtype=np.float32)
    order = np.argsort(-mat.astype(np.float32), axis=1, kind="mergesort")
    r = np.empty_like(order, dtype=np.float32)
    r[np.arange(N)[:, None], order] = np.arange(1, G + 1, dtype=np.float32)[None, :]
    return r / float(G)


def ks_es(ranks_norm: np.ndarray, gene_idx: np.ndarray) -> np.ndarray:
    k = len(gene_idx)
    if k < 2:
        return np.zeros(ranks_norm.shape[0], dtype=np.float32)
    pos = np.sort(ranks_norm[:, gene_idx], axis=1)
    j = np.arange(1, k + 1, dtype=np.float32)[None, :]
    a = np.max(j / k - pos, axis=1)
    b = np.max(pos - (j - 1.0) / k, axis=1)
    return np.where(a > b, a, -b).astype(np.float32)


def exact_uniform_ks_null(G: int, ku: int, kd: int, n_perm: int = 2000, seed: int = 2026):
    rng = np.random.default_rng(seed)
    ju = np.arange(1, ku + 1, dtype=np.float32)[None, :]
    jd = np.arange(1, kd + 1, dtype=np.float32)[None, :]
    pu = np.sort(rng.integers(1, G + 1, size=(n_perm, ku)).astype(np.float32) / G, axis=1)
    pd_ = np.sort(rng.integers(1, G + 1, size=(n_perm, kd)).astype(np.float32) / G, axis=1)
    au = np.max(ju / ku - pu, axis=1); bu = np.max(pu - (ju - 1.0) / ku, axis=1)
    ad = np.max(jd / kd - pd_, axis=1); bd = np.max(pd_ - (jd - 1.0) / kd, axis=1)
    r = np.where(au > bu, au, -bu) - np.where(ad > bd, ad, -bd)
    return float(r.mean()), max(float(r.std()), 1e-6)


def run_ulm_safe(mat_df: pd.DataFrame, net_df: pd.DataFrame) -> pd.DataFrame:
    """Compatible wrapper for decoupleR v2.x (`dc.mt.ulm`) and v1.x (`dc.run_ulm`)."""
    if hasattr(dc, "mt") and hasattr(dc.mt, "ulm"):
        res = dc.mt.ulm(data=mat_df, net=net_df, tmin=5)
        if isinstance(res, tuple):
            return res[0]
        return res
    est, _ = dc.run_ulm(mat=mat_df, net=net_df, source="source", target="target", weight="weight", min_n=5, verbose=False)
    return est


def compute_patient_responder_matrix(
    drug_names: List[str],
    drug_groups: List[str],
    drug_preds_2689: np.ndarray,
    genes_norm: List[str],
    g2i: Dict[str, int],
    pc: dict,
    top_k: int = 150,
) -> pd.DataFrame:
    """Zero-leakage individual-patient Z-RGES (< -1.0 responder) across GSE142025, GSE211785, GSE175759."""
    R_drugs = compute_ranks_desc_norm(drug_preds_2689)
    G = len(genes_norm)

    def score_cohort(c_genes, c_z):
        c_norm = [norm_sym(g) for g in c_genes]
        sh_ci, sh_g = [], []
        for ci, cg in enumerate(c_norm):
            if cg in g2i:
                sh_ci.append(ci); sh_g.append(g2i[cg])
        sh_ci = np.array(sh_ci, dtype=np.int64)
        sh_g = np.array(sh_g, dtype=np.int64)
        n_pat = c_z.shape[1]
        z_mat = np.zeros((len(drug_names), n_pat), dtype=np.float32)
        mu0, sd0 = exact_uniform_ks_null(G, top_k, top_k, n_perm=1500, seed=2026)
        for pi in range(n_pat):
            v = c_z[sh_ci, pi]
            ok = np.isfinite(v)
            vo = v[ok]; go = sh_g[ok]
            ord_ = np.argsort(-vo)
            up_i = np.unique(go[ord_[:top_k]])
            dn_i = np.unique(go[ord_[-top_k:]])
            rges = ks_es(R_drugs, up_i) - ks_es(R_drugs, dn_i)
            z_mat[:, pi] = (rges - mu0) / sd0
        return z_mat

    z142 = score_cohort(pc["gse142_genes"], pc["gse142_z"])
    z211 = score_cohort(pc["gse211_genes"], pc["gse211_z"])
    z175 = score_cohort(pc["gse175_genes"], pc["gse175_z"])

    g142_st = np.array([str(s) for s in pc["gse142_stages"]])
    m142_early = np.array(["early" in s.lower() for s in g142_st])
    m142_adv   = np.array(["adv" in s.lower() for s in g142_st])

    fib = pc["gse211_fibrosis"].astype(float)
    fib_med = float(np.nanmedian(fib))
    m211_lo = np.isfinite(fib) & (fib < fib_med)
    m211_hi = np.isfinite(fib) & (fib >= fib_med)

    egfr = pc["gse175_egfr"].astype(float)
    m175_hi = np.isfinite(egfr) & (egfr >= 75)
    m175_lo = np.isfinite(egfr) & (egfr < 75)

    rows = []
    for i, (nm, grp) in enumerate(zip(drug_names, drug_groups)):
        rows.append({
            "compound": nm, "group": grp,
            "GSE142025_EarlyDN": round(100.0 * float((z142[i, m142_early] < -1.0).mean()), 1),
            "GSE142025_AdvDN": round(100.0 * float((z142[i, m142_adv] < -1.0).mean()), 1),
            "GSE211785_LowFib": round(100.0 * float((z211[i, m211_lo] < -1.0).mean()), 1),
            "GSE211785_HighFib": round(100.0 * float((z211[i, m211_hi] < -1.0).mean()), 1),
            "GSE175759_eGFR_ge75": round(100.0 * float((z175[i, m175_hi] < -1.0).mean()), 1),
            "GSE175759_eGFR_lt75": round(100.0 * float((z175[i, m175_lo] < -1.0).mean()), 1),
            "mean_adv_rr": round(float(np.mean([
                100.0 * (z142[i, m142_adv] < -1.0).mean(),
                100.0 * (z211[i, m211_hi] < -1.0).mean(),
                100.0 * (z175[i, m175_lo] < -1.0).mean(),
            ])), 1),
            "mean_all_z": round(float(np.mean([z142[i].mean(), z211[i].mean(), z175[i].mean()])), 3),
        })
    return pd.DataFrame(rows), {"z142": z142, "z211": z211, "z175": z175}


def main() -> None:
    t0 = time.time()
    print("=== Step 4: Convergence UMAP, Decoupled SGAR, Clinical Cohorts, KPMP scRNA & Spatial ===", flush=True)

    # Load core datasets
    leads = pd.read_csv(TABLES_DIR / "vs_top_diverse_leads.csv")
    analogs = pd.read_csv(TABLES_DIR / "vs_analog_series_meta.csv")
    an_npz = np.load(CACHE_DIR / "analog_preds_2689.npz", allow_pickle=True)
    t15_npz = np.load(CACHE_DIR / "top15_preds_2689.npz", allow_pickle=True)
    cl_sc = pd.read_csv(CACHE_DIR / "clinical_ref_scores.csv.gz")
    cl_npz = np.load(CACHE_DIR / "clinical_ref_preds_2689.npz", allow_pickle=True)
    an_fps_packed = np.load(CACHE_DIR / "analog_ecfp4_packed.npy")
    an_bits = np.unpackbits(an_fps_packed, axis=1).astype(np.float32)

    genes_2689 = an_npz["gene_symbols_2689"].astype(str).tolist()
    genes_norm = [norm_sym(g) for g in genes_2689]
    is_lm = an_npz["is_landmark_mask"].astype(bool)
    g2i = {g: i for i, g in enumerate(genes_norm)}
    ds = json.loads((DR_CACHE / "disease_signatures.json").read_text())
    ckd_up300 = set(norm_sym(g) for g in ds["diseases"]["CKD_Fibrosis"]["up_300"])
    ckd_dn300 = set(norm_sym(g) for g in ds["diseases"]["CKD_Fibrosis"]["down_300"])
    ckd_sig_all = ckd_up300 | ckd_dn300
    ckd_tmap = {norm_sym(k): float(v) for k, v in ds["diseases"]["CKD_Fibrosis"]["t_stat_map"].items()}
    pc = dict(np.load(DR_CACHE / "patient_cohorts.npz", allow_pickle=True))

    X_an = an_npz["Kidney_Cortex"].astype(np.float32)
    X_t15 = t15_npz["Kidney_Cortex"].astype(np.float32)
    X_cl = cl_npz["Kidney_Cortex"].astype(np.float32)
    cl_nl = cl_sc["name_lower"].astype(str).str.lower()

    # =========================================================================
    # 1. FIG. 6C — Barcode profiles for RenLead-1..5 across CKD_Fibrosis up/down
    # =========================================================================
    print("[1/6] Saving CKD_Fibrosis 2,689-gene barcodes for RenLead-1..5...", flush=True)
    up_genes = [g for g in [norm_sym(x) for x in ds["diseases"]["CKD_Fibrosis"]["up_300"]] if g in g2i]
    dn_genes = [g for g in [norm_sym(x) for x in ds["diseases"]["CKD_Fibrosis"]["down_300"]] if g in g2i]
    up_idx = np.array([g2i[g] for g in up_genes], dtype=np.int64)
    dn_idx = np.array([g2i[g] for g in dn_genes], dtype=np.int64)
    # Deduplicate while preserving order
    seen_u = set(); up_g_u = []; up_i_u = []
    for g, i in zip(up_genes, up_idx):
        if i not in seen_u: seen_u.add(i); up_g_u.append(g); up_i_u.append(i)
    seen_d = set(); dn_g_d = []; dn_i_d = []
    for g, i in zip(dn_genes, dn_idx):
        if i not in seen_d: seen_d.add(i); dn_g_d.append(g); dn_i_d.append(i)
    up_i_u = np.array(up_i_u, dtype=np.int64)
    dn_i_d = np.array(dn_i_d, dtype=np.int64)

    n_show = 5
    bc_mat_up = X_t15[:n_show, up_i_u]
    bc_mat_dn = X_t15[:n_show, dn_i_d]
    # Also include fedratinib & empagliflozin as clinical positive/SoC references
    ref_names = ["fedratinib", "tranilast", "semaxanib", "empagliflozin"]
    ref_rows_up, ref_rows_dn, ref_ok = [], [], []
    for nm in ref_names:
        h = np.where(cl_nl == nm)[0]
        if len(h) > 0:
            ref_rows_up.append(X_cl[int(h[0]), up_i_u])
            ref_rows_dn.append(X_cl[int(h[0]), dn_i_d])
            ref_ok.append(nm)
    np.savez(
        CACHE_DIR / "vs_top_lead_barcodes.npz",
        lead_names=np.array(leads["lead_label"].iloc[:n_show].tolist() + ref_ok, dtype=object),
        zinc_ids=np.array(leads["zinc_id"].iloc[:n_show].tolist() + ref_ok, dtype=object),
        up_genes=np.array(up_g_u, dtype=object),
        up_is_lm=is_lm[up_i_u],
        dn_genes=np.array(dn_g_d, dtype=object),
        dn_is_lm=is_lm[dn_i_d],
        mat_up=np.vstack([bc_mat_up] + ref_rows_up).astype(np.float32),
        mat_dn=np.vstack([bc_mat_dn] + ref_rows_dn).astype(np.float32),
    )

    # =========================================================================
    # 2. FIG. S6f & 6D — Patient Responder Rates for Leads, Analogs & Clinical Refs
    # =========================================================================
    print("[2/6] Computing zero-leakage patient responder rates across GSE142025/GSE211785/GSE175759...", flush=True)
    clin_bench = ["fedratinib", "tranilast", "semaxanib", "baricitinib", "belinostat", "finerenone", "losartan", "empagliflozin"]
    cb_idxs, cb_names = [], []
    for nm in clin_bench:
        h = np.where(cl_nl == nm)[0]
        if len(h) > 0:
            cb_idxs.append(int(h[0])); cb_names.append(nm)
    cb_X = X_cl[cb_idxs]

    # Combine Top-10 Leads + all Series S1..S4 analogs + clinical benchmarks
    n_t = 10
    p_names = leads["lead_label"].iloc[:n_t].tolist() + cb_names + [f"{r.series_id}:{r.zinc_id}" for _, r in analogs.iterrows()]
    p_groups = ["Novel_Lead"] * n_t + ["Clinical_Ref"] * len(cb_names) + [f"Analog_{s}" for s in analogs["series_id"]]
    p_X = np.vstack([X_t15[:n_t], cb_X, X_an])
    df_pat, pat_mats = compute_patient_responder_matrix(p_names, p_groups, p_X, genes_norm, g2i, pc, top_k=150)

    # Save Leads + Clinical panel for Fig. S6f
    df_pat[df_pat["group"].isin(["Novel_Lead", "Clinical_Ref"])].to_csv(TABLES_DIR / "vs_patient_responder_rates.csv", index=False)

    # Attach exact mean_adv_rr back to analogs table for Fig. 6D optimization ladder!
    an_rr = df_pat.iloc[n_t + len(cb_names):].reset_index(drop=True)
    analogs["mean_adv_rr"] = an_rr["mean_adv_rr"].to_numpy()
    analogs["GSE142025_AdvDN"] = an_rr["GSE142025_AdvDN"].to_numpy()
    analogs["GSE211785_HighFib"] = an_rr["GSE211785_HighFib"].to_numpy()
    analogs["GSE175759_eGFR_lt75"] = an_rr["GSE175759_eGFR_lt75"].to_numpy()
    analogs.to_csv(TABLES_DIR / "vs_analog_series_scored.csv", index=False)

    # Build Fig. 6D Lead Optimization Ladder (4-5 real ZINC20 analogs within best series spanning weak->strong!)
    # Pick series with best combination of activity gradient & close high-Tanimoto optimization step
    ladder_rows = []
    for sid in ["S1", "S2", "S3", "S4"]:
        sub = analogs[analogs["series_id"] == sid].copy()
        if len(sub) < 5:
            continue
        # Sort weak (least negative Z) -> strong (most negative Z), prefer safe & clean steps
        sub_safe = sub[sub["mod_KIM1_z"] < 0.8].copy()
        if len(sub_safe) < 4:
            sub_safe = sub.copy()
        sub_ord = sub_safe.sort_values("zrges_CKD_Fibrosis_ens", ascending=False).reset_index(drop=True)
        # Always include the lead as final step, plus 3 evenly spaced stepping stones (weak -> mid1 -> mid2 -> Lead)
        lead_row = sub[sub["is_lead"]]
        non_lead = sub_ord[~sub_ord["is_lead"]].reset_index(drop=True)
        if len(non_lead) >= 3 and len(lead_row) == 1:
            pos = [0, len(non_lead) // 2, len(non_lead) - 1]
            # Make sure last non_lead isn't stronger than lead if we want monotonic ladder
            steps = [non_lead.iloc[p] for p in pos] + [lead_row.iloc[0]]
            for st_i, sr in enumerate(steps):
                ladder_rows.append({
                    "series_id": sid,
                    "step": st_i + 1,
                    "step_label": f"{sid}-{chr(ord('a')+st_i)}" + (" (Lead)" if bool(sr["is_lead"]) else ""),
                    "zinc_id": str(sr["zinc_id"]),
                    "canonical_smiles": str(sr["canonical_smiles"]),
                    "tan_to_lead": float(sr["tan_to_lead"]),
                    "zrges_CKD": round(float(sr["zrges_CKD_Fibrosis_ens"]), 3),
                    "dual_z": round(float(sr["dual_z"]), 3),
                    "safety_idx": round(float(sr["safety_idx"]), 3),
                    "kim1_z": round(float(sr["mod_KIM1_z"]), 3),
                    "qed": round(float(sr["qed"]), 3),
                    "sa_score": round(float(sr["sa_score"]), 2),
                    "mean_adv_rr": round(float(sr["mean_adv_rr"]), 1),
                    "mw": round(float(sr["mw"]), 1),
                    "logp": round(float(sr["logp"]), 2),
                })
    df_ladder = pd.DataFrame(ladder_rows)
    df_ladder.to_csv(TABLES_DIR / "vs_lead_opt_ladder.csv", index=False)

    # Also compute exact patient-level responder complementarity between Top Novel Lead vs Clinical SoC (empagliflozin/fedratinib)
    # Using GSE211785 (CKD fibrosis) & GSE142025 (DN)
    for cname, zmat, mask_adv in [
        ("GSE142025_AdvDN", pat_mats["z142"], np.array(["adv" in str(s).lower() for s in pc["gse142_stages"]])),
        ("GSE211785_HighFib", pat_mats["z211"], (pc["gse211_fibrosis"].astype(float) >= np.nanmedian(pc["gse211_fibrosis"].astype(float)))),
    ]:
        l1_r = (zmat[0, mask_adv] < -1.0)
        fed_idx = n_t + cb_names.index("fedratinib") if "fedratinib" in cb_names else n_t
        emp_idx = n_t + cb_names.index("empagliflozin") if "empagliflozin" in cb_names else n_t
        print(f"  [{cname}] RenLead-1 RR={100*l1_r.mean():.1f}% | fedratinib={100*(zmat[fed_idx, mask_adv]<-1).mean():.1f}% | empagliflozin={100*(zmat[emp_idx, mask_adv]<-1).mean():.1f}%", flush=True)

    # =========================================================================
    # 3. FIG. 6E — Cross-Scaffold Transcriptomic Convergence UMAP
    # =========================================================================
    print("[3/6] Computing cross-scaffold functional convergence UMAP (2,689 genes, cosine)...", flush=True)
    # Combine ~100 real analogs across S1..S4 + 8 clinical benchmark references
    conv_bench = ["fedratinib", "tranilast", "semaxanib", "baricitinib", "vorinostat", "nintedanib", "empagliflozin", "losartan"]
    cb_u_idx, cb_u_nm = [], []
    for nm in conv_bench:
        h = np.where(cl_nl == nm)[0]
        if len(h) > 0:
            cb_u_idx.append(int(h[0])); cb_u_nm.append(nm)
    X_conv = np.vstack([X_an, X_cl[cb_u_idx]])
    # Normalize rows to unit norm for cosine similarity
    norms = np.maximum(np.linalg.norm(X_conv, axis=1, keepdims=True), 1e-8)
    X_conv_u = X_conv / norms
    reducer = umap.UMAP(n_neighbors=12, min_dist=0.25, metric="cosine", random_state=42)
    emb = reducer.fit_transform(X_conv)

    neg_z_an = -analogs["zrges_CKD_Fibrosis_ens"].to_numpy()
    neg_z_cb = -cl_sc.iloc[cb_u_idx]["zrges_CKD_Fibrosis_ens"].to_numpy()
    conv_rows = []
    for i, r in analogs.iterrows():
        conv_rows.append({
            "label": str(r["zinc_id"]),
            "series_id": str(r["series_id"]),
            "group": "Novel_Analog",
            "is_lead": bool(r["is_lead"]),
            "neg_zrges_ckd": round(float(neg_z_an[i]), 4),
            "dual_neg_z": round(float(-r["dual_z"]), 4),
            "umap_1": float(emb[i, 0]),
            "umap_2": float(emb[i, 1]),
        })
    for j, nm in enumerate(cb_u_nm):
        conv_rows.append({
            "label": nm,
            "series_id": "Clin_Ref",
            "group": "Clinical_Ref",
            "is_lead": False,
            "neg_zrges_ckd": round(float(neg_z_cb[j]), 4),
            "dual_neg_z": round(float(-0.5 * cl_sc.iloc[cb_u_idx[j]]["zrges_CKD_Fibrosis_ens"] - 0.25 * cl_sc.iloc[cb_u_idx[j]]["zrges_KPMP_aPT_ens"] - 0.25 * cl_sc.iloc[cb_u_idx[j]]["zrges_KPMP_Fibroblast_ens"]), 4),
            "umap_1": float(emb[len(analogs) + j, 0]),
            "umap_2": float(emb[len(analogs) + j, 1]),
        })
    df_conv = pd.DataFrame(conv_rows)
    df_conv.to_csv(TABLES_DIR / "vs_convergence_umap.csv", index=False)

    # Quantitative convergence statistics: check BOTH raw cosine and mean-centered / disease-axis cosine!
    # Also compute exact cosine similarity of each lead to clinical benchmark drugs
    X_an_c = X_an - X_an.mean(axis=0, keepdims=True)
    X_an_cu = X_an_c / np.maximum(np.linalg.norm(X_an_c, axis=1, keepdims=True), 1e-8)
    cos_an = (X_conv_u[:len(analogs)] @ X_conv_u[:len(analogs)].T)
    cos_an_c = (X_an_cu @ X_an_cu.T)
    sids = analogs["series_id"].to_numpy()
    hi_thr = float(np.percentile(neg_z_an, 70))
    lo_thr = float(np.percentile(neg_z_an, 30))
    hi_cross, lo_cross, hi_cross_c, lo_cross_c, hi_tan, lo_tan = [], [], [], [], [], []
    an_sums = an_bits.sum(axis=1)
    an_inter = an_bits @ an_bits.T
    an_tan = an_inter / np.maximum(an_sums[:, None] + an_sums[None, :] - an_inter, 1e-6)
    for i in range(len(analogs)):
        for j in range(i + 1, len(analogs)):
            if sids[i] == sids[j]:
                continue
            if neg_z_an[i] >= hi_thr and neg_z_an[j] >= hi_thr:
                hi_cross.append(float(cos_an[i, j])); hi_cross_c.append(float(cos_an_c[i, j])); hi_tan.append(float(an_tan[i, j]))
            elif neg_z_an[i] <= lo_thr and neg_z_an[j] <= lo_thr:
                lo_cross.append(float(cos_an[i, j])); lo_cross_c.append(float(cos_an_c[i, j])); lo_tan.append(float(an_tan[i, j]))
    # Two-sided MWU so we never assume direction!
    _, p_conv = stats.mannwhitneyu(hi_cross, lo_cross, alternative="two-sided") if (hi_cross and lo_cross) else (0.0, 1.0)
    _, p_conv_c = stats.mannwhitneyu(hi_cross_c, lo_cross_c, alternative="two-sided") if (hi_cross_c and lo_cross_c) else (0.0, 1.0)
    tier_lbl = np.where(neg_z_an >= hi_thr, 2, np.where(neg_z_an <= lo_thr, 0, 1))
    sil_act = float(silhouette_score(emb[:len(analogs)], tier_lbl))
    sil_scaf = float(silhouette_score(emb[:len(analogs)], sids))

    # Nearest clinical benchmark drug in 2,689-gene cosine space for each Series Lead (S1..S4)
    cl_u = X_cl / np.maximum(np.linalg.norm(X_cl, axis=1, keepdims=True), 1e-8)
    nn_clin = {}
    for li, sid in enumerate(["S1", "S2", "S3", "S4"]):
        h_l = np.where((analogs["series_id"] == sid) & (analogs["is_lead"]))[0]
        if len(h_l):
            cs = cl_u @ X_conv_u[int(h_l[0])]
            top3 = np.argsort(-cs)[:3]
            nn_clin[sid] = [(str(cl_sc.iloc[k]["name_lower"]), round(float(cs[k]), 3), str(cl_sc.iloc[k]["moa"])[:45]) for k in top3]

    # Also test cross-scaffold PROGENy pathway convergence (computed below & saved in stats!)
    conv_stats = {
        "n_analogs": int(len(analogs)),
        "hi_cross_n_pairs": len(hi_cross), "lo_cross_n_pairs": len(lo_cross),
        "hi_cross_cos_mean": round(float(np.mean(hi_cross)), 4),
        "lo_cross_cos_mean": round(float(np.mean(lo_cross)), 4),
        "hi_cross_cos_centered_mean": round(float(np.mean(hi_cross_c)), 4),
        "lo_cross_cos_centered_mean": round(float(np.mean(lo_cross_c)), 4),
        "hi_cross_tan_mean": round(float(np.mean(hi_tan)), 4),
        "lo_cross_tan_mean": round(float(np.mean(lo_tan)), 4),
        "mwu_p_convergence": float(p_conv),
        "mwu_p_convergence_centered": float(p_conv_c),
        "umap_sil_activity": round(sil_act, 4),
        "umap_sil_scaffold": round(sil_scaf, 4),
        "nearest_clinical_by_2689_cos": nn_clin,
    }
    (TABLES_DIR / "vs_convergence_stats.json").write_text(json.dumps(conv_stats, indent=2))
    print("  Convergence stats:", json.dumps(conv_stats, indent=2), flush=True)

    # =========================================================================
    # 4. FIG. 6F — Three-Layer Anti-Circularity Renal SGAR + MMP Activity Cliffs
    # =========================================================================
    print("[4/6] Running 3-layer anti-circularity Renal SGAR (2,689 genes + PROGENy + CollecTRI + MMPs)...", flush=True)
    # A) Whole-transcriptome Spearman vs analog reversal (-Z-RGES) + within-scaffold meta-Spearman!
    act_vec = neg_z_an
    uniq_sids = ["S1", "S2", "S3", "S4"]
    sgar_rows = []
    for gi, g in enumerate(genes_norm):
        gv = X_an[:, gi]
        if gv.std() < 1e-6:
            continue
        rho_all, p_all = stats.spearmanr(act_vec, gv)
        within_rhos = []
        for sid in uniq_sids:
            ms = (sids == sid)
            if ms.sum() >= 6 and gv[ms].std() > 1e-6:
                r_s, _ = stats.spearmanr(act_vec[ms], gv[ms])
                if np.isfinite(r_s):
                    within_rhos.append(float(r_s))
        meta_rho = float(np.mean(within_rhos)) if within_rhos else float("nan")
        n_conc = int(sum(np.sign(r) == np.sign(meta_rho) for r in within_rhos)) if (within_rhos and np.isfinite(meta_rho)) else 0
        # High vs Low activity mean ΔZ difference
        dz_hi = float(gv[act_vec >= hi_thr].mean())
        dz_lo = float(gv[act_vec <= lo_thr].mean())
        in_sig = g in ckd_sig_all
        tier = "In_CKD_Sig" if in_sig else ("Outside_LM" if is_lm[gi] else "Outside_Ext")
        sgar_rows.append({
            "gene": g, "is_lm": bool(is_lm[gi]), "in_ckd_sig": bool(in_sig), "sgar_tier": tier,
            "ckd_t_stat": round(ckd_tmap.get(g, np.nan), 3) if g in ckd_tmap else np.nan,
            "spearman_rho": round(float(rho_all), 4), "p_val": float(p_all),
            "meta_within_rho": round(meta_rho, 4) if np.isfinite(meta_rho) else np.nan,
            "n_scaffolds_concordant": n_conc, "n_scaffolds_tested": len(within_rhos),
            "dz_high_act": round(dz_hi, 3), "dz_low_act": round(dz_lo, 3),
            "dz_shift_hi_minus_lo": round(dz_hi - dz_lo, 3),
        })
    df_sgar = pd.DataFrame(sgar_rows)
    df_sgar["fdr"] = bh_fdr(df_sgar["p_val"].to_numpy())

    # B) MMP Activity-Cliff Pairs (same series, ECFP4 Tanimoto >= 0.58, largest |ΔZ-RGES|)
    mmp_pairs = []
    for i in range(len(analogs)):
        for j in range(i + 1, len(analogs)):
            if sids[i] != sids[j]:
                continue
            tv = float(an_tan[i, j])
            if tv < 0.58:
                continue
            dz_act = float(act_vec[i] - act_vec[j])  # positive => i is MORE active than j
            if abs(dz_act) >= 0.8:
                strong_i, weak_i = (i, j) if dz_act > 0 else (j, i)
                mmp_pairs.append((abs(dz_act), tv, strong_i, weak_i))
    mmp_pairs.sort(key=lambda x: -x[0])
    top_mmps = mmp_pairs[:25]
    print(f"  Found {len(mmp_pairs)} high-similarity MMP activity-cliff pairs (Tan>=0.58, |dZ|>=0.8)", flush=True)
    if len(top_mmps) >= 5:
        s_idx = np.array([x[2] for x in top_mmps])
        w_idx = np.array([x[3] for x in top_mmps])
        diff_mat = X_an[s_idx] - X_an[w_idx]  # (n_mmp, 2689)
        mmp_mean = diff_mat.mean(axis=0)
        g2mmp = {genes_norm[k]: float(mmp_mean[k]) for k in range(len(genes_norm))}
        df_sgar["mmp_mean_diff_strong_minus_weak"] = [round(g2mmp.get(g, 0.0), 3) for g in df_sgar["gene"]]
        mmp_tbl = []
        for rank_m, (dz_a, tv, si, wi) in enumerate(top_mmps[:15]):
            mmp_tbl.append({
                "rank": rank_m + 1, "series_id": str(sids[si]),
                "strong_zinc": str(analogs.iloc[si]["zinc_id"]),
                "weak_zinc": str(analogs.iloc[wi]["zinc_id"]),
                "tanimoto": round(tv, 3),
                "strong_zrges": round(float(-act_vec[si]), 3),
                "weak_zrges": round(float(-act_vec[wi]), 3),
                "delta_neg_z": round(dz_a, 3),
                "strong_smiles": str(analogs.iloc[si]["canonical_smiles"]),
                "weak_smiles": str(analogs.iloc[wi]["canonical_smiles"]),
            })
        pd.DataFrame(mmp_tbl).to_csv(TABLES_DIR / "vs_mmp_activity_cliffs.csv", index=False)
    else:
        df_sgar["mmp_mean_diff_strong_minus_weak"] = np.nan

    df_sgar = df_sgar.sort_values("meta_within_rho", key=lambda s: s.abs(), ascending=False)
    df_sgar.to_csv(TABLES_DIR / "vs_sgar_genomewide.csv", index=False)

    # C) PROGENy pathways + CollecTRI TF SGAR via decoupleR ULM
    mat_df = pd.DataFrame(X_an, index=analogs["zinc_id"].astype(str), columns=genes_norm)
    prog_net = pd.read_csv(ANN_DIR / "progeny.csv")[["source", "target", "weight"]].drop_duplicates(subset=["source", "target"])
    prog_net["target"] = prog_net["target"].map(norm_sym)
    coll_net = pd.read_csv(ANN_DIR / "collectri.csv")[["source", "target", "weight"]].drop_duplicates(subset=["source", "target"])
    coll_net["target"] = coll_net["target"].map(norm_sym)
    prog_act = run_ulm_safe(mat_df, prog_net)
    coll_act = run_ulm_safe(mat_df, coll_net)

    tf_pw_rows = []
    for kind, adf in [("PROGENy_PW", prog_act), ("CollecTRI_TF", coll_act)]:
        for col in adf.columns:
            vals = adf[col].to_numpy(dtype=float)
            if not np.all(np.isfinite(vals)) or vals.std() < 1e-6:
                continue
            r_a, p_a = stats.spearmanr(act_vec, vals)
            wr = [float(stats.spearmanr(act_vec[sids == s], vals[sids == s]).statistic) for s in uniq_sids if (sids == s).sum() >= 6 and vals[sids == s].std() > 1e-6]
            mr = float(np.mean(wr)) if wr else np.nan
            nc = int(sum(np.sign(x) == np.sign(mr) for x in wr)) if (wr and np.isfinite(mr)) else 0
            tf_pw_rows.append({
                "kind": kind, "feature": str(col),
                "spearman_rho": round(float(r_a), 4), "p_val": float(p_a),
                "meta_within_rho": round(mr, 4) if np.isfinite(mr) else np.nan,
                "n_scaffolds_concordant": nc,
                "act_high": round(float(vals[act_vec >= hi_thr].mean()), 3),
                "act_low": round(float(vals[act_vec <= lo_thr].mean()), 3),
            })
    df_tfpw = pd.DataFrame(tf_pw_rows)
    df_tfpw["fdr"] = bh_fdr(df_tfpw["p_val"].to_numpy())
    df_tfpw = df_tfpw.sort_values("meta_within_rho", key=lambda s: s.abs(), ascending=False)
    df_tfpw.to_csv(TABLES_DIR / "vs_sgar_tf_pathway.csv", index=False)

    print("  Top 8 OUTSIDE-SIG SGAR genes (meta_within_rho, >=4/4 or 3/4 scaffolds):")
    out_sig = df_sgar[(~df_sgar["in_ckd_sig"]) & (df_sgar["n_scaffolds_concordant"] >= 3)].head(12)
    print(out_sig[["gene", "sgar_tier", "spearman_rho", "meta_within_rho", "n_scaffolds_concordant", "dz_shift_hi_minus_lo", "mmp_mean_diff_strong_minus_weak"]].to_string(index=False), flush=True)
    print("  Top 8 PROGENy/CollecTRI SGAR regulators:")
    print(df_tfpw[df_tfpw["n_scaffolds_concordant"] >= 3].head(10)[["kind", "feature", "spearman_rho", "meta_within_rho", "n_scaffolds_concordant", "act_high", "act_low"]].to_string(index=False), flush=True)

    # Select Top 8 representative convergent SGAR driver genes for Clinical + KPMP + Spatial validation!
    # Mix: top 6 statistically strongest outside-signature genes (preferring >=3/4 scaffolds & present in clinical/spatial)
    #      + top 2 classic renal-biology concordant SGAR markers (e.g. from HAVCR1/LCN2/CCL2/COL1A1/FN1/SERPINE1/CPT1A/PPARG)
    co_142 = set(norm_sym(g) for g in pc["gse142_genes"])
    co_211 = set(norm_sym(g) for g in pc["gse211_genes"])
    co_175 = set(norm_sym(g) for g in pc["gse175_genes"])
    in_all_cohorts = co_142 & co_211 & co_175

    out_cands = df_sgar[(~df_sgar["in_ckd_sig"]) & (df_sgar["n_scaffolds_concordant"] == 4) & (df_sgar["gene"].isin(in_all_cohorts))]
    if len(out_cands) < 6:
        out_cands = df_sgar[(~df_sgar["in_ckd_sig"]) & (df_sgar["n_scaffolds_concordant"] >= 3) & (df_sgar["gene"].isin(in_all_cohorts))]
    top_out_ext = out_cands[~out_cands["is_lm"]].head(4)["gene"].tolist()
    top_out_lm = out_cands[out_cands["is_lm"]].head(2)["gene"].tolist()
    picked_drivers = list(dict.fromkeys(top_out_ext + top_out_lm))
    # Add 2 strong concordant renal signature genes for translational bridge
    bio_anchors = ["HAVCR1", "LCN2", "COL1A1", "COL3A1", "FN1", "SERPINE1", "CCL2", "SPP1", "TIMP1", "CPT1A", "PPARGC1A", "ACTA2", "TGFB1", "MYC", "FOS"]
    sig_cands = df_sgar[(df_sgar["gene"].isin(bio_anchors)) & (df_sgar["n_scaffolds_concordant"] >= 3) & (df_sgar["gene"].isin(in_all_cohorts))].head(3)["gene"].tolist()
    for g in sig_cands:
        if g not in picked_drivers and len(picked_drivers) < 8:
            picked_drivers.append(g)
    # Fill up to 8 if needed
    for g in out_cands["gene"].tolist():
        if g not in picked_drivers and len(picked_drivers) < 8:
            picked_drivers.append(g)

    # Also save analog-level expression matrix of picked drivers + top 4 regulators for Fig. 6F boxplots
    drv_meta = df_sgar[df_sgar["gene"].isin(picked_drivers)].copy()
    drv_meta.to_csv(TABLES_DIR / "vs_sgar_drivers_meta.csv", index=False)
    drv_long = analogs[["zinc_id", "series_id", "is_lead", "zrges_CKD_Fibrosis_ens"]].copy()
    drv_long["neg_zrges_ckd"] = act_vec
    drv_long["act_tier"] = np.where(act_vec >= hi_thr, "High", np.where(act_vec <= lo_thr, "Low", "Mid"))
    for g in picked_drivers:
        drv_long[f"g_{g}"] = X_an[:, g2i[g]]
    top_tfs = df_tfpw[(df_tfpw["kind"] == "CollecTRI_TF") & (df_tfpw["n_scaffolds_concordant"] >= 3)].head(3)["feature"].tolist()
    top_pws = df_tfpw[(df_tfpw["kind"] == "PROGENy_PW") & (df_tfpw["n_scaffolds_concordant"] >= 3)].head(3)["feature"].tolist()
    for ft in top_tfs:
        drv_long[f"tf_{ft}"] = coll_act[ft].to_numpy()
    for fp in top_pws:
        drv_long[f"pw_{fp}"] = prog_act[fp].to_numpy()
    drv_long.to_csv(TABLES_DIR / "vs_sgar_driver_analog_values.csv", index=False)
    print(f"  Picked 8 convergent SGAR drivers: {picked_drivers}", flush=True)
    print(f"  Top TFs: {top_tfs} | Top PWs: {top_pws}", flush=True)

    # =========================================================================
    # 5. FIG. 6G — Human Kidney Clinical Cohort Validation of SGAR Drivers
    # =========================================================================
    print("[5/6] Validating SGAR drivers in GSE142025 (n=27), GSE211785 (n=19), GSE175759 (n=68)...", flush=True)
    clin_rows = []
    sample_rows = []
    # Also score the signed SGAR driver module (flip sign by direction of drug reversal:
    # if drug suppresses gene -> gene expected HIGHER in diseased/low-eGFR kidneys!)
    drv_dirs = {r["gene"]: (-1.0 if r["spearman_rho"] < 0 else 1.0) for _, r in drv_meta.iterrows()}
    # Expected disease-pathogenic sign = -drug_reversal_sign (positive => upregulated in CKD!)
    def cohort_gene_vec(c_genes, c_z, g):
        cn = [norm_sym(x) for x in c_genes]
        if g not in cn:
            return None
        return c_z[cn.index(g), :].astype(float)

    # Check every driver gene + signed composite SGAR driver score
    for g in picked_drivers + ["SGAR_Composite"]:
        # GSE142025: Early vs Adv DN
        st142 = np.array([str(s) for s in pc["gse142_stages"]])
        m_e = np.array(["early" in s.lower() for s in st142])
        m_a = np.array(["adv" in s.lower() for s in st142])
        # GSE211785: Fibrosis % & eGFR
        fib211 = pc["gse211_fibrosis"].astype(float)
        egfr211 = pc["gse211_egfr"].astype(float)
        # GSE175759: eGFR
        egfr175 = pc["gse175_egfr"].astype(float)

        if g != "SGAR_Composite":
            v142 = cohort_gene_vec(pc["gse142_genes"], pc["gse142_z"], g)
            v211 = cohort_gene_vec(pc["gse211_genes"], pc["gse211_z"], g)
            v175 = cohort_gene_vec(pc["gse175_genes"], pc["gse175_z"], g)
        else:
            # Signed average: positive = pathogenic state targeted by RenLead!
            def comp(cg, cz):
                arrs = []
                for dg in picked_drivers:
                    vv = cohort_gene_vec(cg, cz, dg)
                    if vv is not None:
                        path_sign = -drv_dirs[dg]  # suppressed by active drugs -> pathogenic UP
                        arrs.append(path_sign * vv)
                return np.nanmean(np.vstack(arrs), axis=0) if arrs else None
            v142 = comp(pc["gse142_genes"], pc["gse142_z"])
            v211 = comp(pc["gse211_genes"], pc["gse211_z"])
            v175 = comp(pc["gse175_genes"], pc["gse175_z"])

        if v142 is not None:
            _, p142 = stats.mannwhitneyu(v142[m_a], v142[m_e], alternative="two-sided")
            clin_rows.append({"gene": g, "cohort": "GSE142025", "metric": "Adv_vs_Early_DN_diff",
                              "stat": round(float(np.nanmean(v142[m_a]) - np.nanmean(v142[m_e])), 4),
                              "p_val": float(p142), "n": int(m_a.sum() + m_e.sum()),
                              "drug_rev_sign": drv_dirs.get(g, -1.0)})
            for pi in np.where(m_e | m_a)[0]:
                sample_rows.append({"gene": g, "cohort": "GSE142025", "group": "Adv DN" if m_a[pi] else "Early DN",
                                    "x_cont": np.nan, "expr_z": float(v142[pi])})
        if v211 is not None:
            okf = np.isfinite(fib211) & np.isfinite(v211)
            rf, pf = stats.spearmanr(fib211[okf], v211[okf])
            clin_rows.append({"gene": g, "cohort": "GSE211785", "metric": "Spearman_vs_Fibrosis_pct",
                              "stat": round(float(rf), 4), "p_val": float(pf), "n": int(okf.sum()),
                              "drug_rev_sign": drv_dirs.get(g, -1.0)})
            for pi in np.where(okf)[0]:
                sample_rows.append({"gene": g, "cohort": "GSE211785", "group": "High Fib" if fib211[pi] >= np.nanmedian(fib211) else "Low Fib",
                                    "x_cont": float(fib211[pi]), "expr_z": float(v211[pi])})
        if v175 is not None:
            oke = np.isfinite(egfr175) & np.isfinite(v175)
            re_, pe = stats.spearmanr(egfr175[oke], v175[oke])
            clin_rows.append({"gene": g, "cohort": "GSE175759", "metric": "Spearman_vs_eGFR",
                              "stat": round(float(re_), 4), "p_val": float(pe), "n": int(oke.sum()),
                              "drug_rev_sign": drv_dirs.get(g, -1.0)})
            for pi in np.where(oke)[0]:
                sample_rows.append({"gene": g, "cohort": "GSE175759", "group": "eGFR<75" if egfr175[pi] < 75 else "eGFR>=75",
                                    "x_cont": float(egfr175[pi]), "expr_z": float(v175[pi])})

    df_clin = pd.DataFrame(clin_rows)
    df_clin["fdr"] = bh_fdr(df_clin["p_val"].to_numpy())
    df_clin.to_csv(TABLES_DIR / "vs_sgar_clinical_assoc.csv", index=False)
    pd.DataFrame(sample_rows).to_csv(TABLES_DIR / "vs_sgar_clinical_samples.csv.gz", index=False)
    print(df_clin[df_clin["gene"] == "SGAR_Composite"][["gene", "cohort", "metric", "stat", "p_val", "n"]].to_string(index=False), flush=True)
    print(df_clin.sort_values("p_val").head(10)[["gene", "cohort", "metric", "stat", "p_val"]].to_string(index=False), flush=True)

    # =========================================================================
    # 6. FIG. 6H Left — REAL KPMP scRNA-seq Atlas + Abedini2024 Spatial Niche Mapping
    # =========================================================================
    print("[6/6] Mapping SGAR drivers onto REAL KPMP scRNA-seq atlas & Abedini2024 spatial microenvironments...", flush=True)
    # A) Abedini 2024 Spatial Moran's I & Microenvironments (GME, IME, TME, FME)
    sp_moran = pd.read_parquet(SC_ANN / "abedini2024_tableS22_spatial_moran.parquet")
    sp_moran["gene_norm"] = sp_moran["gene_short_name"].astype(str).map(norm_sym)
    sp_moran["morans_I_f"] = pd.to_numeric(sp_moran["morans_I"], errors="coerce")
    sp_moran["q_val_f"] = pd.to_numeric(sp_moran["q_value"], errors="coerce")
    sp_me = pd.read_parquet(SC_ANN / "abedini2024_tableS23_microenv.parquet")
    me_sets = {col: set(sp_me[col].dropna().astype(str).map(norm_sym)) for col in ["GME", "IME", "TME", "FME"]}

    sp_rows = []
    # Also compute global distribution percentile of Moran's I
    all_mi = sp_moran["morans_I_f"].dropna().to_numpy()
    for g in picked_drivers:
        hit = sp_moran[sp_moran["gene_norm"] == g]
        mi = float(hit["morans_I_f"].iloc[0]) if len(hit) > 0 else np.nan
        qv = float(hit["q_val_f"].iloc[0]) if len(hit) > 0 else np.nan
        pct = float(100.0 * (all_mi < mi).mean()) if np.isfinite(mi) else np.nan
        niches = [k for k, s in me_sets.items() if g in s]
        sp_rows.append({
            "gene": g, "morans_I": round(mi, 4) if np.isfinite(mi) else np.nan,
            "morans_q": qv, "morans_pct": round(pct, 1) if np.isfinite(pct) else np.nan,
            "in_GME": int("GME" in niches), "in_IME": int("IME" in niches),
            "in_TME": int("TME" in niches), "in_FME": int("FME" in niches),
            "niches": "|".join(niches) if niches else "Pan-cortical",
        })
    df_sp = pd.DataFrame(sp_rows)
    df_sp.to_csv(TABLES_DIR / "vs_sgar_spatial_niche.csv", index=False)
    print("  Spatial niche mapping:")
    print(df_sp[["gene", "morans_I", "morans_pct", "niches"]].to_string(index=False), flush=True)

    # Check enrichment of top-100 SGAR drivers (any direction |meta_within_rho| high) across FME/TME/IME/GME!
    top100_sgar = set(df_sgar[df_sgar["n_scaffolds_concordant"] >= 3].head(150)["gene"].tolist())
    bg_2689 = set(genes_norm)
    enr_rows = []
    for niche in ["FME", "TME", "IME", "GME"]:
        ns = me_sets[niche] & bg_2689
        ov = len(top100_sgar & ns)
        a, b = ov, len(top100_sgar) - ov
        c, d = len(ns) - ov, len(bg_2689) - len(top100_sgar) - (len(ns) - ov)
        odds, pv = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
        enr_rows.append({"niche": niche, "n_overlap": ov, "n_niche_in_2689": len(ns), "odds_ratio": round(float(odds), 2), "fisher_p": float(pv)})
    pd.DataFrame(enr_rows).to_csv(TABLES_DIR / "vs_sgar_spatial_enrichment.csv", index=False)
    print("  Top-150 SGAR genes enrichment in Abedini2024 spatial niches:")
    print(pd.DataFrame(enr_rows).to_string(index=False), flush=True)

    # B) REAL KPMP single-cell atlas expression (kpmp_4cd166f1.h5ad backed='r')
    adata = ad.read_h5ad(KPMP_PATH, backed="r")
    obs = adata.obs[["subclass.l1", "subclass.l2", "condition.l1"]].copy()
    s1_l = obs["subclass.l1"].astype(str).to_numpy()
    s2_l = obs["subclass.l2"].astype(str).to_numpy()
    c1_l = obs["condition.l1"].astype(str).to_numpy()

    var_names = adata.var["feature_name"].astype(str).tolist() if "feature_name" in adata.var.columns else adata.var_names.astype(str).tolist()
    vnorm = [norm_sym(x) for x in var_names]
    v2col = {}
    for j, g in enumerate(vnorm):
        v2col.setdefault(g, j)

    # Map major renal lineages cleanly
    def map_lineage(s1, s2):
        if s2 == "aPT": return "aPT (Injured PT)"
        if s2 in ("PT-S1/2", "PT-S3"): return "Healthy PT"
        if s2 in ("dPT",): return "dPT"
        if s2 in ("FIB", "MYOF", "aFIB", "M-FIB"): return "FIB / MYOF"
        if s2 in ("POD", "dPOD"): return "Podocyte"
        if s2 in ("MC", "VSMC/P"): return "MC / VSMC"
        if s2 == "EC-GC": return "GEnC"
        if s1 == "TAL": return "TAL"
        if s1 in ("DCT", "CNT", "PC", "IC"): return "DCT / CD"
        if s1 == "IMM": return "Immune"
        return "Other"

    lin_arr = np.array([map_lineage(a, b) for a, b in zip(s1_l, s2_l)])
    keep_lineages = ["Healthy PT", "aPT (Injured PT)", "FIB / MYOF", "Podocyte", "MC / VSMC", "GEnC", "TAL", "DCT / CD", "Immune"]

    # Deterministic subsample up to 2,000 cells per lineage (max 18k total) for crisp fast reading + UMAP!
    rng = np.random.default_rng(2026)
    sel_cells = []
    for ln in keep_lineages:
        idx = np.where(lin_arr == ln)[0]
        if len(idx) > 2000:
            idx = rng.choice(idx, size=2000, replace=False)
        sel_cells.append(idx)
    sel_cells = np.sort(np.concatenate(sel_cells))
    print(f"  Reading {len(sel_cells):,} KPMP cells for SGAR driver expression + spatial/lineage dotplot...", flush=True)

    use_raw = adata.raw is not None
    # Chunked backed read for fast HDF5 I/O
    if use_raw:
        rv = adata.raw.var["feature_name"].astype(str).tolist() if "feature_name" in adata.raw.var.columns else adata.raw.var_names.astype(str).tolist()
        rv2c = {}
        for j, g in enumerate([norm_sym(x) for x in rv]):
            rv2c.setdefault(g, j)
        g_cols = [rv2c[g] for g in picked_drivers if g in rv2c]
        g_found = [g for g in picked_drivers if g in rv2c]
        xmat = adata.raw.X
    else:
        g_cols = [v2col[g] for g in picked_drivers if g in v2col]
        g_found = [g for g in picked_drivers if g in v2col]
        xmat = adata.X
    sub_X = np.empty((len(sel_cells), len(g_cols)), dtype=np.float32)
    g_cols_arr = np.array(g_cols, dtype=np.int64)
    for st in range(0, len(sel_cells), 2000):
        ed = min(st + 2000, len(sel_cells))
        blk = xmat[sel_cells[st:ed], :]
        if sp.issparse(blk):
            blk = blk[:, g_cols_arr].toarray()
        else:
            blk = np.asarray(blk)[:, g_cols_arr]
        sub_X[st:ed] = blk.astype(np.float32)
    if sub_X.max() > 30:
        sub_X = np.log1p(sub_X)

    sub_lin = lin_arr[sel_cells]
    sub_cond = c1_l[sel_cells]

    kp_rows = []
    for ln in keep_lineages:
        for cond in ["Ref", "CKD", "All"]:
            m = (sub_lin == ln) if cond == "All" else ((sub_lin == ln) & (sub_cond == cond))
            if m.sum() < 15:
                continue
            for gi, g in enumerate(g_found):
                vals = sub_X[m, gi]
                kp_rows.append({
                    "lineage": ln, "condition": cond, "n_cells": int(m.sum()), "gene": g,
                    "mean_expr": round(float(vals.mean()), 4),
                    "pct_expr": round(100.0 * float((vals > 0).mean()), 2),
                })
    df_kp = pd.DataFrame(kp_rows)
    df_kp.to_csv(TABLES_DIR / "vs_sgar_kpmp_celltypes.csv", index=False)

    # Also grab existing KPMP UMAP embedding if present in obsm!
    umap_keys = [k for k in adata.obsm.keys() if "umap" in k.lower()]
    if umap_keys:
        uk = umap_keys[0]
        coords = np.asarray(adata.obsm[uk][sel_cells, :2], dtype=np.float32)
        # Signed SGAR composite per cell (z-scored across selected cells)
        xz = (sub_X - sub_X.mean(0, keepdims=True)) / np.maximum(sub_X.std(0, keepdims=True), 1e-6)
        signs = np.array([-drv_dirs[g] for g in g_found], dtype=np.float32)
        comp_cell = (xz * signs[None, :]).mean(axis=1)
        pd.DataFrame({
            "umap_1": coords[:, 0], "umap_2": coords[:, 1],
            "lineage": sub_lin, "condition": sub_cond,
            "sgar_comp_z": np.round(comp_cell, 3),
        }).to_csv(TABLES_DIR / "vs_kpmp_umap_points.csv.gz", index=False)
        print(f"  Saved KPMP UMAP ({uk}, {len(sel_cells):,} cells) + dotplot ({len(g_found)}/{len(picked_drivers)} drivers found)!", flush=True)

    print(f"\n=== STEP 4 COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
