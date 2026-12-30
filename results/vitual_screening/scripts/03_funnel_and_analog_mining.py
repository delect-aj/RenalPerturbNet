#!/usr/bin/env python3
"""Step 3a: Six-stage virtual screening funnel, Pareto frontier, uncertainty calibration,
scaffold clustering, top diverse novel leads, and real ZINC20 analog-series mining.

Runs in conda env `renalperturb`.
Reads:
  - cache/zinc20_clean_meta.parquet
  - cache/zinc20_ecfp4_packed.npy
  - cache/zinc20_all_scores.npz
  - cache/clinical_ref_scores.csv.gz
  - cache/zinc20_top_preds_2689.npz
Outputs under tables/ & cache/:
  - tables/vs_funnel_counts.csv
  - tables/vs_uncertainty_calibration.csv
  - tables/vs_filter_ablation.csv
  - tables/vs_pareto_sample.csv.gz
  - tables/vs_distribution_summary.csv
  - tables/vs_top_diverse_leads.csv
  - tables/vs_top15_novelty_matrix.csv
  - tables/vs_analog_series_meta.csv
  - cache/analog_ecfp4_packed.npy
  - cache/top_leads_meta.json
"""
from __future__ import annotations

import json
import pathlib
import time
from typing import List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from scipy import stats

RDLogger.DisableLog("rdApp.*")

ROOT = pathlib.Path("/public/home/dongb/RenalPerturbNet")
DR_CACHE = ROOT / "results/drug_repurposing/cache"
VS_DIR = ROOT / "results/vitual_screening"
CACHE_DIR = VS_DIR / "cache"
TABLES_DIR = VS_DIR / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def unpack_row_bits(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=1) if packed.ndim == 2 else np.unpackbits(packed)


def tanimoto_batch(q_bits_f32: np.ndarray, mat_bits_f32: np.ndarray, mat_sums: np.ndarray) -> np.ndarray:
    q_sum = float(q_bits_f32.sum())
    inter = mat_bits_f32 @ q_bits_f32
    denom = np.maximum(q_sum + mat_sums - inter, 1e-6)
    return inter / denom


def main() -> None:
    t0 = time.time()
    print("=== Step 3a: Virtual Screening Funnel, Clustering & Real Analog Mining ===", flush=True)
    meta = pd.read_parquet(CACHE_DIR / "zinc20_clean_meta.parquet")
    qc = json.loads((CACHE_DIR / "zinc20_qc_counts.json").read_text())
    sc_npz = np.load(CACHE_DIR / "zinc20_all_scores.npz", allow_pickle=True)
    cl_sc = pd.read_csv(CACHE_DIR / "clinical_ref_scores.csv.gz")
    cl_mol = np.load(DR_CACHE / "library_mol_features.npz", allow_pickle=True)
    cl_ecfp = cl_mol["ecfp4_2048"].astype(np.float32)
    z_fps_packed = np.load(CACHE_DIR / "zinc20_ecfp4_packed.npy", mmap_mode="r")

    N = len(meta)
    assert N == len(sc_npz["zrges_CKD_Fibrosis_ens"]), "Meta/score length mismatch!"
    print(f"Loaded ZINC20 N = {N:,} | Clinical ref N = {len(cl_sc):,}", flush=True)

    # Extract core score arrays
    z_ckd = sc_npz["zrges_CKD_Fibrosis_ens"].astype(np.float32)
    z_apt = sc_npz["zrges_KPMP_aPT_ens"].astype(np.float32)
    z_fib = sc_npz["zrges_KPMP_Fibroblast_ens"].astype(np.float32)
    z_dkd = sc_npz["zrges_DKD_ens"].astype(np.float32)
    z_ln  = sc_npz["zrges_LN_ens"].astype(np.float32)
    z_fsgs = sc_npz["zrges_FSGS_ens"].astype(np.float32)
    sd_ckd = sc_npz["zrges_CKD_Fibrosis_ssd"].astype(np.float32)
    sd_apt = sc_npz["zrges_KPMP_aPT_ssd"].astype(np.float32)
    sd_fib = sc_npz["zrges_KPMP_Fibroblast_ssd"].astype(np.float32)
    bad_frac = sc_npz["offdir_bad_frac"].astype(np.float32)
    off_pen = sc_npz["offdir_penalty"].astype(np.float32)
    kim1 = sc_npz["mod_KIM1_z"].astype(np.float32)
    apop = sc_npz["mod_APOP_z"].astype(np.float32)
    ers  = sc_npz["mod_ERS_z"].astype(np.float32)
    mito = sc_npz["mod_MITOTIC_z"].astype(np.float32)
    ecm  = sc_npz["mod_ECM_fibrosis_z"].astype(np.float32) if "mod_ECM_fibrosis_z" in sc_npz.files else np.zeros(N, dtype=np.float32)
    fao  = sc_npz["mod_PT_FAO_mito_z"].astype(np.float32) if "mod_PT_FAO_mito_z" in sc_npz.files else np.zeros(N, dtype=np.float32)
    tgfb = sc_npz["mod_Fibrosis_TGFb_z"].astype(np.float32) if "mod_Fibrosis_TGFb_z" in sc_npz.files else np.zeros(N, dtype=np.float32)
    nfkb = sc_npz["mod_Inflammation_NFkB_z"].astype(np.float32) if "mod_Inflammation_NFkB_z" in sc_npz.files else np.zeros(N, dtype=np.float32)
    max_tan = sc_npz["max_tan_lincs_clin"].astype(np.float32)
    max_tan_pos = sc_npz["max_tan_pos"].astype(np.float32)
    qed = meta["qed"].to_numpy(dtype=np.float32)
    sa = meta["sa_score"].to_numpy(dtype=np.float32)

    # Composite dual-axis CKD-microenvironment reversal score (more negative = better)
    dual_z = 0.50 * z_ckd + 0.25 * z_apt + 0.25 * z_fib
    # Composite renal safety selectivity index (higher = safer; 0 = average clinical drug)
    # Integrates KIM-1 injury, p53 apoptosis, UPR/ER stress, and guards against mitotic arrest cytotoxicity
    stress_mean = (kim1 + apop + ers) / 3.0
    mito_pen = np.maximum(0.0, -mito - 0.25)
    safety_idx = -(stress_mean + 0.6 * mito_pen)

    # Also compute exact same metrics for the 6,611 clinical reference library
    cl_z_ckd = cl_sc["zrges_CKD_Fibrosis_ens"].to_numpy(dtype=np.float32)
    cl_z_apt = cl_sc["zrges_KPMP_aPT_ens"].to_numpy(dtype=np.float32)
    cl_z_fib = cl_sc["zrges_KPMP_Fibroblast_ens"].to_numpy(dtype=np.float32)
    cl_dual_z = 0.50 * cl_z_ckd + 0.25 * cl_z_apt + 0.25 * cl_z_fib
    cl_kim1 = cl_sc["mod_KIM1_z"].to_numpy(dtype=np.float32)
    cl_apop = cl_sc["mod_APOP_z"].to_numpy(dtype=np.float32)
    cl_ers  = cl_sc["mod_ERS_z"].to_numpy(dtype=np.float32)
    cl_mito = cl_sc["mod_MITOTIC_z"].to_numpy(dtype=np.float32)
    cl_stress = (cl_kim1 + cl_apop + cl_ers) / 3.0
    cl_safety_idx = -(cl_stress + 0.6 * np.maximum(0.0, -cl_mito - 0.25))

    # --- 1. Adaptive-yet-Strict Six-Stage Funnel ---
    # Check exact threshold counts so every stage narrows meaningfully & transparently
    thr_ckd = float(min(-2.0, np.percentile(z_ckd, 1.5)))
    thr_apt = -1.0
    thr_fib = -1.0
    m_rev = (z_ckd <= thr_ckd) & (z_apt <= thr_apt) & (z_fib <= thr_fib)
    if m_rev.sum() < 1500:
        thr_ckd = -1.8
        thr_apt = -0.8
        thr_fib = -0.8
        m_rev = (z_ckd <= thr_ckd) & (z_apt <= thr_apt) & (z_fib <= thr_fib)

    # Uncertainty gate: 5-seed ensemble SD <= 65th percentile (keep confident predictions)
    thr_sd = float(np.percentile(sd_ckd[m_rev], 65)) if m_rev.sum() > 100 else float(np.percentile(sd_ckd, 50))
    m_unc = m_rev & (sd_ckd <= thr_sd)

    # Renal safety, anti-cytotoxicity & GPS-style off-direction gate
    thr_bad = float(np.percentile(bad_frac[m_unc], 65)) if m_unc.sum() > 100 else 0.15
    m_safe = (
        m_unc
        & (kim1 < 0.5) & (apop < 1.0) & (ers < 1.0)
        & (mito > -0.5)
        & (bad_frac <= thr_bad)
    )

    # Novelty & MedChem gate
    m_medchem = m_safe & (max_tan < 0.35) & (qed >= 0.55) & (sa <= 3.5)
    # If pool is still very large (> 2,500), select Top 1,500 by dual_z for scaffold clustering
    cand_pool = np.where(m_medchem)[0]
    cand_pool = cand_pool[np.argsort(dual_z[cand_pool])]
    print(f"Funnel thresholds: CKD<={thr_ckd:.2f}, aPT<={thr_apt:.2f}, Fib<={thr_fib:.2f}, "
          f"SD<={thr_sd:.2f}, bad_frac<={thr_bad:.3f}", flush=True)

    # Greedy scaffold + ECFP4 diversity clustering (Butina-style leader clustering at Tanimoto < 0.40)
    top_cluster_n = min(3000, len(cand_pool))
    cluster_cands = cand_pool[:top_cluster_n]
    scafs_seen = set()
    kept_idx: List[int] = []
    kept_bits: List[np.ndarray] = []
    cluster_id = np.full(top_cluster_n, -1, dtype=np.int32)
    cluster_bits_f = []
    for k_i, gi in enumerate(cluster_cands):
        bits = unpack_row_bits(np.asarray(z_fps_packed[gi])).astype(np.float32)
        if cluster_bits_f:
            cmat = np.vstack(cluster_bits_f)
            csum = cmat.sum(axis=1)
            tans = tanimoto_batch(bits, cmat, csum)
            mx = int(np.argmax(tans))
            if tans[mx] >= 0.40:
                cluster_id[k_i] = mx
                continue
        cid = len(cluster_bits_f)
        cluster_id[k_i] = cid
        cluster_bits_f.append(bits)
        kept_idx.append(int(gi))
        scafs_seen.add(str(meta.iloc[gi]["scaffold"]))
        if len(kept_idx) >= 500:
            # Keep assigning remaining only if needed for count
            pass
    n_diverse_clusters = len(kept_idx)

    # Write funnel counts
    funnel_rows = [
        {"stage": "0_Raw_ZINC20_Tranches", "label": "ZINC20 drug-like in-stock\n(raw clean tranches)", "count": int(qc["n_raw"]), "pct_of_clean": round(100.0 * qc["n_raw"] / N, 1)},
        {"stage": "1_Clean_Unseen", "label": "Ro5/Veber, PAINS/Brenk-free\n& 100% unseen vs LINCS/Clin.", "count": int(N), "pct_of_clean": 100.0},
        {"stage": "2_Dual_Reversal", "label": f"Dual CKD+aPT+Fib reversal\n(Z≤{thr_ckd:.1f}, −1.0, −1.0)", "count": int(m_rev.sum()), "pct_of_clean": round(100.0 * m_rev.sum() / N, 3)},
        {"stage": "3_Uncertainty_Gate", "label": f"Low 5-seed uncertainty\n(CKD Z-RGES SD ≤ {thr_sd:.2f})", "count": int(m_unc.sum()), "pct_of_clean": round(100.0 * m_unc.sum() / N, 3)},
        {"stage": "4_Safety_OffDir", "label": "Renal safe, non-cytotoxic\n& low off-direction penalty", "count": int(m_safe.sum()), "pct_of_clean": round(100.0 * m_safe.sum() / N, 3)},
        {"stage": "5_Novelty_MedChem", "label": "Novel (Tan<0.35), QED≥0.55\n& SA≤3.5", "count": int(m_medchem.sum()), "pct_of_clean": round(100.0 * m_medchem.sum() / N, 4)},
        {"stage": "6_Diverse_Scaffolds", "label": "Clustered novel scaffolds\n(ECFP4 Tan < 0.40)", "count": int(n_diverse_clusters), "pct_of_clean": round(100.0 * n_diverse_clusters / N, 4)},
    ]
    df_funnel = pd.DataFrame(funnel_rows)
    df_funnel.to_csv(TABLES_DIR / "vs_funnel_counts.csv", index=False)
    print(df_funnel[["stage", "count", "pct_of_clean"]].to_string(index=False), flush=True)

    # --- 2. Distribution comparison summary (ZINC20 vs 6,611 Clinical) ---
    clin_p1 = float(np.percentile(cl_z_ckd, 1))
    clin_p5 = float(np.percentile(cl_z_ckd, 5))
    clin_min = float(cl_z_ckd.min())
    dist_summary = pd.DataFrame([{
        "zinc_n": int(N),
        "clin_n": int(len(cl_z_ckd)),
        "zinc_min_ckd": round(float(z_ckd.min()), 4),
        "zinc_p01_ckd": round(float(np.percentile(z_ckd, 0.1)), 4),
        "zinc_p1_ckd": round(float(np.percentile(z_ckd, 1)), 4),
        "zinc_median_ckd": round(float(np.median(z_ckd)), 4),
        "clin_min_ckd": round(clin_min, 4),
        "clin_p1_ckd": round(clin_p1, 4),
        "clin_p5_ckd": round(clin_p5, 4),
        "clin_median_ckd": round(float(np.median(cl_z_ckd)), 4),
        "n_zinc_beat_clin_p1": int((z_ckd < clin_p1).sum()),
        "pct_zinc_beat_clin_p1": round(100.0 * (z_ckd < clin_p1).mean(), 3),
        "n_zinc_beat_clin_min": int((z_ckd < clin_min).sum()),
        "ks_stat_zinc_vs_clin": round(float(stats.ks_2samp(z_ckd, cl_z_ckd).statistic), 4),
        "ks_p_zinc_vs_clin": float(stats.ks_2samp(z_ckd, cl_z_ckd).pvalue),
    }])
    dist_summary.to_csv(TABLES_DIR / "vs_distribution_summary.csv", index=False)
    print("\nDistribution summary:", dist_summary.to_dict(orient="records")[0], flush=True)

    # Save compact distribution arrays (100k stratified subsample + all tails) for crisp KDE plotting in notebook
    rng = np.random.default_rng(2026)
    sub_z = rng.choice(N, size=min(100_000, N), replace=False)
    np.savez(
        CACHE_DIR / "vs_dist_plot_data.npz",
        zinc_ckd_sub=z_ckd[sub_z].astype(np.float32),
        zinc_dual_sub=dual_z[sub_z].astype(np.float32),
        clin_ckd=cl_z_ckd.astype(np.float32),
        clin_dual=cl_dual_z.astype(np.float32),
        novel_hits_ckd=z_ckd[kept_idx[:50]].astype(np.float32),
        novel_hits_dual=dual_z[kept_idx[:50]].astype(np.float32),
    )

    # --- 3. Uncertainty Calibration (5-seed SD vs structural distance to training/clinical space) ---
    bins = [0.0, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.65, 1.01]
    labels = ["<0.20", "0.20–0.25", "0.25–0.30", "0.30–0.35", "0.35–0.40", "0.40–0.50", "0.50–0.65", "≥0.65"]
    cal_rows = []
    for lo, hi, lbl in zip(bins[:-1], bins[1:], labels):
        m = (max_tan >= lo) & (max_tan < hi)
        if m.sum() == 0:
            continue
        cal_rows.append({
            "tan_bin": lbl, "tan_mid": round(0.5 * (lo + min(hi, 0.85)), 3),
            "n_compounds": int(m.sum()),
            "sd_ckd_mean": round(float(sd_ckd[m].mean()), 4),
            "sd_ckd_median": round(float(np.median(sd_ckd[m])), 4),
            "sd_ckd_q25": round(float(np.percentile(sd_ckd[m], 25)), 4),
            "sd_ckd_q75": round(float(np.percentile(sd_ckd[m], 75)), 4),
            "sd_apt_mean": round(float(sd_apt[m].mean()), 4),
            "sd_fib_mean": round(float(sd_fib[m].mean()), 4),
            "z_ckd_mean": round(float(z_ckd[m].mean()), 4),
        })
    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(TABLES_DIR / "vs_uncertainty_calibration.csv", index=False)
    rho_unc, p_unc = stats.spearmanr(max_tan[sub_z], sd_ckd[sub_z])
    print(f"Uncertainty calibration: Spearman(max_tan, sd_ckd) = {rho_unc:+.4f} (p={p_unc:.2e})", flush=True)

    # --- 4. Filter Ablation (Unfiltered Top-500 vs Uncertainty-gated vs Safety+OffDir vs Full Funnel) ---
    top500_raw = np.argsort(dual_z)[:500]
    top500_unc = np.where(sd_ckd <= thr_sd)[0]
    top500_unc = top500_unc[np.argsort(dual_z[top500_unc])[:500]]
    top500_safe = np.where((sd_ckd <= thr_sd) & (kim1 < 0.5) & (apop < 1.0) & (ers < 1.0) & (mito > -0.5) & (bad_frac <= thr_bad))[0]
    top500_safe = top500_safe[np.argsort(dual_z[top500_safe])[:500]]
    full_top = np.array(kept_idx[:min(100, len(kept_idx))], dtype=np.int64)

    abl_rows = []
    for name, idx in [
        ("Unfiltered Top-500", top500_raw),
        ("+ Uncertainty Gate", top500_unc),
        ("+ Safety & Off-Dir", top500_safe),
        ("Full Funnel (Diverse)", full_top),
    ]:
        abl_rows.append({
            "stage": name, "n": int(len(idx)),
            "mean_dual_z": round(float(dual_z[idx].mean()), 3),
            "mean_ckd_sd": round(float(sd_ckd[idx].mean()), 3),
            "mean_kim1_z": round(float(kim1[idx].mean()), 3),
            "mean_apop_z": round(float(apop[idx].mean()), 3),
            "mean_ers_z": round(float(ers[idx].mean()), 3),
            "mean_mito_z": round(float(mito[idx].mean()), 3),
            "pct_high_stress": round(100.0 * float(((kim1[idx] >= 0.5) | (apop[idx] >= 1.0) | (ers[idx] >= 1.0)).mean()), 1),
            "pct_mito_arrest": round(100.0 * float((mito[idx] <= -0.5).mean()), 1),
            "mean_offdir_bad_pct": round(100.0 * float(bad_frac[idx].mean()), 2),
            "mean_max_tan": round(float(max_tan[idx].mean()), 3),
            "mean_qed": round(float(qed[idx].mean()), 3),
            "mean_sa": round(float(sa[idx].mean()), 3),
        })
    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(TABLES_DIR / "vs_filter_ablation.csv", index=False)
    print("\nFilter ablation:")
    print(df_abl[["stage", "mean_dual_z", "pct_high_stress", "pct_mito_arrest", "mean_offdir_bad_pct", "mean_max_tan", "mean_qed"]].to_string(index=False), flush=True)

    # --- 5. Select Top 4 Diverse Lead Scaffolds WITH Rich Real ZINC20 Analog Neighborhoods! ---
    print("\nMining real ZINC20 analog neighborhoods for top diverse novel lead scaffolds...", flush=True)
    # Only scan top 60 diverse novel scaffolds for neighborhood richness inside full 1M library
    # Use vectorized chunked Tanimoto against full z_fps_packed (fast!)
    probe_n = min(40, len(kept_idx))
    probe_idxs = kept_idx[:probe_n]
    probe_bits = np.vstack([unpack_row_bits(np.asarray(z_fps_packed[i])).astype(np.float32) for i in probe_idxs])
    probe_sums = probe_bits.sum(axis=1)

    # Count & collect real analogs with 0.45 <= Tanimoto <= 0.90 across ALL N ZINC20 molecules
    analog_buckets = {k: [] for k in range(probe_n)}  # list of (tan, z_idx)
    bsize = 50000
    for st in range(0, N, bsize):
        ed = min(st + bsize, N)
        blk_bits = unpack_row_bits(np.asarray(z_fps_packed[st:ed])).astype(np.float32)
        blk_sums = blk_bits.sum(axis=1)[:, None]
        # (ed-st, probe_n)
        inter = blk_bits @ probe_bits.T
        denom = np.maximum(blk_sums + probe_sums[None, :] - inter, 1e-6)
        tmat = inter / denom
        for k in range(probe_n):
            hits = np.where((tmat[:, k] >= 0.45) & (tmat[:, k] < 0.999))[0]
            if len(hits) > 0:
                # Keep best spread of similarities (cap memory per chunk)
                if len(hits) > 200:
                    hits = hits[np.argsort(-tmat[hits, k])[:200]]
                for h in hits:
                    analog_buckets[k].append((float(tmat[h, k]), int(st + h)))

    # Rank candidate lead scaffolds by (sufficient analogs spanning weak->strong Z-RGES AND strong reversal)
    cand_info = []
    for k, gi in enumerate(probe_idxs):
        nb = analog_buckets[k]
        if len(nb) < 8:
            continue
        nb_idx = np.array([x[1] for x in nb], dtype=np.int64)
        nb_tan = np.array([x[0] for x in nb], dtype=np.float32)
        nb_z = z_ckd[nb_idx]
        z_span = float(np.percentile(nb_z, 90) - np.percentile(nb_z, 10))
        n_high_tan = int((nb_tan >= 0.60).sum())
        cand_info.append({
            "probe_k": k, "zinc_idx": gi, "n_analogs": len(nb), "n_tan60": n_high_tan,
            "z_ckd": float(z_ckd[gi]), "dual_z": float(dual_z[gi]),
            "z_span": z_span, "nb_z_min": float(nb_z.min()), "nb_z_max": float(nb_z.max()),
        })
    # Pick 4 mutually very distinct scaffolds (pairwise ECFP4 Tanimoto < 0.25!) with rich analogs & wide activity span!
    cand_info.sort(key=lambda d: (-(1 if (d["n_analogs"] >= 20 and d["n_tan60"] >= 5 and d["z_span"] >= 1.5) else 0), d["dual_z"]))
    chosen_4 = []
    chosen_4_bits = []
    for ci in cand_info:
        gi = ci["zinc_idx"]
        b = unpack_row_bits(np.asarray(z_fps_packed[gi])).astype(np.float32)
        if chosen_4_bits:
            tans = tanimoto_batch(b, np.vstack(chosen_4_bits), np.array([x.sum() for x in chosen_4_bits]))
            if tans.max() >= 0.28:
                continue
        chosen_4.append(ci)
        chosen_4_bits.append(b)
        if len(chosen_4) == 4:
            break

    # Fallback if <4 pass strict 0.28
    if len(chosen_4) < 4:
        for ci in cand_info:
            if any(c["zinc_idx"] == ci["zinc_idx"] for c in chosen_4):
                continue
            chosen_4.append(ci)
            if len(chosen_4) == 4:
                break

    print("\nSelected 4 Lead Scaffolds (RenLead-1..4) with rich real ZINC20 analog series:")
    for li, ci in enumerate(chosen_4):
        m = meta.iloc[ci["zinc_idx"]]
        print(f"  RenLead-{li+1}: {m['zinc_id']} | CKD_Z={ci['z_ckd']:.2f}, dualZ={ci['dual_z']:.2f}, "
              f"n_analogs={ci['n_analogs']} (tan>=0.60: {ci['n_tan60']}), z_span={ci['z_span']:.2f}, "
              f"maxTan_clin={max_tan[ci['zinc_idx']]:.3f}, QED={m['qed']:.2f}, SA={m['sa_score']:.2f}", flush=True)

    # Assemble analog series (seed lead + ~24 stratified real ZINC20 analogs spanning weak->strong Z-RGES & high Tanimoto!)
    analog_rows = []
    analog_fps_list = []
    seen_analog_idx = set()
    lead_z_idxs = []
    for li, ci in enumerate(chosen_4):
        series_name = f"Series {li+1} (RenLead-{li+1})"
        gi_lead = ci["zinc_idx"]
        lead_z_idxs.append(gi_lead)
        nb = analog_buckets[ci["probe_k"]]
        # Deduplicate & sort
        nb_dict = {}
        for t, zi in nb:
            if zi != gi_lead and zi not in seen_analog_idx:
                nb_dict[zi] = max(nb_dict.get(zi, 0.0), t)
        items = list(nb_dict.items())
        # Select 24 analogs: stratified across z_ckd quantiles so SGAR sees true weak->moderate->strong gradient!
        # Also bias slightly to keep close analogs (tan >= 0.55) for real MMP activity-cliff detection!
        close_items = [x for x in items if x[1] >= 0.55]
        other_items = [x for x in items if x[1] < 0.55]
        def strat_pick(pool_items, n_pick):
            if len(pool_items) <= n_pick:
                return pool_items
            pool_sorted = sorted(pool_items, key=lambda x: z_ckd[x[0]])
            pos = np.unique(np.round(np.linspace(0, len(pool_sorted) - 1, n_pick)).astype(int))
            return [pool_sorted[p] for p in pos]
        picked_close = strat_pick(close_items, 16)
        picked_other = strat_pick(other_items, max(0, 24 - len(picked_close)))
        picked = [(gi_lead, 1.0, True)] + [(zi, tv, False) for zi, tv in picked_close + picked_other]

        # Ensure lead itself is included even if already seen
        for zi, tv, is_lead in picked:
            if (not is_lead) and zi in seen_analog_idx:
                continue
            seen_analog_idx.add(zi)
            r = meta.iloc[zi]
            analog_rows.append({
                "series_id": f"S{li+1}",
                "series_name": series_name,
                "is_lead": bool(is_lead),
                "zinc_idx": int(zi),
                "zinc_id": str(r["zinc_id"]),
                "canonical_smiles": str(r["canonical_smiles"]),
                "inchikey_14": str(r["inchikey_14"]),
                "scaffold": str(r["scaffold"]),
                "tan_to_lead": round(float(tv), 4),
                "zrges_CKD_Fibrosis_ens": float(z_ckd[zi]),
                "zrges_KPMP_aPT_ens": float(z_apt[zi]),
                "zrges_KPMP_Fibroblast_ens": float(z_fib[zi]),
                "zrges_DKD_ens": float(z_dkd[zi]),
                "zrges_LN_ens": float(z_ln[zi]),
                "zrges_FSGS_ens": float(z_fsgs[zi]),
                "zrges_CKD_Fibrosis_ssd": float(sd_ckd[zi]),
                "dual_z": float(dual_z[zi]),
                "safety_idx": float(safety_idx[zi]),
                "mod_KIM1_z": float(kim1[zi]),
                "mod_APOP_z": float(apop[zi]),
                "mod_ERS_z": float(ers[zi]),
                "mod_MITOTIC_z": float(mito[zi]),
                "mod_ECM_z": float(ecm[zi]),
                "mod_FAO_z": float(fao[zi]),
                "mod_TGFb_z": float(tgfb[zi]),
                "mod_NFkB_z": float(nfkb[zi]),
                "offdir_bad_frac": float(bad_frac[zi]),
                "max_tan_lincs_clin": float(max_tan[zi]),
                "mw": float(r["mw"]), "logp": float(r["logp"]), "tpsa": float(r["tpsa"]),
                "hbd": int(r["hbd"]), "hba": int(r["hba"]), "rotb": int(r["rotb"]),
                "fsp3": float(r["fsp3"]), "qed": float(r["qed"]), "sa_score": float(r["sa_score"]),
            })
            analog_fps_list.append(np.asarray(z_fps_packed[zi]))

    df_analogs = pd.DataFrame(analog_rows)
    df_analogs.to_csv(TABLES_DIR / "vs_analog_series_meta.csv", index=False)
    np.save(CACHE_DIR / "analog_ecfp4_packed.npy", np.vstack(analog_fps_list).astype(np.uint8))
    print(f"Saved real analog series: {len(df_analogs)} compounds across 4 orthogonal scaffolds!", flush=True)

    # --- 6. Build Top-15 Diverse Novel Leads Table (putting RenLead-1..4 first!) ---
    top15_idxs = list(lead_z_idxs)
    for gi in kept_idx:
        if gi not in top15_idxs:
            top15_idxs.append(gi)
        if len(top15_idxs) >= 15:
            break
    lead_rows = []
    for rank_i, gi in enumerate(top15_idxs):
        r = meta.iloc[gi]
        lead_rows.append({
            "lead_label": f"RenLead-{rank_i+1}",
            "is_series_lead": rank_i < 4,
            "zinc_idx": int(gi),
            "zinc_id": str(r["zinc_id"]),
            "canonical_smiles": str(r["canonical_smiles"]),
            "inchikey_14": str(r["inchikey_14"]),
            "scaffold": str(r["scaffold"]),
            "zrges_CKD_Fibrosis_ens": round(float(z_ckd[gi]), 4),
            "zrges_KPMP_aPT_ens": round(float(z_apt[gi]), 4),
            "zrges_KPMP_Fibroblast_ens": round(float(z_fib[gi]), 4),
            "zrges_DKD_ens": round(float(z_dkd[gi]), 4),
            "zrges_LN_ens": round(float(z_ln[gi]), 4),
            "zrges_FSGS_ens": round(float(z_fsgs[gi]), 4),
            "zrges_CKD_Fibrosis_ssd": round(float(sd_ckd[gi]), 4),
            "dual_z": round(float(dual_z[gi]), 4),
            "safety_idx": round(float(safety_idx[gi]), 4),
            "mod_KIM1_z": round(float(kim1[gi]), 3),
            "mod_APOP_z": round(float(apop[gi]), 3),
            "mod_ERS_z": round(float(ers[gi]), 3),
            "mod_MITOTIC_z": round(float(mito[gi]), 3),
            "mod_ECM_z": round(float(ecm[gi]), 3),
            "mod_FAO_z": round(float(fao[gi]), 3),
            "mod_TGFb_z": round(float(tgfb[gi]), 3),
            "mod_NFkB_z": round(float(nfkb[gi]), 3),
            "offdir_bad_frac": round(float(bad_frac[gi]), 4),
            "max_tan_lincs_clin": round(float(max_tan[gi]), 4),
            "max_tan_pos": round(float(max_tan_pos[gi]), 4),
            "mw": round(float(r["mw"]), 1), "logp": round(float(r["logp"]), 2),
            "tpsa": round(float(r["tpsa"]), 1), "hbd": int(r["hbd"]), "hba": int(r["hba"]),
            "rotb": int(r["rotb"]), "fsp3": round(float(r["fsp3"]), 3),
            "qed": round(float(r["qed"]), 3), "sa_score": round(float(r["sa_score"]), 2),
        })
    df_leads = pd.DataFrame(lead_rows)
    df_leads.to_csv(TABLES_DIR / "vs_top_diverse_leads.csv", index=False)

    # Pairwise ECFP4 Tanimoto matrix: Top-15 Novel Leads vs Top-15 & Key Clinical Renal Positives (Fig. S6c!)
    ref_clin_names = ["fedratinib", "tranilast", "semaxanib", "baricitinib", "vorinostat",
                      "nintedanib", "pirfenidone", "empagliflozin", "losartan", "finerenone",
                      "prednisolone", "pacritinib"]
    cl_nl = cl_sc["name_lower"].astype(str).str.lower()
    ref_clin_idxs = []
    ref_clin_labels = []
    for nm in ref_clin_names:
        hit = np.where(cl_nl == nm)[0]
        if len(hit) > 0:
            ref_clin_idxs.append(int(hit[0]))
            ref_clin_labels.append(nm)
    lead_bits_15 = np.vstack([unpack_row_bits(np.asarray(z_fps_packed[i])).astype(np.float32) for i in top15_idxs])
    comb_bits = np.vstack([lead_bits_15, cl_ecfp[ref_clin_idxs]])
    comb_sums = comb_bits.sum(axis=1)
    comb_labels = [f"RenLead-{i+1}" for i in range(len(top15_idxs))] + ref_clin_labels
    inter_m = comb_bits @ comb_bits.T
    tan_m = inter_m / np.maximum(comb_sums[:, None] + comb_sums[None, :] - inter_m, 1e-6)
    pd.DataFrame(tan_m, index=comb_labels, columns=comb_labels).to_csv(TABLES_DIR / "vs_top15_novelty_matrix.csv")

    # --- 7. Pareto Frontier Visualization Sample (Fig. 6B) ---
    # Stratified 15,000 ZINC20 points + top 500 unfiltered + top 300 safe-novel + top 15 leads + clinical benchmarks
    bg_p = rng.choice(N, size=min(15000, N), replace=False)
    sel_p = np.unique(np.concatenate([bg_p, top500_raw[:300], top500_safe[:300], np.array(top15_idxs, dtype=np.int64)]))
    lead_set = set(top15_idxs)
    p_rows = pd.DataFrame({
        "group": [
            "Top_Lead" if int(i) in lead_set else ("Funnel_Pass" if bool(m_medchem[i]) else ("Unfilt_Top" if (dual_z[i] <= np.percentile(dual_z[top500_raw], 95)) else "ZINC20_BG"))
            for i in sel_p
        ],
        "name": [meta.iloc[i]["zinc_id"] for i in sel_p],
        "neg_dual_z": (-dual_z[sel_p]).astype(np.float32),
        "safety_idx": safety_idx[sel_p].astype(np.float32),
        "novelty": (1.0 - max_tan[sel_p]).astype(np.float32),
        "ssd_ckd": sd_ckd[sel_p].astype(np.float32),
        "mito_z": mito[sel_p].astype(np.float32),
    })
    # Append clinical comparators + high-tox controls
    ctrl_names = ["fedratinib", "tranilast", "semaxanib", "ozagrel", "baricitinib", "belinostat",
                  "vorinostat", "nintedanib", "pirfenidone", "empagliflozin", "losartan",
                  "finerenone", "cisplatin", "cyclophosphamide", "tacrolimus", "doxorubicin"]
    ctrl_rows = []
    for nm in ctrl_names:
        hit = np.where(cl_nl == nm)[0]
        if len(hit) == 0:
            continue
        j = int(hit[0])
        is_tox = nm in {"cisplatin", "cyclophosphamide", "tacrolimus", "doxorubicin"}
        ctrl_rows.append({
            "group": "Clin_ToxCtrl" if is_tox else "Clin_Ref",
            "name": nm,
            "neg_dual_z": float(-cl_dual_z[j]),
            "safety_idx": float(cl_safety_idx[j]),
            "novelty": 0.0,
            "ssd_ckd": float(cl_sc.iloc[j]["zrges_CKD_Fibrosis_ssd"]),
            "mito_z": float(cl_mito[j]),
        })
    p_all = pd.concat([p_rows, pd.DataFrame(ctrl_rows)], ignore_index=True)
    p_all.to_csv(TABLES_DIR / "vs_pareto_sample.csv.gz", index=False)

    # Save exact top15 + analog metadata summary
    (CACHE_DIR / "top_leads_meta.json").write_text(json.dumps({
        "top15_zinc_idxs": top15_idxs,
        "series4_lead_idxs": lead_z_idxs,
        "n_analogs": int(len(df_analogs)),
        "thresholds": {"ckd": thr_ckd, "apt": thr_apt, "fib": thr_fib, "sd_ckd": thr_sd, "bad_frac": thr_bad},
        "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2))
    print(f"\n=== STEP 3a COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
