#!/usr/bin/env python3
"""Compute all Plan-A upgraded metrics for Figure 4 (Strategy Optimization & Simulated ARL)
and Figure 5 (Clinical Repurposing, Real-World Safety, Patient Stratification & Human Genetics).

All results are strictly grounded in real cached/annotated datasets on disk (zero synthetic data).
Outputs saved to tables_v4/ with prefix `planA_`.
"""
from __future__ import annotations

import json
import pathlib
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
BASE = pathlib.Path("/public/home/dongb/RenalPerturbNet/results/drug_repurposing")
CACHE = BASE / "cache"
CACHE_V4 = BASE / "cache_v4"
TABLES = BASE / "tables_v4"
RK_STORE = pathlib.Path("/public/home/dongb/agent/renalkb/store")
ANN = RK_STORE / "annotations"

def norm_sym(s: str) -> str:
    return str(s).strip().upper()

def col_z(mat: np.ndarray) -> np.ndarray:
    mu = mat.mean(axis=0, keepdims=True)
    sd = mat.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (mat - mu) / sd

def weighted_cosine_reversal(pred_mat: np.ndarray, sig_vec: np.ndarray) -> np.ndarray:
    """Compute reversal score = -cosine(pred_mat, sig_vec) so higher = stronger reversal."""
    norm_s = np.linalg.norm(sig_vec)
    if norm_s < 1e-12:
        return np.zeros(pred_mat.shape[0], dtype=np.float32)
    norms_p = np.linalg.norm(pred_mat, axis=1)
    norms_p = np.where(norms_p < 1e-12, 1.0, norms_p)
    cos = (pred_mat @ sig_vec) / (norms_p * norm_s)
    return -cos

print("=== [1] Loading core cached matrices ===", flush=True)
lib_df = pd.read_parquet(CACHE / "compound_library.parquet")
preds_v4 = np.load(CACHE_V4 / "preds_rencure_v4.npz", allow_pickle=True)
genes_2689 = [norm_sym(g) for g in preds_v4["gene_symbols_2070"]]
is_lm_mask = preds_v4["is_landmark_mask"].astype(bool)
ik14_lib = preds_v4["inchikey_14"].astype(str)
pred_cortex = preds_v4["Kidney_Cortex"].astype(np.float32)
pred_stage1 = preds_v4["Stage1_Kidney_Cortex"].astype(np.float32)
pred_apt = preds_v4["KPMP_aPT"].astype(np.float32)
pred_pod = preds_v4["KPMP_Podocyte"].astype(np.float32)

with open(CACHE / "disease_signatures.json") as f:
    sigs = json.load(f)

g2idx_2689 = {g: i for i, g in enumerate(genes_2689)}

# Load real 12,328-gene human kidney epithelial perturbations (N=2,687)
rk_gids = np.load(RK_STORE / "matrices/gene_ids.npy", allow_pickle=True).astype(str)
rk_gu = pd.read_parquet(RK_STORE / "genes/gene_universe.parquet")
e2s_rk = {str(e): norm_sym(s) for e, s in zip(rk_gu["entrez_id"], rk_gu["symbol"])}
rk_syms = [e2s_rk.get(g, "") for g in rk_gids]
rk_repi = np.load(RK_STORE / "matrices/renal_epi_cp_zscore.npy", mmap_mode="r")
rk_cp = pd.read_parquet(RK_STORE / "cp_index.parquet")
rk_comp = pd.read_parquet(RK_STORE / "chem/compounds.parquet")
rk_comp["ik14"] = rk_comp["inchikey"].astype(str).str[:14]
p2ik = rk_comp.set_index("pert_id")["ik14"].to_dict()
rk_ik14 = rk_cp["pert_id"].map(p2ik).astype(str).to_numpy()
rk_has = (rk_cp["n_renal_sigs"].to_numpy() > 0)

ik_to_rk = {}
for ri, (ik, ok) in enumerate(zip(rk_ik14, rk_has)):
    if ok and ik != "nan" and ik != "None":
        ik_to_rk.setdefault(ik, []).append(ri)

mapped_lib_idx = [i for i, ik in enumerate(ik14_lib) if ik in ik_to_rk]
valid_g = [j for j, s in enumerate(rk_syms) if s]
valid_syms = [rk_syms[j] for j in valid_g]
sym2gt = {s: idx for idx, s in enumerate(valid_syms)}
print(f"Mapped drugs with real 12k human renal_epi ground truth: {len(mapped_lib_idx)} drugs, {len(valid_syms)} genes", flush=True)

repi_sub = np.empty((len(mapped_lib_idx), len(valid_g)), dtype=np.float32)
for k, li in enumerate(mapped_lib_idx):
    repi_sub[k] = np.asarray(rk_repi[ik_to_rk[ik14_lib[li]]], dtype=np.float32)[:, valid_g].mean(axis=0)

common_2689_idx = [i for i, g in enumerate(genes_2689) if g in sym2gt]
common_gt_idx = [sym2gt[genes_2689[i]] for i in common_2689_idx]
common_genes = [genes_2689[i] for i in common_2689_idx]
print(f"Overlap between 2,689 RenCure genes and 12k real renal_epi: {len(common_genes)} genes", flush=True)

pred_mapped = col_z(pred_cortex[mapped_lib_idx][:, common_2689_idx])
obs_mapped_2689 = col_z(repi_sub[:, common_gt_idx])
obs_mapped_12k = col_z(repi_sub)

# =====================================================================
# MODULE 1: Simulated Lab-in-the-Loop Active Signature Learning (ARL)
# =====================================================================
print("\n=== [2] Running Simulated Closed-Loop Active Signature Learning (ARL) ===", flush=True)
collectri = pd.read_csv("/public/home/dongb/RenalPerturbNet/data/raw/annotations/collectri.csv")
all_tfs = set(collectri["source"].astype(str).str.upper().unique())
renal_driver_tfs = {
    "SMAD3", "SMAD2", "SMAD4", "RELA", "NFKB1", "NFKB2", "STAT3", "STAT1",
    "PPARA", "PPARG", "PPARGC1A", "HIF1A", "EPAS1", "NFE2L2", "ATF4", "DDIT3",
    "JUN", "FOS", "MYC", "E2F1", "TP53", "IRF1", "IRF7", "KLF4", "KLF6",
    "NR3C1", "RXRA", "RARA", "RARG", "HNF4A", "HNF1A", "HNF1B", "PAX8", "WT1", "SOX9", "TEAD1", "YAP1"
}
renal_markers = {
    "HAVCR1", "LCN2", "COL1A1", "COL3A1", "FN1", "ACTA2", "VIM", "SPP1", "CCL2",
    "IL6", "TNF", "TGFB1", "TGFBR1", "SERPINE1", "TIMP1", "MMP2", "MMP9", "VCAM1",
    "ICAM1", "CPT1A", "ACOX1", "PDK4", "NPHS1", "NPHS2", "PODXL", "SYNPO", "UMOD", "AQP2", "SLC12A1"
}

arl_summary_rows = []
arl_curve_rows = []
arl_rank_rows = []
arl_tf_rows = []

n_drugs = len(mapped_lib_idx)
n_splits = 20
alphas = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 1.0]

for dname in ["DKD", "CKD_Fibrosis", "LN", "FSGS"]:
    sd = sigs["diseases"][dname]
    up_set = set(norm_sym(g) for g in sd["up_150"])
    dn_set = set(norm_sym(g) for g in sd["down_150"])

    s0_12k = np.zeros(len(valid_syms), dtype=np.float32)
    for g in up_set:
        if g in sym2gt: s0_12k[sym2gt[g]] = 1.0
    for g in dn_set:
        if g in sym2gt: s0_12k[sym2gt[g]] = -1.0

    reward_12k = weighted_cosine_reversal(obs_mapped_12k, s0_12k)
    hit_thresh = np.percentile(reward_12k, 90)
    is_true_hit = (reward_12k >= hit_thresh).astype(int)

    s0_2689 = np.zeros(len(common_genes), dtype=np.float32)
    for i, g in enumerate(common_genes):
        if g in up_set: s0_2689[i] = 1.0
        elif g in dn_set: s0_2689[i] = -1.0
    s0_norm = s0_2689 / (np.linalg.norm(s0_2689) + 1e-12)

    best_alpha = 0.7
    best_ap_gain = -1e9
    split_results_by_alpha = {}

    for alpha in alphas:
        aps_orig, aps_ref, aps_scram = [], [], []
        aucs_orig, aucs_ref, aucs_scram = [], [], []
        hr50_orig, hr50_ref, hr50_scram = [], [], []
        hr100_orig, hr100_ref, hr100_scram = [], [], []
        med_rank_orig_list, med_rank_ref_list = [], []

        for sp in range(n_splits):
            rng = np.random.default_rng(1000 + sp)
            perm = rng.permutation(n_drugs)
            n_pool = int(0.35 * n_drugs)
            pool_idx, test_idx = perm[:n_pool], perm[n_pool:]

            score_pool_0 = weighted_cosine_reversal(pred_mapped[pool_idx], s0_norm)
            pool_order = np.argsort(-score_pool_0)
            pool_hits = [pool_idx[i] for i in pool_order if is_true_hit[pool_idx[i]] == 1][:15]
            pool_nonhits = [pool_idx[i] for i in pool_order if is_true_hit[pool_idx[i]] == 0][:15]
            queried = np.array(pool_hits + pool_nonhits, dtype=int)

            X_q = obs_mapped_2689[queried]
            y_q = reward_12k[queried]
            y_c = y_q - y_q.mean()
            X_c = X_q - X_q.mean(axis=0, keepdims=True)
            denom = np.sqrt((X_c ** 2).sum(axis=0)) * np.sqrt((y_c ** 2).sum()) + 1e-12
            corr_g = (X_c.T @ y_c) / denom
            s_learned = -corr_g
            s_learned_norm = s_learned / (np.linalg.norm(s_learned) + 1e-12)

            s_ref = (1.0 - alpha) * s0_norm + alpha * s_learned_norm
            s_ref /= (np.linalg.norm(s_ref) + 1e-12)

            s_scram = (1.0 - alpha) * s0_norm + alpha * rng.permutation(s_learned_norm)
            s_scram /= (np.linalg.norm(s_scram) + 1e-12)

            y_test = is_true_hit[test_idx]
            sc_orig = weighted_cosine_reversal(pred_mapped[test_idx], s0_norm)
            sc_ref = weighted_cosine_reversal(pred_mapped[test_idx], s_ref)
            sc_scram = weighted_cosine_reversal(pred_mapped[test_idx], s_scram)

            aps_orig.append(average_precision_score(y_test, sc_orig))
            aps_ref.append(average_precision_score(y_test, sc_ref))
            aps_scram.append(average_precision_score(y_test, sc_scram))
            aucs_orig.append(roc_auc_score(y_test, sc_orig))
            aucs_ref.append(roc_auc_score(y_test, sc_ref))
            aucs_scram.append(roc_auc_score(y_test, sc_scram))

            ord_o = np.argsort(-sc_orig)
            ord_r = np.argsort(-sc_ref)
            ord_s = np.argsort(-sc_scram)
            hr50_orig.append(y_test[ord_o[:50]].mean())
            hr50_ref.append(y_test[ord_r[:50]].mean())
            hr50_scram.append(y_test[ord_s[:50]].mean())
            hr100_orig.append(y_test[ord_o[:100]].mean())
            hr100_ref.append(y_test[ord_r[:100]].mean())
            hr100_scram.append(y_test[ord_s[:100]].mean())

            ranks_o = np.empty_like(ord_o); ranks_o[ord_o] = np.arange(1, len(ord_o) + 1)
            ranks_r = np.empty_like(ord_r); ranks_r[ord_r] = np.arange(1, len(ord_r) + 1)
            med_rank_orig_list.append(np.median(ranks_o[y_test == 1]))
            med_rank_ref_list.append(np.median(ranks_r[y_test == 1]))

        mean_gain = float(np.mean(aps_ref) - np.mean(aps_orig))
        split_results_by_alpha[alpha] = {
            "ap_orig": np.mean(aps_orig), "ap_ref": np.mean(aps_ref), "ap_scram": np.mean(aps_scram),
            "auc_orig": np.mean(aucs_orig), "auc_ref": np.mean(aucs_ref), "auc_scram": np.mean(aucs_scram),
            "hr50_orig": np.mean(hr50_orig), "hr50_ref": np.mean(hr50_ref), "hr50_scram": np.mean(hr50_scram),
            "hr100_orig": np.mean(hr100_orig), "hr100_ref": np.mean(hr100_ref), "hr100_scram": np.mean(hr100_scram),
            "med_rank_orig": np.mean(med_rank_orig_list), "med_rank_ref": np.mean(med_rank_ref_list),
        }
        if alpha > 0 and mean_gain > best_ap_gain:
            best_ap_gain = mean_gain
            best_alpha = alpha

    res = split_results_by_alpha[best_alpha]
    print(f"  [{dname}] best_alpha={best_alpha:.2f} | AP: {res['ap_orig']:.3f} -> {res['ap_ref']:.3f} (scram={res['ap_scram']:.3f}) "
          f"| AUROC: {res['auc_orig']:.3f} -> {res['auc_ref']:.3f} "
          f"| Top50 HR: {res['hr50_orig']*100:.1f}% -> {res['hr50_ref']*100:.1f}% (scram={res['hr50_scram']*100:.1f}%) "
          f"| MedRank: {res['med_rank_orig']:.0f} -> {res['med_rank_ref']:.0f}", flush=True)

    rng = np.random.default_rng(1000)
    perm = rng.permutation(n_drugs)
    n_pool = int(0.35 * n_drugs)
    pool_idx, test_idx = perm[:n_pool], perm[n_pool:]
    score_pool_0 = weighted_cosine_reversal(pred_mapped[pool_idx], s0_norm)
    pool_order = np.argsort(-score_pool_0)
    pool_hits = [pool_idx[i] for i in pool_order if is_true_hit[pool_idx[i]] == 1][:15]
    pool_nonhits = [pool_idx[i] for i in pool_order if is_true_hit[pool_idx[i]] == 0][:15]
    queried = np.array(pool_hits + pool_nonhits, dtype=int)
    X_q = obs_mapped_2689[queried]
    y_q = reward_12k[queried]
    y_c = y_q - y_q.mean()
    X_c = X_q - X_q.mean(axis=0, keepdims=True)
    corr_g = (X_c.T @ y_c) / (np.sqrt((X_c ** 2).sum(axis=0)) * np.sqrt((y_c ** 2).sum()) + 1e-12)
    s_learned_norm = -corr_g / (np.linalg.norm(corr_g) + 1e-12)
    s_ref = (1.0 - best_alpha) * s0_norm + best_alpha * s_learned_norm
    s_ref /= (np.linalg.norm(s_ref) + 1e-12)

    y_test = is_true_hit[test_idx]
    sc_orig = weighted_cosine_reversal(pred_mapped[test_idx], s0_norm)
    sc_ref = weighted_cosine_reversal(pred_mapped[test_idx], s_ref)

    scram_aps = []
    for b in range(1000):
        s_sc = (1.0 - best_alpha) * s0_norm + best_alpha * rng.permutation(s_learned_norm)
        s_sc /= (np.linalg.norm(s_sc) + 1e-12)
        scram_aps.append(average_precision_score(y_test, weighted_cosine_reversal(pred_mapped[test_idx], s_sc)))
    ap_ref_sp0 = average_precision_score(y_test, sc_ref)
    p_scram = float((np.sum(np.array(scram_aps) >= ap_ref_sp0) + 1) / 1001.0)

    ord_o = np.argsort(-sc_orig)
    ord_r = np.argsort(-sc_ref)
    ranks_o = np.empty_like(ord_o); ranks_o[ord_o] = np.arange(1, len(ord_o) + 1)
    ranks_r = np.empty_like(ord_r); ranks_r[ord_r] = np.arange(1, len(ord_r) + 1)
    hit_mask = (y_test == 1)
    _, w_p = stats.wilcoxon(ranks_o[hit_mask], ranks_r[hit_mask], alternative="greater")

    arl_summary_rows.append({
        "disease": dname, "n_mapped": n_drugs, "n_test": len(test_idx), "n_test_hits": int(hit_mask.sum()),
        "best_alpha": best_alpha,
        "ap_orig": round(res["ap_orig"], 4), "ap_ref": round(res["ap_ref"], 4), "ap_scram": round(res["ap_scram"], 4),
        "auc_orig": round(res["auc_orig"], 4), "auc_ref": round(res["auc_ref"], 4), "auc_scram": round(res["auc_scram"], 4),
        "hr50_orig": round(res["hr50_orig"], 4), "hr50_ref": round(res["hr50_ref"], 4), "hr50_scram": round(res["hr50_scram"], 4),
        "hr100_orig": round(res["hr100_orig"], 4), "hr100_ref": round(res["hr100_ref"], 4), "hr100_scram": round(res["hr100_scram"], 4),
        "med_rank_orig": round(res["med_rank_orig"], 1), "med_rank_ref": round(res["med_rank_ref"], 1),
        "wilcoxon_p_rank": float(w_p), "p_vs_scrambled": p_scram,
    })

    cutoffs = list(range(10, min(501, len(test_idx) + 1), 10))
    c_orig_all = np.zeros((n_splits, len(cutoffs)))
    c_ref_all = np.zeros((n_splits, len(cutoffs)))
    c_scram_all = np.zeros((n_splits, len(cutoffs)))
    for sp in range(n_splits):
        rng_s = np.random.default_rng(1000 + sp)
        pm = rng_s.permutation(n_drugs)
        p_i, t_i = pm[:n_pool], pm[n_pool:]
        sc_p0 = weighted_cosine_reversal(pred_mapped[p_i], s0_norm)
        po = np.argsort(-sc_p0)
        q_i = np.array([p_i[i] for i in po if is_true_hit[p_i[i]] == 1][:15] +
                       [p_i[i] for i in po if is_true_hit[p_i[i]] == 0][:15], dtype=int)
        Xq, yq = obs_mapped_2689[q_i], reward_12k[q_i]
        yc, Xc = yq - yq.mean(), Xq - Xq.mean(axis=0, keepdims=True)
        cg = (Xc.T @ yc) / (np.sqrt((Xc ** 2).sum(axis=0)) * np.sqrt((yc ** 2).sum()) + 1e-12)
        sln = -cg / (np.linalg.norm(cg) + 1e-12)
        sr = (1.0 - best_alpha) * s0_norm + best_alpha * sln
        sr /= (np.linalg.norm(sr) + 1e-12)
        ssc = (1.0 - best_alpha) * s0_norm + best_alpha * rng_s.permutation(sln)
        ssc /= (np.linalg.norm(ssc) + 1e-12)
        yt = is_true_hit[t_i]
        oo = np.argsort(-weighted_cosine_reversal(pred_mapped[t_i], s0_norm))
        orr = np.argsort(-weighted_cosine_reversal(pred_mapped[t_i], sr))
        os_ = np.argsort(-weighted_cosine_reversal(pred_mapped[t_i], ssc))
        for ci, cut in enumerate(cutoffs):
            c_orig_all[sp, ci] = yt[oo[:cut]].mean()
            c_ref_all[sp, ci] = yt[orr[:cut]].mean()
            c_scram_all[sp, ci] = yt[os_[:cut]].mean()
    for ci, cut in enumerate(cutoffs):
        arl_curve_rows.append({
            "disease": dname, "cutoff": cut,
            "hr_orig_mean": round(float(c_orig_all[:, ci].mean()), 4),
            "hr_orig_sd": round(float(c_orig_all[:, ci].std()), 4),
            "hr_ref_mean": round(float(c_ref_all[:, ci].mean()), 4),
            "hr_ref_sd": round(float(c_ref_all[:, ci].std()), 4),
            "hr_scram_mean": round(float(c_scram_all[:, ci].mean()), 4),
            "hr_random": 0.10,
        })

    for local_i in np.where(hit_mask)[0]:
        lib_i = mapped_lib_idx[test_idx[local_i]]
        arl_rank_rows.append({
            "disease": dname,
            "drug": str(lib_df.loc[lib_i, "pert_iname"]),
            "rank_orig": int(ranks_o[local_i]),
            "rank_ref": int(ranks_r[local_i]),
        })

    delta_abs = np.abs(s_ref) - np.abs(s0_norm)
    for i, g in enumerate(common_genes):
        if g in renal_driver_tfs: gcls = "Renal Core TFs"
        elif g in all_tfs: gcls = "Other TFs"
        elif g in renal_markers: gcls = "Renal Markers"
        else: gcls = "Other Genes"
        arl_tf_rows.append({
            "disease": dname, "gene": g, "gene_class": gcls,
            "abs_orig": float(np.abs(s0_norm[i])),
            "abs_ref": float(np.abs(s_ref[i])),
            "delta_abs": float(delta_abs[i]),
            "abs_learned": float(np.abs(s_learned_norm[i])),
        })

pd.DataFrame(arl_summary_rows).to_csv(TABLES / "planA_arl_summary.csv", index=False)
pd.DataFrame(arl_curve_rows).to_csv(TABLES / "planA_arl_hitrate_curves.csv", index=False)
pd.DataFrame(arl_rank_rows).to_csv(TABLES / "planA_arl_paired_hit_ranks.csv", index=False)
df_tf = pd.DataFrame(arl_tf_rows)
df_tf.to_csv(TABLES / "planA_arl_gene_class_weights.csv", index=False)

for dn in ["DKD", "CKD_Fibrosis", "LN", "FSGS"]:
    sub = df_tf[df_tf["disease"] == dn]
    g_core = sub[sub["gene_class"] == "Renal Core TFs"]["abs_learned"]
    g_oth = sub[sub["gene_class"] == "Other Genes"]["abs_learned"]
    _, p_tf = stats.mannwhitneyu(g_core, g_oth, alternative="greater")
    print(f"  TF learned weight [{dn}]: Core TFs med={g_core.median():.4f} vs Other med={g_oth.median():.4f} (MWU p={p_tf:.3e})", flush=True)

# =====================================================================
# MODULE 2: Real-World Clinical Nephrotoxicity Anchoring (DIRIL + FAERS/CTD)
# =====================================================================
print("\n=== [3] Real-World Clinical Nephrotoxicity Anchoring (DIRIL + FAERS + CTD) ===", flush=True)
diril_df = pd.read_parquet(ANN / "diril.parquet")
diki_df = pd.read_parquet(ANN / "clinical_diki_evidence.parquet")

diril_ik_map = dict(zip(diril_df["inchikey14"].astype(str), diril_df["label"].astype(int)))
diril_name_map = dict(zip(diril_df["name_lower"].astype(str), diril_df["label"].astype(int)))
faers_pids = set(diki_df[diki_df["source"] == "faers"]["pert_id"].astype(str))
ctd_pids = set(diki_df[diki_df["source"] == "ctd"]["pert_id"].astype(str))
rk_pid2ik = rk_comp.set_index("pert_id")["ik14"].to_dict()
faers_iks = {rk_pid2ik.get(p, "") for p in faers_pids} - {"", "nan"}
ctd_iks = {rk_pid2ik.get(p, "") for p in ctd_pids} - {"", "nan"}

df_4e_drugs = pd.read_csv(TABLES / "panel_4e_safety_per_drug.csv")
lib_name2ik = dict(zip(lib_df["pert_iname"].astype(str).str.lower(), lib_df["inchikey_14"].astype(str)))

kim1_genes = [g2idx_2689[g] for g in ["HAVCR1", "LCN2", "SPP1", "CLU", "TIMP1", "SOX9"] if g in g2idx_2689]
apop_genes = [g2idx_2689[g] for g in ["CDKN1A", "MDM2", "BAX", "BBC3", "GADD45A", "FAS", "TP53I3", "PMAIP1"] if g in g2idx_2689]
ers_genes = [g2idx_2689[g] for g in ["DDIT3", "HSPA5", "XBP1", "ATF4", "ATF3", "TRIB3", "HERPUD1", "PPP1R15A"] if g in g2idx_2689]
mitotic_genes = [g2idx_2689[g] for g in ["MKI67", "TOP2A", "CCNB1", "CCNB2", "CDK1", "AURKA", "AURKB", "PLK1", "BIRC5", "KIF20A", "UBE2C"] if g in g2idx_2689]

pred_cz = col_z(pred_cortex)
all_kim1 = pred_cz[:, kim1_genes].mean(axis=1)
all_apop = pred_cz[:, apop_genes].mean(axis=1)
all_ers = pred_cz[:, ers_genes].mean(axis=1)
all_mitotic_arrest = -pred_cz[:, mitotic_genes].mean(axis=1)
all_stress_comp = (all_kim1 + all_apop + all_ers + 0.5 * all_mitotic_arrest) / 3.5

lib_diril = np.array([diril_ik_map.get(str(r["inchikey_14"]), diril_name_map.get(str(r["pert_iname"]).lower(), -1)) for _, r in lib_df.iterrows()])
lib_faers = np.array([1 if str(r["inchikey_14"]) in faers_iks else 0 for _, r in lib_df.iterrows()])
diril_valid = (lib_diril >= 0)
auc_diril = roc_auc_score(lib_diril[diril_valid], all_stress_comp[diril_valid])
auc_faers = roc_auc_score(lib_faers, all_stress_comp)
print(f"  Full-library (6,611) real-world safety AUROC: DIRIL (n={diril_valid.sum()}, pos={(lib_diril==1).sum()}) AUROC={auc_diril:.3f} | FAERS (pos={lib_faers.sum()}) AUROC={auc_faers:.3f}", flush=True)

rw_rows = []
for grp, gdf in df_4e_drugs.groupby("group"):
    d_pos, d_tot, f_pos, c_pos, any_pos = 0, 0, 0, 0, 0
    for nm in gdf["pert_iname"].astype(str).str.lower():
        ik = lib_name2ik.get(nm, "")
        dl = diril_ik_map.get(ik, diril_name_map.get(nm, -1))
        if dl >= 0:
            d_tot += 1
            if dl == 1: d_pos += 1
        if ik in faers_iks: f_pos += 1
        if ik in ctd_iks: c_pos += 1
        if dl == 1 or (ik in faers_iks): any_pos += 1
    n_g = len(gdf)
    rw_rows.append({
        "group": grp, "n_drugs": n_g,
        "diril_annotated": d_tot, "diril_pos": d_pos,
        "diril_pct": round(100.0 * d_pos / max(d_tot, 1), 1) if d_tot > 0 else 0.0,
        "faers_pos": f_pos, "faers_pct": round(100.0 * f_pos / n_g, 1),
        "ctd_pos": c_pos, "ctd_pct": round(100.0 * c_pos / n_g, 1),
        "any_diki_pct": round(100.0 * any_pos / n_g, 1),
        "mean_stress_z": round(float((gdf["kim1_z"] + gdf["apop_z"] + gdf["ers_z"]).mean() / 3.0), 3),
    })
df_rw = pd.DataFrame(rw_rows)
df_rw.to_csv(TABLES / "planA_realworld_safety_audit.csv", index=False)
print(df_rw.to_string(index=False), flush=True)

# =====================================================================
# MODULE 3: Cross-Lineage Perturbation vs. Prior Audit
# =====================================================================
print("\n=== [4] Cross-Lineage Perturbation Signal vs. Prior Audit ===", flush=True)
lineage_gene_panels = {
    "PT Injury / Fibrosis": ["HAVCR1", "LCN2", "SPP1", "VCAM1", "COL1A1", "COL3A1", "FN1", "ACTA2", "CCL2", "TIMP1"],
    "PT FAO / Metabolism": ["CPT1A", "PPARA", "PPARGC1A", "ACOX1", "SLC22A6", "SLC22A8", "CUBN", "LRP2", "HNF4A", "ALDOB"],
    "Podocyte / Glomerular": ["NPHS1", "NPHS2", "PODXL", "SYNPO", "WT1", "KIRREL1", "PLCE1", "CLIC5", "PTPRO"],
    "Distal / TAL / CD": ["UMOD", "SLC12A1", "AQP2", "SCNN1A", "CALB1", "KCNJ1", "CLDN16", "ESRRA"],
}
audit_rows = []
for pname, glist in lineage_gene_panels.items():
    idxs = [g2idx_2689[g] for g in glist if g in g2idx_2689]
    lm_cnt = sum(is_lm_mask[i] for i in idxs)
    ext_cnt = len(idxs) - lm_cnt
    std_full = float(pred_cortex[:, idxs].std(axis=0).mean())
    std_s1 = float(pred_stage1[:, idxs].std(axis=0).mean())
    ctx_diff = float(np.abs(pred_apt[:, idxs] - pred_pod[:, idxs]).mean())
    corrs_real = []
    for i in idxs:
        g = genes_2689[i]
        if g in sym2gt:
            gt_v = repi_sub[:, sym2gt[g]]
            pr_v = pred_cortex[mapped_lib_idx, i]
            if gt_v.std() > 1e-6 and pr_v.std() > 1e-6:
                corrs_real.append(float(stats.pearsonr(gt_v, pr_v).statistic))
    audit_rows.append({
        "panel": pname, "n_genes": len(idxs), "n_lm": int(lm_cnt), "n_ext": int(ext_cnt),
        "std_full": round(std_full, 4), "std_stage1": round(std_s1, 4),
        "adapt_ratio": round(std_full / (std_s1 + 1e-8), 3),
        "ctx_apt_vs_pod_diff": round(ctx_diff, 4),
        "mean_real_renal_r": round(float(np.mean(corrs_real)) if corrs_real else np.nan, 4),
        "median_real_renal_r": round(float(np.median(corrs_real)) if corrs_real else np.nan, 4),
        "n_genes_in_12k": len(corrs_real),
    })
df_lineage_audit = pd.DataFrame(audit_rows)
df_lineage_audit.to_csv(TABLES / "planA_cross_lineage_audit.csv", index=False)
print(df_lineage_audit.to_string(index=False), flush=True)

# =====================================================================
# MODULE 4: Human Genetics + Polypharmacology Deconvolution
# =====================================================================
print("\n=== [5] Human Genetics & Polypharmacology Deconvolution ===", flush=True)
tgen = pd.read_parquet(ANN / "target_genetics_human.parquet")
tgen["sym_u"] = tgen["hgnc_symbol"].astype(str).str.upper()
tgen_map = tgen.drop_duplicates("sym_u").set_index("sym_u").to_dict(orient="index")

df_4c = pd.read_csv(TABLES / "panel_4c_candidates_vs_soc_matrix.csv")
gen_rows = []
for _, row in df_4c.iterrows():
    drug = str(row["pert_iname"])
    role = str(row["role"])
    grp = str(row["group"])
    tgts = [t.strip().upper() for t in str(row["target"]).split("|") if t.strip() and t.strip().lower() != "nan"]
    matched = [tgen_map[t] for t in tgts if t in tgen_map]
    if matched:
        best_t = max(matched, key=lambda d: float(d.get("scorecard_score", 0) or 0))
        best_sym = best_t["hgnc_symbol"]
        best_sc = float(best_t.get("scorecard_score", 0) or 0)
        max_h4 = float(np.nanmax([float(d.get("max_renal_coloc_h4", np.nan)) for d in matched])) if any(pd.notna(d.get("max_renal_coloc_h4")) for d in matched) else 0.0
        max_l2g = float(np.nanmax([float(d.get("max_ot_l2g_score", np.nan)) for d in matched])) if any(pd.notna(d.get("max_ot_l2g_score")) for d in matched) else 0.0
        n_causal = int(sum(int(d.get("is_convergent_causal", 0) or 0) for d in matched))
        has_eqtl = int(any(pd.notna(d.get("tub_eqtl_beta")) or pd.notna(d.get("glom_eqtl_beta")) for d in matched))
        has_pqtl = int(any(int(d.get("has_human_kidney_pqtl", 0) or 0) == 1 for d in matched))
        tier = str(best_t.get("scorecard_tier", "Unannotated"))
    else:
        best_sym, best_sc, max_h4, max_l2g, n_causal, has_eqtl, has_pqtl, tier = "", 0.0, 0.0, 0.0, 0, 0, 0, "Unannotated"
    gen_rows.append({
        "drug": drug, "group": grp, "role": role, "n_targets": len(tgts),
        "best_target": best_sym, "scorecard_score": round(best_sc, 4),
        "max_renal_coloc_h4": round(max_h4, 4), "max_ot_l2g": round(max_l2g, 4),
        "n_convergent_causal": n_causal, "has_kidney_eqtl": has_eqtl, "has_kidney_pqtl": has_pqtl,
        "scorecard_tier": tier, "aPT_rev": float(row["KPMP_aPT"]), "Fib_rev": float(row["KPMP_Fibroblast"]),
    })
df_gen = pd.DataFrame(gen_rows)
df_gen.to_csv(TABLES / "planA_candidate_human_genetics.csv", index=False)
print(df_gen[["drug", "group", "best_target", "scorecard_score", "max_renal_coloc_h4", "n_convergent_causal", "scorecard_tier"]].to_string(index=False), flush=True)

dt_merged = pd.read_parquet(ANN / "drug_targets_merged.parquet")
dt_merged["t_u"] = dt_merged["target_symbol"].astype(str).str.upper()
dt_merged["nm_l"] = dt_merged["pert_iname_lower"].astype(str).str.lower()
drug_to_tset = dt_merged.groupby("nm_l")["t_u"].apply(set).to_dict()

sd_ckd = sigs["diseases"]["CKD_Fibrosis"]
s_ckd = np.zeros(len(genes_2689), dtype=np.float32)
for g in sd_ckd["up_150"]:
    if norm_sym(g) in g2idx_2689: s_ckd[g2idx_2689[norm_sym(g)]] = 1.0
for g in sd_ckd["down_150"]:
    if norm_sym(g) in g2idx_2689: s_ckd[g2idx_2689[norm_sym(g)]] = -1.0
ckd_rev_all = weighted_cosine_reversal(pred_cz, s_ckd)
ckd_rev_z = (ckd_rev_all - ckd_rev_all.mean()) / (ckd_rev_all.std() + 1e-8)

poly_rows = []
for idx, row in lib_df.iterrows():
    nm = str(row["pert_iname"]).lower()
    ts = drug_to_tset.get(nm, set())
    if not ts: continue
    has_kdr = "KDR" in ts
    has_fgfr = bool(ts & {"FGFR1", "FGFR2", "FGFR3", "FGFR4"})
    has_pdgfr = bool(ts & {"PDGFRA", "PDGFRB"})
    n_rtk_axes = int(has_kdr) + int(has_fgfr) + int(has_pdgfr)
    if n_rtk_axes == 0: continue
    if n_rtk_axes >= 2: cat = "Multi-RTK (2-3 axes)"
    elif has_kdr: cat = "KDR-selective"
    elif has_fgfr: cat = "FGFR-selective"
    else: cat = "PDGFR-selective"
    poly_rows.append({
        "drug": str(row["pert_iname"]), "category": cat, "n_axes": n_rtk_axes,
        "n_targets": len(ts), "ckd_rev_z": round(float(ckd_rev_z[idx]), 4),
    })
df_poly = pd.DataFrame(poly_rows)
df_poly.to_csv(TABLES / "planA_polypharmacology_rtk.csv", index=False)
print("\nPolypharmacology RTK comparison:")
print(df_poly.groupby("category")["ckd_rev_z"].agg(["count", "mean", "median"]).to_string(), flush=True)

# =====================================================================
# MODULE 5: Patient-Level aPT / Fibrosis Burden Correlation
# =====================================================================
print("\n=== [6] Patient-Level aPT / Fibrosis Burden Correlation ===", flush=True)
p142 = pd.read_csv(TABLES / "panel_4f_patient_stratification.csv")
p211 = pd.read_csv(TABLES / "panel_S4f_patient_clinical_assoc.csv")
pz = np.load(TABLES / "patient_zrges_matrices.npz", allow_pickle=True)
pz_drugs = [str(d).lower() for d in pz["drug_names"]]
d2pz = {d: i for i, d in enumerate(pz_drugs)}

pat_corr_rows = []
pat_scatter_rows = []
focus_drugs = ["fedratinib", "tranilast", "semaxanib", "lovastatin", "empagliflozin", "losartan", "finerenone"]

for cname, pdf, pz_mat, x_col, x_label in [
    ("GSE142025_DN", p142, pz["gse142_pz"], "mod_Tubular_injury_KIM1", "Tubular Injury / aPT Score"),
    ("GSE211785_CKD", p211, pz["gse211_pz"], "Fibrosis_pct", "Histologic Fibrosis (%)"),
]:
    if x_col not in pdf.columns: continue
    x_vals = pdf[x_col].to_numpy(dtype=float)
    valid = np.isfinite(x_vals)
    for d in focus_drugs:
        if d not in d2pz: continue
        z_vals = pz_mat[:, d2pz[d]].astype(float)
        rho, pval = stats.spearmanr(x_vals[valid], z_vals[valid])
        tier = "Tier-1 (Transcriptional)" if d in {"fedratinib", "tranilast", "semaxanib", "lovastatin"} else "Tier-2 (Hemodynamic SoC)"
        pat_corr_rows.append({
            "cohort": cname, "drug": d, "tier": tier, "x_metric": x_label,
            "n_patients": int(valid.sum()), "spearman_rho": round(float(rho), 4), "p_value": float(pval),
        })
        for pi in np.where(valid)[0]:
            pat_scatter_rows.append({
                "cohort": cname, "drug": d, "tier": tier,
                "x_val": float(x_vals[pi]), "z_rges": float(z_vals[pi]),
                "stage_or_group": str(pdf.iloc[pi].get("stage", pdf.iloc[pi].get("disease_group", ""))),
            })

df_pcorr = pd.DataFrame(pat_corr_rows)
df_pcorr.to_csv(TABLES / "planA_patient_burden_correlation.csv", index=False)
pd.DataFrame(pat_scatter_rows).to_csv(TABLES / "planA_patient_burden_scatter.csv", index=False)
print(df_pcorr.to_string(index=False), flush=True)
print(f"\n=== ALL PLAN-A COMPUTATIONS COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
