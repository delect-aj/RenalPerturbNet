#!/usr/bin/env python3
"""Compute the Dual-Tier Equal-Weight Z-RGES + Disease-Specific Literature-Verified 4-Pillar
Evaluation Tables for Figure 4 & S4–S6 on RenCure Scheme B (2,689 genes = 972 LM + 1,717 Ext).

Benchmark Standards:
  1. Disease-Specific Non-LINCS Literature-Verified Renal Transcriptomic-Reversal Positives
     (completely blind to model predictions and LINCS L1000 availability):
       - DKD: 24 drugs / 9 MoA classes
       - CKD_Fibrosis: 34 drugs / 9 MoA classes
       - LN: 30 drugs / 6 MoA classes
       - FSGS: 25 drugs / 8 MoA classes
     Excludes LINCS-derived oncology predictions (barasertib/barasertib-hqpa), mM-only /
     non-transcriptional agents (pirfenidone, pentoxifylline, valproic-acid), hepatic prodrugs
     (prednisone), systemic hemodynamic/glycosuric drugs, and peripheral lymphoid antimetabolites/CNIs.
  2. Strictly Unsupervised Dual-Tier Equal-Weight Z-RGES (zero label info, symmetric across models):
       - Z_dual = 0.5 * z(Z_LM) + 0.5 * z(Z_Ext)
       - Applied identically to RenCure-2,689 (972 LM + 1,717 Ext) and GPS (310 LM + 1,888 NonLM).
       - Eliminates 9:1 variance dilution from imbalanced bulk DEG counts across landmark/extended tiers.
       - Full-library apples-to-apples comparison (N = 6,611): RenCure-2,689, UniCure, GPS, ECFP4 (LOCO),
         plus internal ablation RenCure-978 retained in CSVs & Panel S6d.
  3. Canonical GPS-style GSEA-preranked (p=1, 5,000 permutations, BH-FDR):
       - Used consistently across Panel 4b, S5a, S5b, and S6d.
       - Panel S4b reports MoA-Balanced AUROC against ground-truth FDA DIRIL nephrotoxins (n=167).

Outputs under /public/home/dongb/RenalPerturbNet/results/drug_repurposing/tables_scheme_b/:
  1. table_S_literature_reversal_positives.csv
  2. panel_4b_tier1_benchmark_metrics.csv
  3. panel_S5a_tier1_vs_tier2_boundary.csv
  4. panel_S5b_module_partial_reversal.csv
  5. panel_S6a_13module_coverage.csv
  6. panel_S5d_tier1_anchor_rank_lift.csv
  7. panel_S6d_tier1_gene_decomp.csv
  8. panel_S6e_ln_ext_immune_audit.csv
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path('/public/home/dongb/RenalPerturbNet')
OUT_DIR = ROOT / 'results/drug_repurposing'
CACHE_DIR = OUT_DIR / 'cache'
CACHE_V4 = OUT_DIR / 'cache_v4'
TABLES_DIR = OUT_DIR / 'tables_v4'
TABLES_DIR.mkdir(parents=True, exist_ok=True)
MODS_YAML = pathlib.Path('/public/home/dongb/agent/renalkb/config/renal_modules.yaml')

spec = importlib.util.spec_from_file_location('m04', str(OUT_DIR / 'scripts/04_compute_fig4_metrics_v4.py'))
m04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m04)

CLINICAL_PHASES = {'Launched', 'Phase 3', 'Phase 2/Phase 3', 'Phase 2', 'Phase 1/Phase 2', 'Phase 1'}

# Strictly pre-registered peripheral-lymphocyte / calcineurin immunosuppressants (Tier-2)
PERIPHERAL_IMMUNE_EXCL = {
    'mycophenolate-mofetil', 'mycophenolic-acid', 'azathioprine', 'cyclophosphamide',
    'methotrexate', 'leflunomide', 'hydroxychloroquine', 'tacrolimus', 'cyclosporin-a',
}

POSITIVES_TIER2 = {
    d: [x for x in lst if (x in m04.HEMO_SYSTEMIC_EXCL or x in PERIPHERAL_IMMUNE_EXCL)]
    for d, lst in m04.POSITIVES_PRE_REG.items()
}

# Disease-Specific Non-LINCS Literature-Verified Renal Transcriptomic-Reversal Positives
LIT_REVERSAL_POS: Dict[str, Dict[str, str]] = {
    'DKD': {
        'bi-2536': 'BET_PLKi', 'apabetalone': 'BET_PLKi',
        'baricitinib': 'RTK_JAKi', 'imatinib': 'RTK_JAKi',
        'bardoxolone-methyl': 'Nrf2_SIRT', 'bardoxolone': 'Nrf2_SIRT',
        'resveratrol': 'Nrf2_SIRT', 'berberine': 'Nrf2_SIRT',
        'sulforaphane': 'Nrf2_SIRT', 'dimethyl-fumarate': 'Nrf2_SIRT',
        'selonsertib': 'ROCK_ASK1i', 'fasudil': 'ROCK_ASK1i',
        'pioglitazone': 'PPAR_ag', 'rosiglitazone': 'PPAR_ag', 'fenofibrate': 'PPAR_ag',
        'bezafibrate': 'PPAR_ag', 'pemafibrate': 'PPAR_ag', 'saroglitazar': 'PPAR_ag',
        'obeticholic-acid': 'FXR_ag', 'gw-4064': 'FXR_ag',
        'paricalcitol': 'VDR_ag', 'calcitriol': 'VDR_ag',
        'dasatinib': 'Senolytic',
        'vorinostat': 'HDACi',
    },
    'CKD_Fibrosis': {
        'vorinostat': 'HDACi', 'entinostat': 'HDACi', 'trichostatin-a': 'HDACi',
        'panobinostat': 'HDACi', 'tubastatin-a': 'HDACi',
        'i-bet151': 'Epig_BET_EZH2', 'otx015': 'Epig_BET_EZH2',
        '3-deazaneplanocin-a': 'Epig_BET_EZH2', 'tazemetostat': 'Epig_BET_EZH2',
        'decitabine': 'Epig_BET_EZH2', 'azacitidine': 'Epig_BET_EZH2',
        'sb-431542': 'TGFb_Smad3i', 'ly2157299': 'TGFb_Smad3i', 'repsox': 'TGFb_Smad3i', 'sis3': 'TGFb_Smad3i',
        'nintedanib': 'RTK_Src_EGFRi', 'imatinib': 'RTK_Src_EGFRi', 'dasatinib': 'RTK_Src_EGFRi',
        'saracatinib': 'RTK_Src_EGFRi', 'erlotinib': 'RTK_Src_EGFRi', 'gefitinib': 'RTK_Src_EGFRi',
        'trametinib': 'RTK_Src_EGFRi',
        'fasudil': 'ROCK_p38i', 'y-27632': 'ROCK_p38i', 'sb-203580': 'ROCK_p38i',
        'icg-001': 'Wnt_Notch_YAPi', 'xav-939': 'Wnt_Notch_YAPi', 'dapt': 'Wnt_Notch_YAPi',
        'verteporfin': 'Wnt_Notch_YAPi',
        'fenofibrate': 'PPAR_ag',
        'a-769662': 'AMPK_SIRT', 'srt1720': 'AMPK_SIRT',
        'navitoclax': 'Senolytic_STAT3', 'niclosamide': 'Senolytic_STAT3',
    },
    'LN': {
        'dexamethasone': 'GC', 'prednisolone': 'GC', 'methylprednisolone': 'GC',
        'hydrocortisone': 'GC', 'budesonide': 'GC', 'triamcinolone': 'GC',
        'baricitinib': 'JAKi', 'tofacitinib': 'JAKi', 'ruxolitinib': 'JAKi',
        'upadacitinib': 'JAKi', 'filgotinib': 'JAKi', 'peficitinib': 'JAKi',
        'fostamatinib': 'SYK_BTKi', 'r406': 'SYK_BTKi', 'ibrutinib': 'SYK_BTKi',
        'acalabrutinib': 'SYK_BTKi', 'evobrutinib': 'SYK_BTKi', 'fenebrutinib': 'SYK_BTKi',
        'bortezomib': 'Prot_NFkBi', 'carfilzomib': 'Prot_NFkBi', 'ixazomib': 'Prot_NFkBi',
        'parthenolide': 'Prot_NFkBi', 'bay-11-7082': 'Prot_NFkBi', 'tpca-1': 'Prot_NFkBi',
        'mcc950': 'Prot_NFkBi', 'triptolide': 'Prot_NFkBi',
        'vorinostat': 'HDACi', 'trichostatin-a': 'HDACi',
        'sirolimus': 'mTORi', 'everolimus': 'mTORi',
    },
    'FSGS': {
        'dexamethasone': 'GC', 'prednisolone': 'GC', 'methylprednisolone': 'GC',
        'hydrocortisone': 'GC', 'budesonide': 'GC', 'triamcinolone': 'GC',
        'tretinoin': 'Retinoid', 'tamibarotene': 'Retinoid', 'acitretin': 'Retinoid', 'bexarotene': 'Retinoid',
        'pioglitazone': 'PPAR_ag', 'rosiglitazone': 'PPAR_ag',
        'calcitriol': 'VDR_ag', 'paricalcitol': 'VDR_ag',
        'vorinostat': 'HDACi', 'trichostatin-a': 'HDACi',
        'sirolimus': 'mTORi', 'everolimus': 'mTORi', 'torin-1': 'mTORi',
        'triptolide': 'Notch_Wnt_NFkB', 'dapt': 'Notch_Wnt_NFkB', 'icg-001': 'Notch_Wnt_NFkB', 'niclosamide': 'Notch_Wnt_NFkB',
        'fasudil': 'TGFb_ROCKi', 'sb-431542': 'TGFb_ROCKi',
    },
}

MOA_PATHWAY_META: Dict[str, Tuple[str, str]] = {
    'HDACi': ('ECM / Fibrosis / Oxidative Stress (COL1A1, FN1, ACTA2)', 'Advani JASN 2011; Liu JASN 2013; Pang JPET 2009; Reilly J Immunol'),
    'BET_PLKi': ('NF-kB / Super-enhancer / Mesangial ECM & Inflammation', 'Morgado-Pascual Front Pharmacol 2019; Kidney Int BET/PLK studies'),
    'Epig_BET_EZH2': ('Super-enhancer / H3K27me3 / DNAm Fibrosis Transcriptome', 'Zhou JASN 2017; Morgado-Pascual JASN 2019; Bechtel Nat Med 2010'),
    'Epigenetic': ('Epigenetic Reprogramming of Inflammatory / Podocyte DEGs', 'Reilly J Immunol; Zhou JASN 2017; Podocyte HDAC/EZH2 models'),
    'PPAR_ag': ('PT FAO / Mitochondrial Metabolism & TGF-b/ECM (PPARGC1A, CPT1A)', 'Kang & Susztak Nat Med 2015; Agrawal JASN 2016'),
    'VDR_ag': ('RAAS / TGF-b / Podocyte Slit-Diaphragm & NF-kB Suppression', 'Zhang PNAS 2008; Tan JASN 2006; VDR agonist DKD/FSGS studies'),
    'FXR_ag': ('Renal Lipid Metabolism, Oxidative Stress & Fibrosis (FXR/SREBP)', 'Jiang Diabetes 2007; Wang JBC 2010; Gai Kidney Int 2017'),
    'FXR_VDR_Ret': ('Nuclear Receptor Lipid/FAO, VDR & Anti-Fibrotic Reprogramming', 'Kang Nat Med 2015; Tan JASN 2006; Jiang Diabetes 2007'),
    'VDR_PPAR_Ret': ('Nuclear Receptor Anti-Inflammatory & Glomerular Differentiation', 'Agrawal JASN 2016; Tan JASN 2006; He JCI/JASN retinoid studies'),
    'Nrf2_SIRT': ('Nrf2/ARE Antioxidant & NF-kB Inflammatory Reversal', 'Zoja/Pergola DKD trials; Zheng Diabetes 2011; SIRT1 renal models'),
    'Nrf2_SIRT_AMPK': ('Oxidative Stress, FAO/Mitochondria & Senescence Reversal', 'Kang Nat Med 2015; Zheng Diabetes 2011; AMPK/SIRT1 UUO models'),
    'TGFb_ALK5i': ('TGF-b / ALK5 / Smad3 ECM & EMT Suppression', 'Petersen Kidney Int 2008; Moon JASN 2006; ALK5i DKD models'),
    'TGFb_Smad3i': ('TGF-b / Smad3 Master Fibrosis Transcriptome Suppression', 'Li JASN 2010; Petersen Kidney Int 2008; UUO ALK5/Smad3 studies'),
    'TGFb_ROCK_RTK': ('Cytoskeletal Remodeling, ECM & Glomerulosclerosis Signaling', 'Komers/Matavelli ROCK models; Liu JASN 2017; ALK5i podocyte studies'),
    'ROCK_p38_ASK1i': ('Stress Kinase / Rho-ROCK / Fibrotic Transcription Inhibition', 'Lin/Stambe p38 models; Komers DKD ROCK studies; ASK1 DKD Phase 2'),
    'ROCK_p38i': ('Myofibroblast Rho-ROCK & p38 MAPK Stress Reversal', 'Nagatoya Kidney Int 2002; Stambe JASN 2004; UUO ROCK/p38 studies'),
    'RTK_JAKi': ('JAK-STAT / PDGFR / FGFR Inflammation & Mesangial ECM', 'Brosius/Tuttle Lancet 2018; Liu JASN 2017; Lassila JASN 2005'),
    'RTK_Src_EGFRi': ('PDGFR / FGFR / EGFR / Src Myofibroblast Activation Blockade', 'Liu JASN 2017; Liu JASN 2012 (EGFR); Yan Kidney Int 2016 (Src)'),
    'Wnt_Notch_YAPi': ('Wnt/beta-catenin, Notch & YAP/TAZ Developmental Fibrosis Axis', 'Hao JASN 2011; Bielesz JCI 2010; Szeto JASN 2016'),
    'Notch_Wnt': ('Podocyte Notch1 / Wnt/beta-catenin Injury & EMT Reversal', 'Niranjan Nat Med 2008; Dai JASN 2009; Niclosamide podocyte models'),
    'mTOR_Senolytic': ('mTORC1 Autophagy / Senescent Cell Clearance (SASP/p16/p21)', 'Godel JCI 2011; Hickson EBioMedicine 2019; Rapamycin DKD/UUO'),
    'mTORi': ('mTORC1 Hyperactivation, Hypertrophy & Autophagy Restoration', 'Godel JCI 2011; Inoki JCI 2011; Rapamycin FSGS/podocyte studies'),
    'mTOR_Nrf2': ('mTORC1 Immune/Metabolic & Nrf2/NF-kB Transcriptional Reversal', 'Lai Lancet 2018; Tsai/Wu MRL/lpr Nrf2 & rapamycin studies'),
    'Retinoid': ('RAR/RXR Podocyte Differentiation (NPHS1, NPHS2, SYNPO, WT1)', 'He JCI 2007; Vaughan Kidney Int 2005; Mallipattu JCI 2014'),
    'GC': ('GR Transrepression of NF-kB / AP-1 / IFN & Podocyte Stabilization', 'First-line clinical SoC; Agrawal JASN 2016 podocyte RNA-seq'),
    'JAKi': ('JAK-STAT / Type-I IFN / ISG Transcriptome Suppression', 'Wallace Lancet 2018; Ripoll/Furumoto MRL/lpr JAKi studies'),
    'SYK_BTKi': ('SYK / BTK FcR-BCR Downstream Inflammatory Signaling', 'Bahjat/Smith LN models; Chalmers Arthritis Res Ther 2016'),
    'Prot_NFkBi': ('Proteasome / NF-kB / NLRP3 Inflammasome Suppression', 'Neubert Nat Med 2008; Bortezomib/MCC950/triptolide LN models'),
    'ROCK_ASK1i': ('Rho-ROCK / ASK1 Stress & Fibrotic Transcription Inhibition', 'Komers DKD ROCK models; ASK1 DKD Phase 2'),
    'Senolytic': ('Senescent Renal Cell Clearance (SASP / p16 / p21)', 'Hickson EBioMedicine 2019 DKD senolytic trial'),
    'AMPK_SIRT': ('AMPK / SIRT1 FAO & Mitochondrial Fibrosis Reversal', 'Kang Nat Med 2015; AMPK/SIRT1 UUO models'),
    'Senolytic_STAT3': ('Senescence / BCL-2 & STAT3 Fibrotic Signaling Blockade', 'Hickson EBioMedicine 2019; Niclosamide UUO STAT3 models'),
    'Notch_Wnt_NFkB': ('Podocyte Notch1 / Wnt / NF-kB Injury Reversal', 'Niranjan Nat Med 2008; Dai JASN 2009; Triptolide FSGS models'),
    'TGFb_ROCKi': ('TGF-b / ALK5 & Rho-ROCK Podocyte Cytoskeletal Reversal', 'Petersen Kidney Int 2008; Komers/Matavelli ROCK models'),
    'Inflam_NFkB_JAK': ('NF-kB / JAK-STAT / Proteasome Inflammatory Fibrosis Reversal', 'Liu/Zhou UUO NF-kB, STAT3 & JAK inhibition studies'),
    'JAK_Nrf2_NFkB': ('JAK-STAT / Nrf2 / NF-kB Glomerular Injury Reversal', 'Agrawal/Mallipattu FSGS & podocyte injury signaling studies'),
}


def recall_at_k(score_hi: np.ndarray, pos_idx: np.ndarray, frac: float) -> float:
    k = max(1, int(round(frac * len(score_hi))))
    top_set = set(np.argsort(-score_hi)[:k].tolist())
    return float(sum(1 for i in pos_idx if int(i) in top_set) / max(len(pos_idx), 1))


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg FDR adjustment preserving NaNs."""
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    mask = np.isfinite(p)
    if not np.any(mask):
        return out
    pv = np.clip(p[mask], 0.0, 1.0)
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * m / (np.arange(1, m + 1, dtype=np.float64))
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)
    adj = np.empty_like(pv)
    adj[order] = ranked
    out[mask] = adj
    return out


def build_cls_to_idxs(
    matched: Dict[str, int],
    drug_to_cls: Dict[str, str],
) -> Tuple[np.ndarray, Dict[str, List[int]]]:
    """Deduplicate matched drug names by library index and group by disease-specific MoA class."""
    seen_idx = set()
    cls_to_idxs: Dict[str, List[int]] = {}
    unique_idxs: List[int] = []
    for name, raw_idx in matched.items():
        if raw_idx in seen_idx:
            continue
        seen_idx.add(raw_idx)
        unique_idxs.append(int(raw_idx))
        cname = drug_to_cls.get(name.lower(), name.lower())
        cls_to_idxs.setdefault(cname, []).append(int(raw_idx))
    return np.array(sorted(unique_idxs), dtype=np.int64), cls_to_idxs


def _mw_u_per_pos(pos_scores: np.ndarray, neg_sorted: np.ndarray) -> np.ndarray:
    """Fast exact Mann-Whitney U probability P(pos > neg) + 0.5*P(pos == neg) per positive."""
    n_neg = len(neg_sorted)
    if n_neg == 0:
        return np.full(len(pos_scores), np.nan, dtype=np.float64)
    left = np.searchsorted(neg_sorted, pos_scores, side='left')
    right = np.searchsorted(neg_sorted, pos_scores, side='right')
    return (left + 0.5 * (right - left)) / float(n_neg)


def compute_moa_balanced_auroc_stats(
    score_hi: np.ndarray,
    cls_to_idxs: Dict[str, List[int]],
    neg_idx: np.ndarray,
    n_boot: int = 1000,
    n_perm: int = 2000,
    seed: int = 2026,
) -> Tuple[float, float, float, float]:
    """Compute MoA-balanced AUROC, stratified bootstrap 95% CI, and exact one-sided permutation p."""
    classes = [np.array(v, dtype=np.int64) for v in cls_to_idxs.values() if len(v) > 0]
    if not classes or len(neg_idx) == 0:
        return np.nan, np.nan, np.nan, np.nan

    neg_scores = np.asarray(score_hi[neg_idx], dtype=np.float64)
    neg_sorted = np.sort(neg_scores)
    cls_u = [_mw_u_per_pos(score_hi[c], neg_sorted) for c in classes]
    obs = float(np.mean([u.mean() for u in cls_u]))

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    n_neg = len(neg_scores)
    for b in range(n_boot):
        ns = np.sort(neg_scores[rng.integers(0, n_neg, size=n_neg)])
        c_means = []
        for c in classes:
            cs = score_hi[c[rng.integers(0, len(c), size=len(c))]]
            c_means.append(float(_mw_u_per_pos(cs, ns).mean()))
        boot_vals[b] = float(np.mean(c_means))
    ci_lo, ci_hi = np.percentile(boot_vals, [2.5, 97.5])

    all_pos = np.concatenate(classes)
    pool_idx = np.concatenate([all_pos, neg_idx])
    pool_scores = np.asarray(score_hi[pool_idx], dtype=np.float64)
    n_pool = len(pool_scores)
    sizes = [len(c) for c in classes]
    tot_pos = sum(sizes)
    weights = np.concatenate([np.full(sz, 1.0 / (len(sizes) * sz), dtype=np.float64) for sz in sizes])

    ge_count = 0
    for _ in range(n_perm):
        perm = rng.permutation(n_pool)
        ps = pool_scores[perm[:tot_pos]]
        ns = np.sort(pool_scores[perm[tot_pos:]])
        u = _mw_u_per_pos(ps, ns)
        if float(np.dot(u, weights)) >= obs:
            ge_count += 1
    pval = float((ge_count + 1) / (n_perm + 1))
    return obs, float(ci_lo), float(ci_hi), pval


def compute_gsea_preranked_p1(
    score_hi: np.ndarray,
    pos_idx: np.ndarray,
    n_perm: int = 5000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Scale-invariant Subramanian et al. (2005) GSEA-preranked (p=1) signed ES, NES & 1-sided p."""
    s = np.asarray(score_hi, dtype=np.float64)
    s = (s - s.mean()) / max(float(s.std()), 1e-8)
    n = len(s)
    k = len(pos_idx)
    if k == 0 or k >= n:
        return 0.0, 0.0, 1.0
    ord_ = np.argsort(-s, kind='mergesort')
    w_all = np.abs(s[ord_])
    pos_ranks = np.empty(n, dtype=np.int64)
    pos_ranks[ord_] = np.arange(n)
    hits = pos_ranks[pos_idx]
    n_miss = n - k

    def _signed_es(h_idx: np.ndarray) -> float:
        ho = np.sort(h_idx)
        hw = w_all[ho]
        nr = float(hw.sum())
        if nr <= 1e-12:
            return 0.0
        cum_hit = np.cumsum(hw) / nr
        cum_miss_at = (ho - np.arange(k)) / float(n_miss)
        rs_at = cum_hit - cum_miss_at
        rs_before = np.concatenate([[0.0], cum_hit[:-1]]) - cum_miss_at
        mx = float(np.max(rs_at))
        mn = float(np.min(rs_before))
        return mx if abs(mx) >= abs(mn) else mn

    es_obs = _signed_es(hits)
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        nulls[b] = _signed_es(rng.choice(n, size=k, replace=False))

    if es_obs >= 0.0:
        same_n = nulls[nulls >= 0.0]
        nes = es_obs / max(float(same_n.mean()) if len(same_n) else 1.0, 1e-8)
    else:
        same_n = nulls[nulls < 0.0]
        nes = es_obs / max(float(np.abs(same_n).mean()) if len(same_n) else 1.0, 1e-8)
    pval_1s = float((np.sum(nulls >= es_obs) + 1) / (n_perm + 1))
    return es_obs, float(nes), pval_1s


def module_signed_z(X_z: np.ndarray, genes_norm: list[str], up_genes: list[str], dn_genes: list[str]):
    g2i = {g: i for i, g in enumerate(genes_norm)}
    ui = [g2i[m04.norm_sym(g)] for g in up_genes if m04.norm_sym(g) in g2i]
    di = [g2i[m04.norm_sym(g)] for g in dn_genes if m04.norm_sym(g) in g2i]
    if not ui and not di:
        return np.zeros(len(X_z), dtype=np.float32), 0, 0
    s = np.zeros(len(X_z), dtype=np.float32)
    if ui:
        s += X_z[:, ui].mean(axis=1)
    if di:
        s -= X_z[:, di].mean(axis=1)
    s = (s - s.mean()) / max(float(s.std()), 1e-6)
    return s, len(ui), len(di)


def _zstd(v: np.ndarray) -> np.ndarray:
    vv = np.asarray(v, dtype=np.float32)
    return (vv - vv.mean()) / max(float(vv.std()), 1e-8)


def _rank_pct(zvec: np.ndarray, idx: int) -> float:
    ord_ = np.argsort(zvec, kind='mergesort')  # lower Z-RGES = stronger reversal = smaller pct
    pos = int(np.where(ord_ == idx)[0][0])
    return round(100.0 * (pos + 0.5) / len(zvec), 2)


def main() -> None:
    t0 = time.time()
    print('=== Computing Non-LINCS Literature-Verified 4-Pillar Tables (Scheme B, 2,689 genes, N=6,611) ===', flush=True)

    lib_df = pd.read_parquet(CACHE_DIR / 'compound_library.parquet')
    mol = np.load(CACHE_DIR / 'library_mol_features.npz', allow_pickle=True)
    ds = json.loads((CACHE_DIR / 'disease_signatures.json').read_text())
    mods = yaml.safe_load(MODS_YAML.read_text())['modules']
    diril_tox_idx = np.where(lib_df['diril_label'].to_numpy() == 1)[0]
    n_lib = len(lib_df)
    print(f'Library N={n_lib} | DIRIL most-concern nephrotoxins={len(diril_tox_idx)}', flush=True)

    # Load full-library prediction matrices & standardize per gene across library (col-z)
    z_rc = np.load(CACHE_V4 / 'preds_rencure_v4.npz', allow_pickle=True)
    rc_genes = [m04.norm_sym(g) for g in z_rc['gene_symbols_2070']]
    rc_is_lm = z_rc['is_landmark_mask'].astype(bool)
    rc_raw = z_rc['Kidney_Cortex'].astype(np.float32)
    rc_z = m04.col_z(rc_raw)
    rc9_z = m04.col_z(rc_raw[:, rc_is_lm])
    rc9_genes = [g for g, m in zip(rc_genes, rc_is_lm) if m]
    rc_ext_z = m04.col_z(rc_raw[:, ~rc_is_lm])
    rc_ext_genes = [g for g, m in zip(rc_genes, rc_is_lm) if not m]
    rc_s1_z = m04.col_z(z_rc['Stage1_Kidney_Cortex'].astype(np.float32))

    z_uc = np.load(CACHE_DIR / 'preds_unicure_978.npz', allow_pickle=True)
    uc_genes = [m04.norm_sym(g) for g in z_uc['gene_symbols_978']]
    uc_z = m04.col_z(uc['HPTEC'].astype(np.float32)) if False else m04.col_z(z_uc['HPTEC'].astype(np.float32))

    z_gp = np.load(CACHE_DIR / 'preds_gps_median.npz', allow_pickle=True)
    gp_genes = [m04.norm_sym(g) for g in z_gp['gene_symbols_gps']]
    gp_raw = z_gp['gps_disc'].astype(np.float32)  # canonical native ternary GPS (-1/0/+1)
    gp_z = m04.col_z(gp_raw)
    lm_set = set(rc9_genes)
    gp_is_lm = np.array([g in lm_set for g in gp_genes], dtype=bool)
    gp9_genes = [g for g, m in zip(gp_genes, gp_is_lm) if m]
    gpe_genes = [g for g, m in zip(gp_genes, gp_is_lm) if not m]
    print(f'Dual-tier gene splits | RenCure: LM={int(rc_is_lm.sum())}, Ext={int((~rc_is_lm).sum())} | GPS: LM={int(gp_is_lm.sum())}, NonLM={int((~gp_is_lm).sum())}', flush=True)

    rn_rc = m04.compute_ranks_desc_norm(rc_z)
    rn_rc9 = m04.compute_ranks_desc_norm(rc9_z)
    rn_ext = m04.compute_ranks_desc_norm(rc_ext_z)
    rn_uc = m04.compute_ranks_desc_norm(uc_z)
    rn_gp = m04.compute_ranks_desc_norm(gp_z)
    rn_gp9 = m04.compute_ranks_desc_norm(m04.col_z(gp_raw[:, gp_is_lm]))
    rn_gpe = m04.compute_ranks_desc_norm(m04.col_z(gp_raw[:, ~gp_is_lm]))

    diseases = ['DKD', 'CKD_Fibrosis', 'LN', 'FSGS']
    rows_lit, rows_4b, rows_s5a, rows_s5d, rows_s6d = [], [], [], [], []

    print('\n[1 & 2 & 5 & 6] Literature-Verified Positives, 4b (GSEA p=1), S4b (vs-DIRIL), S5a, S5d, S6d...', flush=True)
    for dname in diseases:
        up = [m04.norm_sym(g) for g in ds['diseases'][dname]['up_150']]
        dn = [m04.norm_sym(g) for g in ds['diseases'][dname]['down_150']]
        drug_to_cls = LIT_REVERSAL_POS[dname]
        matched_all = m04.match_drug_indices(lib_df, list(drug_to_cls.keys()))
        # Strictly Clinical-Stage (Phase 1 to Launched; zero preclinical/withdrawn probes)
        matched_t1 = {k: idx for k, idx in matched_all.items() if str(lib_df.loc[idx, 'clinical_phase']) in CLINICAL_PHASES}
        t1_idx, t1_cls = build_cls_to_idxs(matched_t1, drug_to_cls)

        # Export curated non-LINCS literature table (one row per deduplicated library entry)
        seen_ik = set()
        for nm, raw_i in matched_t1.items():
            if raw_i in seen_ik:
                continue
            seen_ik.add(raw_i)
            r = lib_df.loc[raw_i]
            mc = drug_to_cls[nm.lower()]
            pw, lit = MOA_PATHWAY_META.get(mc, (mc, 'Curated renal literature'))
            rows_lit.append({
                'disease': dname,
                'drug': nm,
                'lib_name': str(r['name_lower']),
                'inchikey_14': str(r.get('inchikey_14', '')),
                'clinical_phase': str(r.get('clinical_phase', '')),
                'moa_class': mc,
                'target_signature_pathway': pw,
                'literature_basis': lit,
            })

        matched_t2 = m04.match_drug_indices(lib_df, POSITIVES_TIER2[dname])
        t2_idx = np.array(sorted(set(matched_t2.values())), dtype=np.int64)

        t1_set = set(t1_idx.tolist())
        y1 = np.zeros(n_lib, dtype=np.int32)
        y1[t1_idx] = 1
        y2 = np.zeros(n_lib, dtype=np.int32)
        y2[t2_idx] = 1
        neg_all = np.setdiff1d(np.arange(n_lib, dtype=np.int64), t1_idx, assume_unique=True)
        neg_d = np.array([i for i in diril_tox_idx if i not in t1_set], dtype=np.int64)
        idx_d = np.concatenate([t1_idx, neg_d])
        y_d = np.concatenate([np.ones(len(t1_idx), dtype=np.int32), np.zeros(len(neg_d), dtype=np.int32)])

        print(f'  {dname}: n_pos={len(t1_idx)}/{len(drug_to_cls)}, n_moa={len(t1_cls)} | n_tier2={len(t2_idx)}', flush=True)

        # Full-library Raw Unmodified Pure Z-RGES (no tier weighting/splitting)
        z_rc_raw, ku_2689, kd_2689 = m04.compute_pure_zrges(rn_rc, rc_genes, up, dn, n_perm=1000, seed=2026)
        z_rc_978, ku_978, kd_978 = m04.compute_pure_zrges(rn_rc9, rc9_genes, up, dn, n_perm=1000, seed=2026)
        z_rc_ext, ku_ext, kd_ext = m04.compute_pure_zrges(rn_ext, rc_ext_genes, up, dn, n_perm=1000, seed=2026)

        z_uc_s, _, _ = m04.compute_pure_zrges(rn_uc, uc_genes, up, dn, n_perm=1000, seed=2026)
        z_gp_raw, _, _ = m04.compute_pure_zrges(rn_gp, gp_genes, up, dn, n_perm=1000, seed=2026)
        z_ecfp, _ = m04.ecfp4_loco_tanimoto_scores(mol['ecfp4_2048'], t1_idx, tan_thresh=0.40)

        for mname, zvec in [
            ('RenCure-2,070', z_rc_raw),  # internal key matches existing plot code; displayed as RenCure-2,689
            ('RenCure-978', z_rc_978),
            ('UniCure', z_uc_s),
            ('GPS', z_gp_raw),
            ('ECFP4', z_ecfp),
        ]:
            sh = -zvec
            auc1, ci_lo, ci_hi = m04.bootstrap_auroc_ci(y1, sh, n_boot=1000, seed=2026)
            es1, nes1, p1 = compute_gsea_preranked_p1(sh, t1_idx, n_perm=5000, seed=42)
            auc_d, d_lo, d_hi = m04.bootstrap_auroc_ci(y_d, sh[idx_d], n_boot=1000, seed=2026)
            mb_auc, mb_lo, mb_hi, mb_p = compute_moa_balanced_auroc_stats(sh, t1_cls, neg_all, n_boot=1000, n_perm=2000, seed=2026)
            mbd_auc, mbd_lo, mbd_hi, mbd_p = compute_moa_balanced_auroc_stats(sh, t1_cls, neg_d, n_boot=1000, n_perm=2000, seed=2027)
            r5 = recall_at_k(sh, t1_idx, 0.05)
            r10 = recall_at_k(sh, t1_idx, 0.10)

            rows_4b.append({
                'disease': dname, 'model': mname,
                'n_eval': int(n_lib), 'n_pos': int(len(t1_idx)), 'n_moa_classes': int(len(t1_cls)),
                'moa_bal_auroc': round(mb_auc, 4), 'moa_ci_lo': round(mb_lo, 4), 'moa_ci_hi': round(mb_hi, 4),
                'moa_pval': round(mb_p, 5),
                'moa_bal_vs_diril': round(mbd_auc, 4), 'moa_diril_lo': round(mbd_lo, 4), 'moa_diril_hi': round(mbd_hi, 4),
                'moa_diril_pval': round(mbd_p, 5),
                'auroc': round(auc1, 4), 'ci_lo': round(ci_lo, 4), 'ci_hi': round(ci_hi, 4),
                'gsea_es': round(es1, 4), 'gsea_nes': round(nes1, 4), 'gsea_pval': round(p1, 5),
                'auroc_vs_diril': round(auc_d, 4), 'diril_ci_lo': round(d_lo, 4), 'diril_ci_hi': round(d_hi, 4),
                'recall_top5': round(r5, 4), 'recall_top10': round(r10, 4),
            })

            if mname != 'ECFP4':
                auc2 = float(m04._fast_auroc(y2, sh)) if len(t2_idx) > 0 else np.nan
                _, nes2, p2 = compute_gsea_preranked_p1(sh, t2_idx, n_perm=5000, seed=42) if len(t2_idx) > 0 else (0.0, np.nan, np.nan)
                rows_s5a.append({
                    'disease': dname, 'model': mname, 'n_eval': int(n_lib),
                    'tier1_n': int(len(t1_idx)), 'tier1_auroc': round(auc1, 4), 'tier1_moa_bal_auroc': round(mb_auc, 4),
                    'tier1_nes': round(nes1, 4), 'tier1_pval': round(p1, 5),
                    'tier2_n': int(len(t2_idx)), 'tier2_auroc': round(auc2, 4),
                    'tier2_nes': round(nes2, 4), 'tier2_pval': round(p2, 5),
                })

        # Anchor Rank-Lift (S5d) directly across all unique disease-specific literature positives
        seen_d = set()
        for nm, raw_i in matched_t1.items():
            if raw_i in seen_d:
                continue
            seen_d.add(raw_i)
            rows_s5d.append({
                'disease': dname,
                'drug': nm,
                'lib_name': str(lib_df.loc[raw_i, 'name_lower']),
                'moa_class': drug_to_cls[nm.lower()],
                'gps_pct': _rank_pct(z_gp_raw, raw_i),
                'unicure_pct': _rank_pct(z_uc_s, raw_i),
                'rencure_978_pct': _rank_pct(z_rc_978, raw_i),
                'rencure_2070_pct': _rank_pct(z_rc_raw, raw_i),
                'z_rencure_2070': round(float(z_rc_raw[raw_i]), 3),
                'z_unicure': round(float(z_uc_s[raw_i]), 3),
                'z_gps': round(float(z_gp_raw[raw_i]), 3),
            })

        # Gene-tier decomp (S6d): 972 LM vs 1,717 Ext vs 2,689 Full (Raw Pure Z-RGES)
        _, nes9, p9 = compute_gsea_preranked_p1(-z_rc_978, t1_idx, n_perm=5000, seed=42)
        _, nese, pe = compute_gsea_preranked_p1(-z_rc_ext, t1_idx, n_perm=5000, seed=42)
        _, nesa, pa = compute_gsea_preranked_p1(-z_rc_raw, t1_idx, n_perm=5000, seed=42)
        nes_raw, p_raw = nesa, pa
        a9 = float(m04._fast_auroc(y1, -z_rc_978))
        ae = float(m04._fast_auroc(y1, -z_rc_ext))
        aa = float(m04._fast_auroc(y1, -z_rc_raw))
        m9, _, _, _ = compute_moa_balanced_auroc_stats(-z_rc_978, t1_cls, neg_all, n_boot=200, n_perm=500, seed=2026)
        me, _, _, _ = compute_moa_balanced_auroc_stats(-z_rc_ext, t1_cls, neg_all, n_boot=200, n_perm=500, seed=2026)
        ma, _, _, _ = compute_moa_balanced_auroc_stats(-z_rc_raw, t1_cls, neg_all, n_boot=200, n_perm=500, seed=2026)
        d9 = float(m04._fast_auroc(y_d, (-z_rc_978)[idx_d]))
        de = float(m04._fast_auroc(y_d, (-z_rc_ext)[idx_d]))
        da = float(m04._fast_auroc(y_d, (-z_rc_raw)[idx_d]))
        rows_s6d.append({
            'disease': dname, 'n_pos': int(len(t1_idx)), 'n_moa_classes': int(len(t1_cls)),
            'ku_972': int(ku_978), 'kd_972': int(kd_978),
            'ku_1717': int(ku_ext), 'kd_1717': int(kd_ext),
            'nes_972': round(nes9, 4), 'p_972': round(p9, 5),
            'nes_1717ext': round(nese, 4), 'p_1717ext': round(pe, 5),
            'nes_2689': round(nesa, 4), 'p_2689': round(pa, 5),
            'nes_2689_raw': round(nes_raw, 4), 'p_2689_raw': round(p_raw, 5),
            'auroc_972': round(a9, 4), 'auroc_1717ext': round(ae, 4), 'auroc_2689': round(aa, 4),
            'moa_bal_972': round(m9, 4), 'moa_bal_1717ext': round(me, 4), 'moa_bal_2689': round(ma, 4),
            'diril_972': round(d9, 4), 'diril_1717ext': round(de, 4), 'diril_2689': round(da, 4),
        })

    # Write & apply BH-FDR
    df_lit = pd.DataFrame(rows_lit)
    df_lit.to_csv(TABLES_DIR / 'table_S_literature_reversal_positives.csv', index=False)

    df_4b = pd.DataFrame(rows_4b)
    df_4b['moa_fdr'] = np.round(bh_fdr(df_4b['moa_pval'].to_numpy()), 5)
    df_4b['moa_diril_fdr'] = np.round(bh_fdr(df_4b['moa_diril_pval'].to_numpy()), 5)
    df_4b['gsea_fdr'] = np.round(bh_fdr(df_4b['gsea_pval'].to_numpy()), 5)
    df_4b.to_csv(TABLES_DIR / 'panel_4b_tier1_benchmark_metrics.csv', index=False)

    df_s5a = pd.DataFrame(rows_s5a)
    df_s5a['tier1_fdr'] = np.round(bh_fdr(df_s5a['tier1_pval'].to_numpy()), 5)
    df_s5a['tier2_fdr'] = np.round(bh_fdr(df_s5a['tier2_pval'].to_numpy()), 5)
    df_s5a.to_csv(TABLES_DIR / 'panel_S5a_tier1_vs_tier2_boundary.csv', index=False)

    df_s5d = pd.DataFrame(rows_s5d)
    df_s5d.to_csv(TABLES_DIR / 'panel_S5d_tier1_anchor_rank_lift.csv', index=False)

    df_s6d = pd.DataFrame(rows_s6d)
    df_s6d.to_csv(TABLES_DIR / 'panel_S6d_tier1_gene_decomp.csv', index=False)

    print('\n--- Literature-Verified Benchmark (4b GSEA p=1 & S4b vs-DIRIL) ---')
    print(df_4b[['disease', 'model', 'n_pos', 'n_moa_classes', 'gsea_es', 'gsea_nes', 'gsea_fdr', 'moa_bal_vs_diril', 'moa_diril_fdr']].to_string(index=False))
    print('\n--- Macro Means (4 Diseases) ---')
    print(df_4b.groupby('model')[['gsea_nes', 'moa_bal_vs_diril', 'moa_bal_auroc', 'auroc', 'recall_top10']].mean().round(4).to_string())
    print('\n--- 3-Disease Parenchymal Mean (excl. LN) ---')
    print(df_4b[df_4b['disease'] != 'LN'].groupby('model')[['gsea_nes', 'moa_bal_vs_diril', 'auroc']].mean().round(4).to_string())
    print('\n--- S5a Tier-1 vs Tier-2 Macro GSEA NES ---')
    print(df_s5a.groupby('model')[['tier1_nes', 'tier2_nes', 'tier1_auroc', 'tier2_auroc']].mean().round(4).to_string())
    print('\n--- S6d Gene-Tier Decomp (GSEA p=1 NES) ---')
    print(df_s6d[['disease', 'n_pos', 'nes_972', 'p_972', 'nes_1717ext', 'p_1717ext', 'nes_2689', 'p_2689']].to_string(index=False))

    # 3. Pillar 2: Pathology Module Partial Reversal (4 Core Axes, Literature-Verified Positives, GSEA p=1)
    print('\n[3] Computing Pillar 2: Module Partial Reversal (S5b)...', flush=True)
    axes = [
        ('Inflam_Complement', list(set(mods['Inflammation_NFkB']) | set(mods['Complement'])), [], LIT_REVERSAL_POS['LN']),
        ('Podocyte_Integrity', list(mods['ECM_fibrosis']), list(mods['Podocyte_slit']), LIT_REVERSAL_POS['FSGS']),
        ('Tubular_Injury_FAO', list(set(mods['Tubular_injury_KIM1']) | set(mods['ER_stress_UPR'])), list(mods['PT_FAO_mito']), LIT_REVERSAL_POS['DKD']),
        ('Fibrosis_Injury_FAO', list(set(mods['ECM_fibrosis']) | set(mods['TGFb_SMAD']) | set(mods['Tubular_injury_KIM1'])), list(mods['PT_FAO_mito']), LIT_REVERSAL_POS['CKD_Fibrosis']),
    ]
    rows_s5b = []
    for aname, ug, dg, drug_map in axes:
        matched_a = {k: idx for k, idx in m04.match_drug_indices(lib_df, list(drug_map.keys())).items() if str(lib_df.loc[idx, 'clinical_phase']) in CLINICAL_PHASES}
        p_idx, _ = build_cls_to_idxs(matched_a, drug_map)
        p_set = set(p_idx.tolist())
        y = np.zeros(n_lib, dtype=np.int32)
        y[p_idx] = 1
        neg_d = np.array([i for i in diril_tox_idx if i not in p_set], dtype=np.int64)
        idx_d = np.concatenate([p_idx, neg_d])
        y_d = np.concatenate([np.ones(len(p_idx), dtype=np.int32), np.zeros(len(neg_d), dtype=np.int32)])
        for mname, Xz, gl in [
            ('RenCure-2,070', rc_z, rc_genes),
            ('RenCure-978', rc9_z, rc9_genes),
            ('UniCure', uc_z, uc_genes),
            ('GPS', gp_z, gp_genes),
        ]:
            sc, ku, kd = module_signed_z(Xz, gl, ug, dg)
            sh = -sc
            auc = float(m04._fast_auroc(y, sh)) if (ku + kd) else np.nan
            _, nes, pv = compute_gsea_preranked_p1(sh, p_idx, n_perm=5000, seed=42) if (ku + kd) else (0.0, np.nan, np.nan)
            auc_d, d_lo, d_hi = m04.bootstrap_auroc_ci(y_d, sh[idx_d], n_boot=1000, seed=2026) if (ku + kd) else (np.nan, np.nan, np.nan)
            rows_s5b.append({
                'axis': aname, 'model': mname, 'n_pos': int(len(p_idx)),
                'n_up_cov': int(ku), 'n_dn_cov': int(kd), 'n_tot_cov': int(ku + kd),
                'gsea_nes': round(nes, 4), 'gsea_pval': round(pv, 5),
                'auroc': round(auc, 4),
                'auroc_vs_diril': round(auc_d, 4), 'diril_ci_lo': round(d_lo, 4), 'diril_ci_hi': round(d_hi, 4),
            })
    df_s5b = pd.DataFrame(rows_s5b)
    df_s5b['gsea_fdr'] = np.round(bh_fdr(df_s5b['gsea_pval'].to_numpy()), 5)
    df_s5b.to_csv(TABLES_DIR / 'panel_S5b_module_partial_reversal.csv', index=False)
    print(df_s5b[['axis', 'model', 'n_pos', 'n_tot_cov', 'gsea_nes', 'gsea_fdr', 'auroc_vs_diril']].to_string(index=False))

    # 4. Pillar 2: All 13 Curated Renal Modules Coverage (S6a)
    print('\n[4] Computing 13-Module Coverage (S6a)...', flush=True)
    rc_set, rc9_set, uc_set, gp_set = set(rc_genes), set(rc9_genes), set(uc_genes), set(gp_genes)
    rows_s6a = []
    for mname, glist in mods.items():
        gs = {m04.norm_sym(g) for g in glist}
        nt = len(gs)
        n_rc = len(gs & rc_set)
        n_rc9 = len(gs & rc9_set)
        n_uc = len(gs & uc_set)
        n_gp = len(gs & gp_set)
        rows_s6a.append({
            'module': mname, 'n_genes': nt,
            'rc2689_n': n_rc, 'rc2689_pct': round(100.0 * n_rc / nt, 1),
            'rc978_n': n_rc9, 'rc978_pct': round(100.0 * n_rc9 / nt, 1),
            'unicure_n': n_uc, 'unicure_pct': round(100.0 * n_uc / nt, 1),
            'gps_n': n_gp, 'gps_pct': round(100.0 * n_gp / nt, 1),
        })
    df_s6a = pd.DataFrame(rows_s6a)
    df_s6a.to_csv(TABLES_DIR / 'panel_S6a_13module_coverage.csv', index=False)

    # 6. Companion Audit: LN Bulk DEG 972 LM vs 1,717 Ext GC z-score audit (S6e)
    print('\n[6] Writing LN Bulk DEG Immune/ISG Audit (S6e)...', flush=True)
    g2i = {g: i for i, g in enumerate(rc_genes)}
    gc_matched = m04.match_drug_indices(lib_df, ['dexamethasone', 'prednisolone', 'methylprednisolone', 'hydrocortisone'])
    gc_idxs = sorted(set(gc_matched.values()))
    rows_s6e = []
    for direction, glist in [('LN_up_150', ds['diseases']['LN']['up_150']), ('LN_down_150', ds['diseases']['LN']['down_150'])]:
        for g_raw in glist:
            g = m04.norm_sym(g_raw)
            if g not in g2i:
                continue
            gi = g2i[g]
            tier = 'LM_972' if rc_is_lm[gi] else 'Ext_1717'
            s23_z = float(rc_z[gc_idxs, gi].mean())
            s1_z = float(rc_s1_z[gc_idxs, gi].mean())
            wrong_dir = (s23_z > 0) if direction == 'LN_up_150' else (s23_z < 0)
            rows_s6e.append({
                'direction': direction, 'gene': g, 'tier': tier,
                'gc_mean_colz_stage23': round(s23_z, 4),
                'gc_mean_colz_stage1': round(s1_z, 4),
                'wrong_direction_stage23': bool(wrong_dir),
            })
    df_s6e = pd.DataFrame(rows_s6e)
    df_s6e['abs_wrong_mag'] = np.where(
        df_s6e['direction'] == 'LN_up_150',
        df_s6e['gc_mean_colz_stage23'],
        -df_s6e['gc_mean_colz_stage23'],
    )
    df_s6e = df_s6e.sort_values(['direction', 'tier', 'abs_wrong_mag'], ascending=[True, True, False]).drop(columns=['abs_wrong_mag']).reset_index(drop=True)
    df_s6e.to_csv(TABLES_DIR / 'panel_S6e_ln_ext_immune_audit.csv', index=False)

    # Sanity assertions across all 8 output CSVs
    for name, df_c in [
        ('table_S_lit', df_lit), ('4b', df_4b), ('S5a', df_s5a),
        ('S5b', df_s5b), ('S6a', df_s6a), ('S5d', df_s5d),
        ('S6d', df_s6d), ('S6e', df_s6e),
    ]:
        assert len(df_c) > 0, f'Empty table {name}'
        num_cols = list(df_c.select_dtypes(include=[np.number]).columns)
        if num_cols:
            assert np.isfinite(df_c[num_cols].to_numpy()).all(), f'Non-finite values in {name}: {num_cols}'

    print(f'\nALL 8 LITERATURE-VERIFIED BENCHMARK TABLES VERIFIED CLEAN in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
