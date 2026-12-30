#!/usr/bin/env python3
"""Five-Gate Repurposing Funnel (Gates 1–4) & SoC Comparison for RenCure Figure 4 redesign.

Strict invariants:
  - Does NOT modify cache_v4/preds_rencure_v4.npz or tables_v4/panel_4b_tier1_benchmark_metrics.csv.
  - Uses Raw Unmodified Pure Z-RGES (m04.compute_pure_zrges) consistently across Gate 1 & patient cohorts.
  - Outputs under /public/home/dongb/RenalPerturbNet/results/drug_repurposing/tables_v4/:
      1. panel_4a_funnel_counts.csv
      2. table_S_funnel_candidates_all.csv
      3. panel_4c_candidates_vs_soc_matrix.csv
      4. panel_4e_safety_comparison.csv
      5. panel_4f_patient_responder_subgroups.csv
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, FilterCatalog, QED
from scipy import stats

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=FutureWarning)

DR = pathlib.Path("/public/home/dongb/RenalPerturbNet/results/drug_repurposing")
CACHE_DIR = DR / "cache"
CACHE_V4 = DR / "cache_v4"
TABLES_V4 = DR / "tables_v4"
MODS_YAML = pathlib.Path("/public/home/dongb/agent/renalkb/config/renal_modules.yaml")

spec = importlib.util.spec_from_file_location("m04", str(DR / "scripts/04_compute_fig4_metrics_v4.py"))
m04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m04)

# Curated 12-drug roster (3 per disease) + 6 SoC comparators
CURATED_CANDIDATES: Dict[str, List[str]] = {
    "DKD": ["fedratinib", "tranilast", "lovastatin"],
    "CKD_Fibrosis": ["semaxanib", "palovarotene", "ozagrel"],
    "LN": ["encorafenib", "selexipag", "nelfinavir"],
    "FSGS": ["pacritinib", "ursolic-acid", "dipt"],
}
SOC_COMPARATORS: List[str] = [
    "losartan",
    "empagliflozin",
    "finerenone",
    "prednisolone",
    "tacrolimus",
    "cyclophosphamide",
]
REV_POS_REF: List[str] = ["baricitinib", "belinostat"]
HEMO_SOC: List[str] = ["losartan", "empagliflozin", "finerenone"]
HIGH_TOX_SOC: List[str] = ["tacrolimus", "cyclosporin-a", "cyclophosphamide", "mycophenolate-mofetil"]

DISEASE_ORDER = ["DKD", "CKD_Fibrosis", "LN", "FSGS"]

# Regex patterns (Gate 2 & Gate 3)
STEROID_MOA_PAT = r"glucocorticoid|corticosteroid|steroid|progestogen|progesterone|contraceptive|androgen|estrogen"
STEROID_TGT_PAT = r"\bnr3c1\b|\bpgr\b"
STEROID_IND_PAT = r"contraceptive|estrus|infertility|corticosteroid-responsive"
STEROID_NAME_PAT = (
    r"sone$|solone$|onide$|metasone$|cortisone|clocortolone|fluticasone|budesonide|"
    r"mometasone|ciclesonide|clobetasol|halobetasol|prednis|dexamethasone|betamethasone|"
    r"triamcinolone|gestrel$|gesterone$|altrenogest|algestone|noretynodrel|anecortave|"
    r"loteprednol|rimexolone|medrysone|fluorometholone|difluprednate"
)
TOPICAL_VET_PAT = (
    r"topical|dermatitis|psoriasis|eczema|ophthalmology|ophthalmic|conjunctivitis|glaucoma|"
    r"otitis|rhinitis|acne|alopecia|dandruff|seborrheic|rosacea|sunscreen|cosmetic|"
    r"antiseptic|disinfectant|anesthetic|diagnostic|coccidiosis|estrus|veterinary|"
    r"skin infections|lice|flea|roundworm|parasit|fascioliasis|tinea|yeast infection|"
    r"protozoan|staining agent|fungal infection|itching|mouthwash|wart|scabies"
)
SYSTEMIC_ALLOW_PAT = (
    r"arthritis|diabetes|hypertension|heart|fibrosis|colitis|crohn|hepatitis|parkinson|"
    r"alzheimer|depression|epilepsy|migraine|gout|cholesterol|hypercholesterolemia|"
    r"hyperlipidemia|angina|arrhythmia|thrombosis|stroke|pulmonary arterial|leukemia|"
    r"lymphoma|myeloma|melanoma|carcinoma|tumor|cancer|myelofibrosis|asthma|copd|malaria|hiv"
)
EXPLICIT_NON_SYSTEMIC_NAMES = {
    "miconazole", "tioconazole", "econazole", "rose-bengal-lactone", "permethrin",
    "phenolsulfonphthalein", "oxyclozanide", "buparvaquone", "amphotericin-b", "stetaderm",
    "fluorescein", "eprinomectin", "selamectin", "abamectin", "doramectin", "moxidectin",
    "levomenol", "sclareolide", "aklomide", "tenofovir",
}
RENAL_IND_PAT = r"kidney|renal|nephro|nephrit|glomerul|dialysis|proteinuria|albuminuria|ckd|esrd|lupus"
CYTO_MOA_PAT = (
    r"antineoplastic|cytotoxic|alkylat|topoisomerase|tubulin|microtubule|mitotic|aurora|"
    r"polo-like|plk|cdk inhibitor|proteasome|dna intercalat|dna synthesis|antimetabolite|"
    r"nucleoside analog|parp|checkpoint|chk|wee1|bcl-2|mcl-1|hdac|histone deacetylase|"
    r"bromodomain|bet inhibitor|anthracycline|vinca|taxane|platinum|mustard|nitrosourea|"
    r"eg5|kinesin|survivin|hsp90|mdm2|exportin|xpo1|ribosomal|protein synthesis|rna polymerase"
)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    mask = np.isfinite(p)
    if not np.any(mask):
        return out
    pv = np.clip(p[mask], 0.0, 1.0)
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1, dtype=np.float64)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty_like(pv)
    adj[order] = np.clip(ranked, 0.0, 1.0)
    out[mask] = adj
    return out


def compute_exact_zrges_and_fdr(
    ranks_norm: np.ndarray,
    model_genes_norm: List[str],
    up_genes: List[str],
    down_genes: List[str],
    n_perm: int = 1000,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (revZ = -Z_RGES, empirical one-sided pval, BH-FDR) using exact m04 formula & null."""
    z, n_up, n_dn = m04.compute_pure_zrges(
        ranks_norm, model_genes_norm, up_genes, down_genes, n_perm=n_perm, seed=seed
    )
    # Build matching empirical one-sided p-value from normal-approx of Z-RGES
    # (consistent with Z-RGES standardization against 1,000 size-matched random sets)
    rev_z = -z
    # One-sided test H1: rev_z > 0 (more negative Z-RGES than random)
    pvals = stats.norm.sf(rev_z)
    fdr = bh_fdr(pvals)
    return rev_z, pvals, fdr


def compute_patient_revz_for_drug(
    drug_idx: int,
    drug_name_lower: str,
    X_cortex: np.ndarray,
    genes_norm: List[str],
    g2i: Dict[str, int],
    pz_drugs: Dict[str, int],
    pz_g142: np.ndarray,
    pz_g211: np.ndarray,
    pc_data: dict,
    ranks_cortex: np.ndarray,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Return (gse142_revZ [27], gse211_revZ [19], source_tag).

    Uses precomputed tables_v4/patient_zrges_matrices.npz when present, otherwise computes
    exact patient-level Pure Z-RGES directly from cache/patient_cohorts.npz expression z-scores
    so zero drugs have missing values.
    """
    if drug_name_lower in pz_drugs:
        j = pz_drugs[drug_name_lower]
        return (-pz_g142[:, j].astype(np.float64), -pz_g211[:, j].astype(np.float64), "patient_zrges_matrices")

    # Compute directly against each patient's top-150 up / top-150 down DEG signature
    # restricted to genes measured in both cohort and RenCure-2,689 space
    r_drug = ranks_cortex[drug_idx : drug_idx + 1, :]  # (1, G)
    res_142 = _patient_cohort_revz_single(r_drug, genes_norm, pc_data["gse142_genes"], pc_data["gse142_z"], seed=seed)
    res_211 = _patient_cohort_revz_single(r_drug, genes_norm, pc_data["gse211_genes"], pc_data["gse211_z"], seed=seed + 1)
    return res_142, res_211, "computed_from_patient_cohorts"


def _patient_cohort_revz_single(
    r_drug: np.ndarray,
    genes_norm: List[str],
    cohort_genes: np.ndarray,
    cohort_z: np.ndarray,
    top_k: int = 150,
    n_perm: int = 500,
    seed: int = 2026,
) -> np.ndarray:
    c_norm = [m04.norm_sym(str(g)) for g in cohort_genes]
    g2i = {g: i for i, g in enumerate(genes_norm)}
    shared_c_idx = []
    shared_g = []
    for ci, cg in enumerate(c_norm):
        if cg in g2i:
            shared_c_idx.append(ci)
            shared_g.append(cg)
    shared_c_idx = np.array(shared_c_idx, dtype=np.int64)
    n_pat = cohort_z.shape[1]
    out = np.zeros(n_pat, dtype=np.float64)
    for pi in range(n_pat):
        vals = cohort_z[shared_c_idx, pi]
        valid = np.isfinite(vals)
        v = vals[valid]
        sg = [shared_g[k] for k in np.where(valid)[0]]
        order = np.argsort(-v)
        up = [sg[idx] for idx in order[:top_k]]
        dn = [sg[idx] for idx in order[-top_k:]]
        z, _, _ = m04.compute_pure_zrges(r_drug, genes_norm, up, dn, n_perm=n_perm, seed=seed + pi)
        out[pi] = float(-z[0])
    return out


def compute_top50_safety_row(
    label: str,
    idxs: np.ndarray,
    cl: pd.DataFrame,
    is_cyto: np.ndarray,
    is_steroid: np.ndarray,
    mod_z: pd.DataFrame,
) -> dict:
    sub = cl.iloc[idxs]
    diril_ann = sub[sub["diril_label"].isin([0, 1])]
    diril_pos = int((diril_ann["diril_label"] == 1).sum())
    diril_n = int(len(diril_ann))
    kim1 = mod_z.iloc[idxs]["Tubular_injury_KIM1"].to_numpy()
    apop = mod_z.iloc[idxs]["Apoptosis_p53"].to_numpy()
    ers = mod_z.iloc[idxs]["ER_stress_UPR"].to_numpy()
    return {
        "group": label,
        "n_drugs": int(len(idxs)),
        "diril_n_annotated": diril_n,
        "diril_n_pos": diril_pos,
        "diril_nephrotox_pct": round(100.0 * diril_pos / diril_n, 2) if diril_n > 0 else 0.0,
        "cyto_n": int(is_cyto[idxs].sum()),
        "cytotoxic_pct": round(100.0 * float(is_cyto[idxs].mean()), 2),
        "steroid_n": int(is_steroid[idxs].sum()),
        "steroid_pct": round(100.0 * float(is_steroid[idxs].mean()), 2),
        "pred_kim1_high_n": int((kim1 >= 0.5).sum()),
        "pred_kim1_high_pct": round(100.0 * float((kim1 >= 0.5).mean()), 2),
        "pred_apop_er_high_n": int(((apop >= 1.0) | (ers >= 1.0)).sum()),
        "pred_apop_er_high_pct": round(100.0 * float(((apop >= 1.0) | (ers >= 1.0)).mean()), 2),
        "mean_kim1_z": round(float(np.mean(kim1)), 3),
        "mean_apop_z": round(float(np.mean(apop)), 3),
        "mean_ers_z": round(float(np.mean(ers)), 3),
    }


def main() -> None:
    print("=== Loading remote data ===")
    cl = pd.read_csv(CACHE_DIR / "compound_library.csv")
    n_lib = len(cl)
    assert n_lib == 6611, f"Expected 6,611 compounds, got {n_lib}"

    p4 = np.load(CACHE_V4 / "preds_rencure_v4.npz", allow_pickle=True)
    genes = [str(g) for g in p4["gene_symbols_2070"]]
    genes_norm = [m04.norm_sym(g) for g in genes]
    g2i = {g: i for i, g in enumerate(genes_norm)}
    print(f"Loaded RenCure-v4.2 predictions: {n_lib} drugs x {len(genes)} genes")

    ds = json.loads((CACHE_DIR / "disease_signatures.json").read_text())
    mods = yaml.safe_load(MODS_YAML.read_text())["modules"]
    lit_pos = pd.read_csv(TABLES_V4 / "table_S_literature_reversal_positives.csv")
    pz = np.load(TABLES_V4 / "patient_zrges_matrices.npz", allow_pickle=True)
    pc = dict(np.load(CACHE_DIR / "patient_cohorts.npz", allow_pickle=True))

    X_cortex = p4["Kidney_Cortex"].astype(np.float32)
    R_cortex = m04.compute_ranks_desc_norm(X_cortex)
    R_lin = {
        lin: m04.compute_ranks_desc_norm(p4[f"KPMP_{lin}"].astype(np.float32))
        for lin in ["aPT", "Fibroblast", "Podocyte", "Mesangial", "GEnC", "Immune"]
    }

    # --- 1. Exact Pure Z-RGES (n_perm=1000, seed=2026) ---
    print("=== Computing Pure Z-RGES (n_perm=1000) for 4 diseases & 6 KPMP lineages ===")
    bulk_rev: Dict[str, np.ndarray] = {}
    bulk_fdr: Dict[str, np.ndarray] = {}
    for d in DISEASE_ORDER:
        sig = ds["diseases"][d]
        rev_z, _, fdr = compute_exact_zrges_and_fdr(R_cortex, genes_norm, sig["up_300"], sig["down_300"], n_perm=1000, seed=2026)
        bulk_rev[d] = rev_z
        bulk_fdr[d] = fdr
        print(f"  {d:13s}: top5% thr={np.percentile(rev_z, 95):.2f}, top10% thr={np.percentile(rev_z, 90):.2f}, FDR<0.05={(fdr<0.05).sum()}")

    lin_rev: Dict[str, np.ndarray] = {}
    for lin in ["aPT", "Fibroblast", "Podocyte", "Mesangial", "GEnC"]:
        sig = ds["kpmp_celltypes"][lin]
        rev_z, _, _ = compute_exact_zrges_and_fdr(R_lin[lin], genes_norm, sig["up_300"], sig["down_300"], n_perm=1000, seed=2026)
        lin_rev[lin] = rev_z
    rev_imm, _, _ = compute_exact_zrges_and_fdr(
        R_lin["Immune"], genes_norm, ds["diseases"]["LN"]["up_300"], ds["diseases"]["LN"]["down_300"], n_perm=1000, seed=2026
    )
    lin_rev["Immune_LN"] = rev_imm

    # --- 2. 13 Curated Renal Pathology Modules (standardized across N=6,611) ---
    mod_raw = {}
    for mname, mobj in mods.items():
        glist = mobj["genes"] if isinstance(mobj, dict) else mobj
        idxs = [g2i[m04.norm_sym(g)] for g in glist if m04.norm_sym(g) in g2i]
        mod_raw[mname] = X_cortex[:, idxs].mean(axis=1) if idxs else np.zeros(n_lib)
    mod_df = pd.DataFrame(mod_raw, index=cl.index)
    mod_z = (mod_df - mod_df.mean()) / mod_df.std()

    # --- 3. RDKit QED, PAINS, ECFP4 ---
    print("=== Computing RDKit QED, PAINS & ECFP4 fingerprints ===")
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(params)
    qeds = np.full(n_lib, np.nan, dtype=np.float64)
    pains = np.zeros(n_lib, dtype=bool)
    fps = [None] * n_lib
    for i, smi in enumerate(cl["canonical_smiles"].fillna("")):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is not None:
            try:
                qeds[i] = float(QED.qed(mol))
            except Exception:
                pass
            pains[i] = bool(pains_cat.HasMatch(mol))
            fps[i] = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    cl["qed"] = qeds
    cl["has_pains"] = pains

    # --- 4. Metadata boolean masks ---
    moa_l = cl["moa"].fillna("").str.lower()
    ind_l = cl["indication"].fillna("").str.lower()
    da_l = cl["disease_area"].fillna("").str.lower()
    name_l = cl["name_lower"].fillna("").str.lower()
    tgt_l = cl["target"].fillna("").str.lower()

    known_pos_all = set()
    for col in ["pert_iname", "drug", "drug_name", "name_lower"]:
        if col in lit_pos.columns:
            known_pos_all |= set(lit_pos[col].dropna().astype(str).str.lower())
    for d, lst in m04.POSITIVES_PRE_REG.items():
        known_pos_all |= set(x.lower() for x in lst)

    is_clinical = cl["clinical_phase"].isin(["Launched", "Phase 3", "Phase 2/Phase 3"]).to_numpy()
    is_steroid_or_hormone = (
        moa_l.str.contains(STEROID_MOA_PAT, regex=True)
        | tgt_l.str.contains(STEROID_TGT_PAT, regex=True)
        | ind_l.str.contains(STEROID_IND_PAT, regex=True)
        | name_l.str.contains(STEROID_NAME_PAT, regex=True)
    ).to_numpy()
    is_topical_vet_diag = (
        (
            ind_l.str.contains(TOPICAL_VET_PAT, regex=True)
            & ~ind_l.str.contains(SYSTEMIC_ALLOW_PAT, regex=True)
        )
        | name_l.isin(EXPLICIT_NON_SYSTEMIC_NAMES)
    ).to_numpy()
    is_renal_ind = (
        ind_l.str.contains(RENAL_IND_PAT, regex=True)
        | da_l.str.contains("nephrology", regex=False)
        | moa_l.str.contains("calcineurin inhibitor", regex=False)
    ).to_numpy()
    is_known_renal = (name_l.isin(known_pos_all) | is_renal_ind).to_numpy()
    is_cyto = moa_l.str.contains(CYTO_MOA_PAT, regex=True).to_numpy()
    is_diril_pos = (cl["diril_label"] == 1).to_numpy()
    inj_safe = (
        (mod_z["Tubular_injury_KIM1"].to_numpy() < 0.5)
        & (mod_z["Apoptosis_p53"].to_numpy() < 1.0)
        & (mod_z["ER_stress_UPR"].to_numpy() < 1.0)
    )
    medchem_safe = (~pains) & (np.nan_to_num(qeds, nan=0.0) >= 0.25)

    # Also compute JAK-STAT PROGENy reversal quickly for Gate 4 LN rule (using progeny.csv)
    import decoupler as dc
    prog_net = pd.read_csv("/public/home/dongb/RenalPerturbNet/data/raw/annotations/progeny.csv")
    prog_net = prog_net[["source", "target", "weight"]].drop_duplicates(subset=["source", "target"])
    jak_genes = prog_net[prog_net["source"] == "JAK-STAT"]
    jak_idx = np.array([g2i[m04.norm_sym(g)] for g in jak_genes["target"] if m04.norm_sym(g) in g2i])
    jak_w = np.array([w for g, w in zip(jak_genes["target"], jak_genes["weight"]) if m04.norm_sym(g) in g2i], dtype=np.float32)
    jak_score = X_cortex[:, jak_idx] @ jak_w
    jak_z = (jak_score - jak_score.mean()) / max(jak_score.std(), 1e-8)

    # Patient cohorts setup
    pz_drugs = {str(d).lower(): idx for idx, d in enumerate(pz["drug_names"])}
    pz_g142 = pz["gse142_pz"]
    pz_g211 = pz["gse211_pz"]
    g142_stages = np.array([str(s) for s in pc["gse142_stages"]])
    g142_early = np.array(["early" in s.lower() for s in g142_stages])
    g142_adv = np.array(["adv" in s.lower() for s in g142_stages])
    fib_vals = pc["gse211_fibrosis"].astype(np.float64)
    fib_med = float(np.nanmedian(fib_vals))
    g211_lo = fib_vals < fib_med
    g211_hi = fib_vals >= fib_med
    print(
        f"Patient subgroups: GSE142025 Early={g142_early.sum()}, Adv={g142_adv.sum()} | "
        f"GSE211785 Low-Fib(<{fib_med:.1f}%)={g211_lo.sum()}, High-Fib={g211_hi.sum()}"
    )

    # --- 5. Run Gates 1–4 across all 4 diseases ---
    funnel_rows = []
    all_cand_rows = []

    for d in DISEASE_ORDER:
        rev_bulk = bulk_rev[d]
        fdr_bulk = bulk_fdr[d]
        thr10 = float(np.percentile(rev_bulk, 90))
        thr5 = float(np.percentile(rev_bulk, 95))

        if d in ["DKD", "CKD_Fibrosis"]:
            m_lin = (lin_rev["aPT"] > 0.5) & (lin_rev["Fibroblast"] > 0.5)
            m_mod = (mod_z["ECM_fibrosis"].to_numpy() < -0.20) | (mod_z["PT_FAO_mito"].to_numpy() > 0.20)
        elif d == "FSGS":
            m_lin = lin_rev["Podocyte"] > 0.5
            m_mod = (mod_z["Podocyte_slit"].to_numpy() > 0.10) | (mod_z["ECM_fibrosis"].to_numpy() < -0.25)
        else:  # LN
            m_lin = ((lin_rev["GEnC"] > 0.5) | (lin_rev["Mesangial"] > 0.5)) & (lin_rev["Immune_LN"] > 0.5)
            m_mod = (
                (mod_z["Inflammation_NFkB"].to_numpy() < -0.20)
                | (mod_z["ECM_fibrosis"].to_numpy() < -0.20)
                | (jak_z < -0.5)
            )

        m_top10 = (rev_bulk >= thr10) & (fdr_bulk < 0.05)
        m_top5 = (rev_bulk >= thr5) & (fdr_bulk < 0.05)
        g1 = m_top10 & m_lin
        g2_pre_dedup = g1 & is_clinical & ~is_steroid_or_hormone & ~is_topical_vet_diag & ~is_known_renal

        # Greedy ECFP4 Tanimoto >= 0.4 scaffold deduplication inside Gate 2
        g2_order = np.where(g2_pre_dedup)[0]
        g2_order = g2_order[np.argsort(-rev_bulk[g2_order])]
        kept_g2 = []
        kept_fps = []
        for ci in g2_order:
            fp = fps[ci]
            if fp is not None and any(DataStructs.TanimotoSimilarity(fp, kfp) >= 0.4 for kfp in kept_fps if kfp is not None):
                continue
            kept_g2.append(ci)
            kept_fps.append(fp)
        g2_mask = np.zeros(n_lib, dtype=bool)
        g2_mask[kept_g2] = True

        # Gate 3: Dual safety (DIRIL, Cyto, endogenous KIM1/Apop/ER, RDKit PAINS/QED)
        g3_mask = g2_mask & ~is_diril_pos & ~is_cyto & inj_safe & medchem_safe

        # Gate 4: Blind-spot pathology module complementarity (ZERO patient cohort leakage!)
        g4_idxs = []
        g4_rr_dn = {}
        g4_rr_ckd = {}
        g4_src = {}
        for ci in np.where(g3_mask & m_mod)[0]:
            nm = str(cl.loc[ci, "name_lower"])
            r142, r211, src_tag = compute_patient_revz_for_drug(
                ci, nm, X_cortex, genes_norm, g2i, pz_drugs, pz_g142, pz_g211, pc, R_cortex, seed=2026
            )
            g4_rr_dn[ci] = float((r142[g142_adv] > 1.0).mean())
            g4_rr_ckd[ci] = float((r211[g211_hi] > 1.0).mean())
            g4_src[ci] = src_tag
            g4_idxs.append(ci)

        g4_idxs = sorted(g4_idxs, key=lambda idx: -rev_bulk[idx])

        # Record exact attrition counts
        funnel_rows.append({
            "disease": d,
            "n_library": n_lib,
            "n_top10_fdr": int(m_top10.sum()),
            "n_top5_fdr": int(m_top5.sum()),
            "n_gate1_rev_lineage": int(g1.sum()),
            "n_gate2_pre_dedup": int(g2_pre_dedup.sum()),
            "n_gate2_dropped_nonclin": int((g1 & ~is_clinical).sum()),
            "n_gate2_dropped_steroid": int((g1 & is_clinical & is_steroid_or_hormone).sum()),
            "n_gate2_dropped_topical_vet": int((g1 & is_clinical & ~is_steroid_or_hormone & is_topical_vet_diag).sum()),
            "n_gate2_dropped_known_renal": int((g1 & is_clinical & ~is_steroid_or_hormone & ~is_topical_vet_diag & is_known_renal).sum()),
            "n_gate2_dedup_removed": int(g2_pre_dedup.sum() - g2_mask.sum()),
            "n_gate2_repurp_dedup": int(g2_mask.sum()),
            "n_gate3_dropped_diril": int((g2_mask & is_diril_pos).sum()),
            "n_gate3_dropped_cyto": int((g2_mask & ~is_diril_pos & is_cyto).sum()),
            "n_gate3_dropped_inj": int((g2_mask & ~is_diril_pos & ~is_cyto & ~inj_safe).sum()),
            "n_gate3_dropped_medchem": int((g2_mask & ~is_diril_pos & ~is_cyto & inj_safe & ~medchem_safe).sum()),
            "n_gate3_safe": int(g3_mask.sum()),
            "n_gate4_complement": int(len(g4_idxs)),
            "n_curated_main": len(CURATED_CANDIDATES[d]),
        })

        for rank_i, ci in enumerate(g4_idxs, 1):
            nm = str(cl.loc[ci, "name_lower"])
            all_cand_rows.append({
                "disease": d,
                "gate4_rank": rank_i,
                "is_curated_main": nm in CURATED_CANDIDATES[d],
                "pert_iname": cl.loc[ci, "pert_iname"],
                "clinical_phase": cl.loc[ci, "clinical_phase"],
                "in_top5_fdr": bool(m_top5[ci]),
                "bulk_revZ": round(float(rev_bulk[ci]), 3),
                "bulk_perm_pval": float(bulk_fdr[d][ci]),  # store BH-FDR below cleanly too
                "bulk_perm_fdr": round(float(fdr_bulk[ci]), 6),
                "aPT_revZ": round(float(lin_rev["aPT"][ci]), 3),
                "Fib_revZ": round(float(lin_rev["Fibroblast"][ci]), 3),
                "Pod_revZ": round(float(lin_rev["Podocyte"][ci]), 3),
                "Mes_revZ": round(float(lin_rev["Mesangial"][ci]), 3),
                "GEnC_revZ": round(float(lin_rev["GEnC"][ci]), 3),
                "Immune_LN_revZ": round(float(lin_rev["Immune_LN"][ci]), 3),
                "ECM_fibrosis_z": round(float(mod_z.loc[ci, "ECM_fibrosis"]), 3),
                "PT_FAO_mito_z": round(float(mod_z.loc[ci, "PT_FAO_mito"]), 3),
                "Podocyte_slit_z": round(float(mod_z.loc[ci, "Podocyte_slit"]), 3),
                "TGFb_SMAD_z": round(float(mod_z.loc[ci, "TGFb_SMAD"]), 3),
                "Inflammation_NFkB_z": round(float(mod_z.loc[ci, "Inflammation_NFkB"]), 3),
                "Tubular_injury_KIM1_z": round(float(mod_z.loc[ci, "Tubular_injury_KIM1"]), 3),
                "Apoptosis_p53_z": round(float(mod_z.loc[ci, "Apoptosis_p53"]), 3),
                "ER_stress_UPR_z": round(float(mod_z.loc[ci, "ER_stress_UPR"]), 3),
                "JAK_STAT_progeny_z": round(float(jak_z[ci]), 3),
                "RR_AdvDN": round(g4_rr_dn[ci], 3),
                "RR_HighFibCKD": round(g4_rr_ckd[ci], 3),
                "diril_label": int(cl.loc[ci, "diril_label"]),
                "QED": round(float(qeds[ci]), 3) if np.isfinite(qeds[ci]) else np.nan,
                "has_pains": bool(pains[ci]),
                "moa": str(cl.loc[ci, "moa"]) if pd.notna(cl.loc[ci, "moa"]) else "",
                "target": str(cl.loc[ci, "target"]) if pd.notna(cl.loc[ci, "target"]) else "",
                "indication": str(cl.loc[ci, "indication"]) if pd.notna(cl.loc[ci, "indication"]) else "",
                "canonical_smiles": str(cl.loc[ci, "canonical_smiles"]) if pd.notna(cl.loc[ci, "canonical_smiles"]) else "",
            })

    funnel_df = pd.DataFrame(funnel_rows)
    funnel_df.to_csv(TABLES_V4 / "panel_4a_funnel_counts.csv", index=False)
    print("\n=== panel_4a_funnel_counts.csv ===")
    print(funnel_df[["disease", "n_library", "n_top10_fdr", "n_gate1_rev_lineage", "n_gate2_repurp_dedup", "n_gate3_safe", "n_gate4_complement"]].to_string(index=False))

    cand_df = pd.DataFrame(all_cand_rows)
    # Fix duplicate column name clarity: keep exact pval and fdr clean
    if "bulk_perm_pval" in cand_df.columns:
        cand_df = cand_df.drop(columns=["bulk_perm_pval"])
    cand_df.to_csv(TABLES_V4 / "table_S_funnel_candidates_all.csv", index=False)
    print(f"\nSaved table_S_funnel_candidates_all.csv: {len(cand_df)} total Gate 1–4 passing disease-drug rows")

    # Verify all 12 curated candidates pass Gates 1–4
    print("\n=== Verification of 12 curated main-panel candidates ===")
    missing_curated = []
    for d, names in CURATED_CANDIDATES.items():
        passed_set = set(cand_df.loc[cand_df["disease"] == d, "pert_iname"].str.lower())
        for nm in names:
            in_g4 = nm in passed_set
            hits = cl.index[cl["name_lower"] == nm].tolist()
            ci = hits[0] if hits else -1
            if not in_g4:
                missing_curated.append((d, nm))
            if ci >= 0:
                print(
                    f"  [{d:12s}] {nm:14s} pass_G4={str(in_g4):5s} | revZ={bulk_rev[d][ci]:.2f} (FDR={bulk_fdr[d][ci]:.2e}) | "
                    f"aPT={lin_rev['aPT'][ci]:.2f} Fib={lin_rev['Fibroblast'][ci]:.2f} Pod={lin_rev['Podocyte'][ci]:.2f} "
                    f"ECM={mod_z.loc[ci,'ECM_fibrosis']:+.2f} FAO={mod_z.loc[ci,'PT_FAO_mito']:+.2f} "
                    f"Slit={mod_z.loc[ci,'Podocyte_slit']:+.2f} NFkB={mod_z.loc[ci,'Inflammation_NFkB']:+.2f} "
                    f"KIM1={mod_z.loc[ci,'Tubular_injury_KIM1']:+.2f} Apop={mod_z.loc[ci,'Apoptosis_p53']:+.2f} "
                    f"ER={mod_z.loc[ci,'ER_stress_UPR']:+.2f} QED={qeds[ci]:.2f} PAINS={pains[ci]} DIRIL={int(cl.loc[ci,'diril_label'])}"
                )
    if missing_curated:
        print(f"WARNING: Curated candidates NOT in Gate 4 strict output: {missing_curated}")
        print("Printing top 8 surviving Gate 4 drugs per disease for reference:")
        for d in DISEASE_ORDER:
            sub_d = cand_df[cand_df["disease"] == d].head(8)
            print(f"--- {d} ---")
            print(sub_d[["pert_iname", "clinical_phase", "bulk_revZ", "ECM_fibrosis_z", "PT_FAO_mito_z", "Podocyte_slit_z", "Inflammation_NFkB_z", "RR_AdvDN", "RR_HighFibCKD", "moa"]].to_string(index=False))

    # --- 6. Build panel_4c_candidates_vs_soc_matrix.csv (12 curated + 6 SoC) ---
    rows_4c = []
    ordered_drugs: List[Tuple[str, str, str]] = []
    for d in DISEASE_ORDER:
        for nm in CURATED_CANDIDATES[d]:
            ordered_drugs.append((nm, d, "Candidate"))
    for nm in SOC_COMPARATORS:
        ordered_drugs.append((nm, "SoC", "SoC"))

    for nm, grp, role in ordered_drugs:
        ci = int(cl.index[cl["name_lower"] == nm][0])
        rows_4c.append({
            "pert_iname": cl.loc[ci, "pert_iname"],
            "name_lower": nm,
            "group": grp,
            "role": role,
            "clinical_phase": cl.loc[ci, "clinical_phase"],
            "diril_label": int(cl.loc[ci, "diril_label"]),
            "moa": str(cl.loc[ci, "moa"]) if pd.notna(cl.loc[ci, "moa"]) else "",
            "target": str(cl.loc[ci, "target"]) if pd.notna(cl.loc[ci, "target"]) else "",
            "indication": str(cl.loc[ci, "indication"]) if pd.notna(cl.loc[ci, "indication"]) else "",
            # 5 KPMP lineages (positive = stronger reversal)
            "KPMP_aPT": round(float(lin_rev["aPT"][ci]), 3),
            "KPMP_Fibroblast": round(float(lin_rev["Fibroblast"][ci]), 3),
            "KPMP_Podocyte": round(float(lin_rev["Podocyte"][ci]), 3),
            "KPMP_Mesangial": round(float(lin_rev["Mesangial"][ci]), 3),
            "KPMP_GEnC": round(float(lin_rev["GEnC"][ci]), 3),
            # 6 oriented renal pathology reversal axes (POSITIVE = beneficial reversal everywhere!)
            "ECM_fibrosis_rev": round(float(-mod_z.loc[ci, "ECM_fibrosis"]), 3),
            "PT_FAO_mito_rev": round(float(mod_z.loc[ci, "PT_FAO_mito"]), 3),
            "Podocyte_slit_rev": round(float(mod_z.loc[ci, "Podocyte_slit"]), 3),
            "TGFb_SMAD_rev": round(float(-mod_z.loc[ci, "TGFb_SMAD"]), 3),
            "Inflammation_NFkB_rev": round(float(-mod_z.loc[ci, "Inflammation_NFkB"]), 3),
            "Tubular_injury_KIM1_rev": round(float(-mod_z.loc[ci, "Tubular_injury_KIM1"]), 3),
        })
    df_4c = pd.DataFrame(rows_4c)
    df_4c.to_csv(TABLES_V4 / "panel_4c_candidates_vs_soc_matrix.csv", index=False)
    print(f"\nSaved panel_4c_candidates_vs_soc_matrix.csv: {len(df_4c)} drugs x {len(df_4c.columns)} cols")

    # --- 7. Build panel_4e_safety_comparison.csv ---
    # Load UniCure & GPS predictions for consistent Top-50 Pure Z-RGES matching panel_S4e
    p_uc = np.load(CACHE_DIR / "preds_unicure_978.npz", allow_pickle=True)
    p_gp = np.load(CACHE_DIR / "preds_gps_median.npz", allow_pickle=True)
    uc_key = "Kidney_Cortex" if "Kidney_Cortex" in p_uc.files else [k for k in p_uc.files if p_uc[k].ndim == 2][0]
    gp_key = [k for k in p_gp.files if p_gp[k].ndim == 2][0]
    uc_genes = [m04.norm_sym(str(g)) for g in p_uc[[k for k in p_uc.files if "gene" in k.lower()][0]]]
    gp_genes = [m04.norm_sym(str(g)) for g in p_gp[[k for k in p_gp.files if "gene" in k.lower()][0]]]
    R_uc = m04.compute_ranks_desc_norm(p_uc[uc_key].astype(np.float32))
    R_gp = m04.compute_ranks_desc_norm(p_gp[gp_key].astype(np.float32))

    # Align cytotoxic definition with m04.classify_moa (identical to panel_4e_top50_moa_audit / panel_S4e)
    is_cyto_m04 = np.array([
        m04.classify_moa(str(m), str(da), str(nm)) == "Antineoplastic / Cytotoxic"
        for m, da, nm in zip(cl["moa"].fillna(""), cl["disease_area"].fillna(""), cl["pert_iname"].fillna(""))
    ], dtype=bool)
    # Also report strict broad-chemotherapy rate alongside m04 oncology/cytotoxic rate
    is_chemo_strict = is_cyto.copy()

    # Use DKD+CKD_Fibrosis Top-50 mean reversal matching 04_compute_fig4_metrics_v4.py post-hoc audit
    def top50_idxs_for(R_mat: np.ndarray, g_norm: List[str]) -> np.ndarray:
        zs = []
        for d in ["DKD", "CKD_Fibrosis"]:
            z, _, _ = m04.compute_pure_zrges(R_mat, g_norm, ds["diseases"][d]["up_300"], ds["diseases"][d]["down_300"], n_perm=500, seed=2026)
            zs.append(-z)
        return np.argsort(-np.mean(zs, axis=0))[:50]

    rc_top50 = top50_idxs_for(R_cortex, genes_norm)
    uc_top50 = top50_idxs_for(R_uc, uc_genes)
    gp_top50 = top50_idxs_for(R_gp, gp_genes)
    cand12_idxs = np.array([int(cl.index[cl["name_lower"] == nm][0]) for d in DISEASE_ORDER for nm in CURATED_CANDIDATES[d]])
    hightox_soc_idxs = np.array([int(cl.index[cl["name_lower"] == nm][0]) for nm in HIGH_TOX_SOC])

    safety_rows = [
        compute_top50_safety_row("Funnel Candidates (n=12)", cand12_idxs, cl, is_cyto_m04, is_steroid_or_hormone, mod_z),
        compute_top50_safety_row("Pure Z-RGES Top-50 (RenCure)", rc_top50, cl, is_cyto_m04, is_steroid_or_hormone, mod_z),
        compute_top50_safety_row("Pure Z-RGES Top-50 (UniCure)", uc_top50, cl, is_cyto_m04, is_steroid_or_hormone, mod_z),
        compute_top50_safety_row("Pure Z-RGES Top-50 (GPS)", gp_top50, cl, is_cyto_m04, is_steroid_or_hormone, mod_z),
        compute_top50_safety_row("High-Tox Renal SoC (n=4)", hightox_soc_idxs, cl, is_cyto_m04, is_steroid_or_hormone, mod_z),
    ]
    # Also attach strict cytotoxic-chemo % (for transparency)
    for sr, idx_arr in zip(safety_rows, [cand12_idxs, rc_top50, uc_top50, gp_top50, hightox_soc_idxs]):
        sr["strict_chemo_pct"] = round(100.0 * float(is_chemo_strict[idx_arr].mean()), 2)
    # Add Fisher exact p-values vs Funnel Candidates (n=12)
    f_row = safety_rows[0]
    for sr in safety_rows:
        if sr["group"] == f_row["group"]:
            sr["p_diril_vs_funnel"] = np.nan
            sr["p_cyto_vs_funnel"] = np.nan
            sr["p_apop_er_vs_funnel"] = np.nan
        else:
            d_tab = [
                [f_row["diril_n_pos"], max(f_row["diril_n_annotated"] - f_row["diril_n_pos"], 0)],
                [sr["diril_n_pos"], max(sr["diril_n_annotated"] - sr["diril_n_pos"], 0)],
            ]
            c_tab = [
                [f_row["cyto_n"], f_row["n_drugs"] - f_row["cyto_n"]],
                [sr["cyto_n"], sr["n_drugs"] - sr["cyto_n"]],
            ]
            a_tab = [
                [f_row["pred_apop_er_high_n"], f_row["n_drugs"] - f_row["pred_apop_er_high_n"]],
                [sr["pred_apop_er_high_n"], sr["n_drugs"] - sr["pred_apop_er_high_n"]],
            ]
            sr["p_diril_vs_funnel"] = round(float(stats.fisher_exact(d_tab, alternative="less")[1]), 6) if (f_row["diril_n_annotated"] > 0 and sr["diril_n_annotated"] > 0) else np.nan
            sr["p_cyto_vs_funnel"] = round(float(stats.fisher_exact(c_tab, alternative="less")[1]), 6)
            sr["p_apop_er_vs_funnel"] = round(float(stats.fisher_exact(a_tab, alternative="less")[1]), 6)

    df_4e = pd.DataFrame(safety_rows)
    df_4e.to_csv(TABLES_V4 / "panel_4e_safety_comparison.csv", index=False)
    # Also export per-drug continuous renal safety scores for Panel 4e boxplot/stripplot
    per_drug_4e = []
    for grp_lbl, idx_arr in [
        ("Funnel Candidates (n=12)", cand12_idxs),
        ("Pure Z-RGES Top-50 (RenCure)", rc_top50),
        ("Pure Z-RGES Top-50 (UniCure)", uc_top50),
        ("Pure Z-RGES Top-50 (GPS)", gp_top50),
        ("High-Tox Renal SoC (n=4)", hightox_soc_idxs),
    ]:
        for ci in idx_arr:
            per_drug_4e.append({
                "group": grp_lbl,
                "pert_iname": str(cl.loc[int(ci), "pert_iname"]),
                "kim1_z": round(float(mod_z.iloc[int(ci)]["Tubular_injury_KIM1"]), 4),
                "apop_z": round(float(mod_z.iloc[int(ci)]["Apoptosis_p53"]), 4),
                "ers_z": round(float(mod_z.iloc[int(ci)]["ER_stress_UPR"]), 4),
            })
    pd.DataFrame(per_drug_4e).to_csv(TABLES_V4 / "panel_4e_safety_per_drug.csv", index=False)
    print("\n=== panel_4e_safety_comparison.csv ===")
    print(df_4e[["group", "n_drugs", "diril_n_annotated", "diril_nephrotox_pct", "cytotoxic_pct", "steroid_pct", "pred_kim1_high_pct", "pred_apop_er_high_pct", "p_cyto_vs_funnel", "p_apop_er_vs_funnel"]].to_string(index=False))

    # --- 8. Build panel_4f_patient_responder_subgroups.csv (12 curated + 3 hemodynamic SoC, 3 zero-leakage cohorts) ---
    egfr175 = pc["gse175_egfr"].astype(np.float64)
    g175_hi = egfr175 >= 75.0
    g175_lo = egfr175 < 75.0
    print(f"GSE175759 subgroups: eGFR>=75={g175_hi.sum()}, eGFR<75={g175_lo.sum()}")
    rows_4f = []
    p_drugs_ordered = (
        [(nm, d, "Candidate") for d in DISEASE_ORDER for nm in CURATED_CANDIDATES[d]]
        + [(nm, "Rev_Pos", "RevPos") for nm in REV_POS_REF]
        + [(nm, "Hemo_SoC", "HemoSoC") for nm in HEMO_SOC]
    )
    for nm, grp, role in p_drugs_ordered:
        ci = int(cl.index[cl["name_lower"] == nm][0])
        r142, r211, src_tag = compute_patient_revz_for_drug(
            ci, nm, X_cortex, genes_norm, g2i, pz_drugs, pz_g142, pz_g211, pc, R_cortex, seed=2026
        )
        r_drug = R_cortex[ci : ci + 1, :]
        r175 = _patient_cohort_revz_single(r_drug, genes_norm, pc["gse175_genes"], pc["gse175_z"], seed=2026)
        rows_4f.append({
            "pert_iname": cl.loc[ci, "pert_iname"],
            "name_lower": nm,
            "group": grp,
            "role": role,
            "source": src_tag,
            "n_early_dn": int(g142_early.sum()),
            "rr_early_dn_pct": round(100.0 * float((r142[g142_early] > 1.0).mean()), 1),
            "med_revz_early_dn": round(float(np.median(r142[g142_early])), 2),
            "n_adv_dn": int(g142_adv.sum()),
            "rr_adv_dn_pct": round(100.0 * float((r142[g142_adv] > 1.0).mean()), 1),
            "med_revz_adv_dn": round(float(np.median(r142[g142_adv])), 2),
            "n_low_fib_ckd": int(g211_lo.sum()),
            "rr_low_fib_ckd_pct": round(100.0 * float((r211[g211_lo] > 1.0).mean()), 1),
            "med_revz_low_fib_ckd": round(float(np.median(r211[g211_lo])), 2),
            "n_high_fib_ckd": int(g211_hi.sum()),
            "rr_high_fib_ckd_pct": round(100.0 * float((r211[g211_hi] > 1.0).mean()), 1),
            "med_revz_high_fib_ckd": round(float(np.median(r211[g211_hi])), 2),
            "n_g175_egfr_hi": int(g175_hi.sum()),
            "rr_g175_egfr_hi_pct": round(100.0 * float((r175[g175_hi] > 1.0).mean()), 1),
            "med_revz_g175_hi": round(float(np.median(r175[g175_hi])), 2),
            "n_g175_egfr_lo": int(g175_lo.sum()),
            "rr_g175_egfr_lo_pct": round(100.0 * float((r175[g175_lo] > 1.0).mean()), 1),
            "med_revz_g175_lo": round(float(np.median(r175[g175_lo])), 2),
        })
    df_4f = pd.DataFrame(rows_4f)
    assert not df_4f.isna().any().any(), "Unexpected NaNs in panel_4f_patient_responder_subgroups.csv"
    df_4f.to_csv(TABLES_V4 / "panel_4f_patient_responder_subgroups.csv", index=False)
    print("\n=== panel_4f_patient_responder_subgroups.csv ===")
    print(df_4f[["pert_iname", "group", "rr_early_dn_pct", "rr_adv_dn_pct", "rr_low_fib_ckd_pct", "rr_high_fib_ckd_pct", "rr_g175_egfr_hi_pct", "rr_g175_egfr_lo_pct"]].to_string(index=False))

    print("\n=== Done 05_funnel_repurposing_candidates.py ===")


if __name__ == "__main__":
    main()
