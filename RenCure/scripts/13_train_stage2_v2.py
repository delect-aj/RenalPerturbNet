#!/usr/bin/env python3
"""RenCure-v2 Step 3: Stage 2 Four-Tier Parameter-Locked Anti-Collapse Transfer Training.

Implements Section 3.1 of RenCure_v2_Model_Adjustment_Plan.md:
  - Reuses frozen/anchored 978-LM Stage 1 checkpoints (stage1_fulllincs_seed42..46.pt).
  - Exact quantile_align_to_ref + tstat P0 alignment matching 07_train_stage2 & 03_run_model_inference.
  - Four-tier parameter lock (RenalTransferModelV2) with 100% coverage assertion & frozen core.mu_ema.
  - Curated non-cytotoxic LINCS replay pool (1:1 batch ratio) with batch-centered
    L_rel^centered + L_kd^centered against frozen Stage 1 teacher.
  - Batch gene-column-centered cosine + pairwise ranking loss (L_centered_rank) on RPTEC.
  - Full-validation early stopping with disjoint held-out clinical panel gate (pairwise_r < 0.70).
"""

from __future__ import annotations

import copy
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
RENCURE_ROOT = ROOT / "RenCure"
CKPT_DIR = RENCURE_ROOT / "outputs/checkpoints"
OUT_TABLES = RENCURE_ROOT / "outputs/tables"
OUT_TABLES.mkdir(parents=True, exist_ok=True)
RPTEC_DIR = ROOT / "data/processed/human_kidney_perturb"
LINCS_DIR = ROOT / "data/processed/lincs_clean"
PROC_GTEX_DIR = ROOT / "data/processed/gse92743_gtex_paired"
BENCH_CACHE = ROOT / "results/benchmark/cache"
RENCURE_CACHE = RENCURE_ROOT / "cache"
RENALKB_RAW = Path("/public/home/dongb/agent/renalkb/store/annotations/raw")

sys.path.insert(0, str(RENCURE_ROOT))
from scripts.model import (
    GTExCellStateEncoder,
    RenalPerturbNetCore,
    RenalTransferModelV2,
    ReversePlatformCalibrator,
    StageAConfig,
)

SEEDS = [42, 43, 44, 45, 46]
CYTOTOXIC_RE = re.compile(
    r"tubulin|microtubule|topoisomerase|dna\s*(?:intercal|alkylat|synthesis|polymerase|crosslink|damage)|"
    r"mitotic|aurora|plk|kinesin|cdk|proteasome|hsp90|alkylating|antimetabolite|anthracycline|"
    r"vinca|taxane|platinum|camptothecin|cytotoxic|antineoplastic",
    re.IGNORECASE,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def row_pearson_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    num = np.sum(ac * bc, axis=1)
    den = np.sqrt(np.sum(ac * ac, axis=1) * np.sum(bc * bc, axis=1))
    return np.where(den > 1e-12, num / den, np.nan)


def col_centered_row_pearson_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    return row_pearson_np(ac, bc)


def mean_pairwise_cos_np(x: np.ndarray) -> float:
    xn = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    sim = xn @ xn.T
    mask = ~np.eye(sim.shape[0], dtype=bool)
    return float(sim[mask].mean())


def offset_ratio_np(x: np.ndarray) -> float:
    mean_norm = float(np.linalg.norm(x.mean(axis=0)))
    res_norm = float(np.linalg.norm(x - x.mean(axis=0, keepdims=True), axis=1).mean())
    return mean_norm / max(res_norm, 1e-8)


def moa_spearman_retention_np(x_s2: np.ndarray, x_s1: np.ndarray) -> float:
    c2 = x_s2 - x_s2.mean(axis=0, keepdims=True)
    c1 = x_s1 - x_s1.mean(axis=0, keepdims=True)
    u2 = c2 / np.maximum(np.linalg.norm(c2, axis=1, keepdims=True), 1e-12)
    u1 = c1 / np.maximum(np.linalg.norm(c1, axis=1, keepdims=True), 1e-12)
    iu = np.triu_indices(len(x_s2), k=1)
    rho = spearmanr((u2 @ u2.T)[iu], (u1 @ u1.T)[iu]).statistic
    return float(rho) if np.isfinite(rho) else 0.0


def quantile_align_to_ref(X: np.ndarray, ref_profile: np.ndarray) -> np.ndarray:
    ref_sorted = np.sort(ref_profile.astype(np.float32))
    out = np.empty_like(X, dtype=np.float32)
    for i in range(len(X)):
        order = np.argsort(X[i])
        out[i, order] = ref_sorted
    return out


def compute_p0_tstat(xl1_raw: np.ndarray, p0_cache: dict) -> np.ndarray:
    W_p0 = np.concatenate([p0_cache["W_progeny"], p0_cache["W_collectri"]], axis=1).astype(np.float32)
    p0_mean = p0_cache["p0_mean"].ravel().astype(np.float32)
    p0_std = np.maximum(p0_cache["p0_std"].ravel().astype(np.float32), 1e-6)
    Wc = W_p0 - W_p0.mean(axis=0, keepdims=True)
    Wc_norm = np.maximum(np.linalg.norm(Wc, axis=0, keepdims=True), 1e-12)
    Xc = xl1_raw - xl1_raw.mean(axis=1, keepdims=True)
    Xc_norm = np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    r = np.clip((Xc @ Wc) / (Xc_norm @ Wc_norm), -0.999999, 0.999999)
    tstat = r * np.sqrt(976.0 / np.maximum(1.0 - r * r, 1e-12))
    return np.clip((tstat - p0_mean[None, :]) / p0_std[None, :], -10.0, 10.0).astype(np.float32)


def build_aligned_rptec_inputs(
    x0_978: np.ndarray,
    mask_978: np.ndarray,
    ck1: dict,
    cb: dict,
    gtex_kid_mean: np.ndarray,
    gtex_enc: GTExCellStateEncoder,
    rev_cal: ReversePlatformCalibrator,
    p0_cache: dict,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Exact quantile + ReversePlatformCalibrator + tstat P0 alignment matching 07 & 03."""
    rm = cb["rna_mean"].ravel().astype(np.float32)
    rs = np.maximum(cb["rna_std"].ravel().astype(np.float32), 1e-6)
    lm = cb["l1_mean"].ravel().astype(np.float32)
    ls = np.maximum(cb["l1_std"].ravel().astype(np.float32), 1e-6)
    lv = cb["lm_valid"].ravel().astype(np.float32)

    x_raw = x0_978.copy().astype(np.float32)
    x_raw[:, ~mask_978] = rm[~mask_978]
    x_q = quantile_align_to_ref(x_raw, gtex_kid_mean)
    x_q[:, ~mask_978] = rm[~mask_978]

    r_raw = float(np.corrcoef(x_raw[:, mask_978].mean(0), gtex_kid_mean[mask_978])[0, 1])
    r_q = float(np.corrcoef(x_q[:, mask_978].mean(0), gtex_kid_mean[mask_978])[0, 1])
    m_raw, s_raw = float(x_raw[:, mask_978].mean()), float(x_raw[:, mask_978].std())
    m_kid, s_kid = float(gtex_kid_mean[mask_978].mean()), float(gtex_kid_mean[mask_978].std())
    use_q = (abs(m_raw - m_kid) > 0.75 or abs(s_raw - s_kid) > 0.75) and (r_q >= r_raw - 0.03)
    x_use = x_q if use_q else x_raw

    x0_z = np.clip((x_use - rm[None, :]) / rs[None, :], -10.0, 10.0) * lv[None, :]
    with torch.no_grad():
        xz_t = torch.from_numpy(x0_z).to(device)
        lm_t = torch.from_numpy(lv).to(device)
        h_gtex = gtex_enc.encode(xz_t).cpu().numpy().astype(np.float32)
        x0_l1_z = (rev_cal(xz_t) * lm_t).cpu().numpy().astype(np.float32)
    x0_l1_raw = x0_l1_z * ls[None, :] + lm[None, :]
    x0_l1_raw[:, lv < 0.5] = ck1["x0_mean"].ravel().astype(np.float32)[lv < 0.5]

    x0_m = ck1["x0_mean"].ravel().astype(np.float32)
    x0_s = np.maximum(ck1["x0_std"].ravel().astype(np.float32), 1e-6)
    x0_norm = np.clip((x0_l1_raw - x0_m[None, :]) / x0_s[None, :], -10.0, 10.0).astype(np.float32)
    p0 = compute_p0_tstat(x0_l1_raw, p0_cache)
    return {"x0_norm": x0_norm, "p0": p0, "h_gtex": h_gtex}


def build_curated_replay_and_heldout(
    rptec_obs: pd.DataFrame,
    split: dict,
    fp_cache: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rep_drugs = pd.read_csv(RENALKB_RAW / "repurposing_drugs.txt", sep="\t", comment="!")
    rep_samples = pd.read_csv(RENALKB_RAW / "repurposing_samples.txt", sep="\t", comment="!")
    rep_samples["ik14"] = rep_samples["InChIKey"].astype(str).str.slice(0, 14)
    rep_m = rep_samples[["ik14", "pert_iname"]].dropna().drop_duplicates("ik14").merge(
        rep_drugs, on="pert_iname", how="left"
    )
    moa_str = rep_m["moa"].fillna("").astype(str) + " " + rep_m["disease_area"].fillna("").astype(str)
    is_cyto = moa_str.str.contains(CYTOTOXIC_RE)
    is_clinical = rep_m["clinical_phase"].fillna("").astype(str).str.contains("Launched|Phase", case=False)
    curated_ik14 = set(rep_m.loc[(~is_cyto) & is_clinical, "ik14"].tolist())

    val_test_idx = list(split["val_idx"]) + list(split["test_idx"])
    rptec_excl = set(rptec_obs.iloc[val_test_idx]["inchikey_14"].astype(str).tolist())
    curated_ik14 = curated_ik14 - rptec_excl

    lk = pd.read_parquet(LINCS_DIR / "lincs_kidney_obs.parquet")
    lk = lk[lk["cell_id"].isin(["HA1E", "NKDBA"]) & (lk["time_h"] >= 20.0)].copy()
    lk = lk[lk["inchikey_14"].isin(curated_ik14)].copy()
    lk["dose_dist"] = np.abs(lk["dose_uM"] - 10.0)
    lk = lk.sort_values("dose_dist").drop_duplicates("inchikey_14").reset_index(drop=True)

    smi_to_idx = {str(s): i for i, s in enumerate(fp_cache["smiles"])}
    ecfp_all = fp_cache["ecfp4"]
    rows_ecfp, rows_dose = [], []
    for _, r in lk.iterrows():
        s = str(r["canonical_smiles"])
        if s in smi_to_idx:
            rows_ecfp.append(ecfp_all[smi_to_idx[s]])
            rows_dose.append(float(np.clip(r["dose_uM"], 0.1, 10.0)))

    rows_ecfp = np.asarray(rows_ecfp, dtype=np.float32)
    rows_dose = np.asarray(rows_dose, dtype=np.float32)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(rows_ecfp))
    n_ho = min(200, max(100, int(0.20 * len(perm))))
    ho_idx = perm[:n_ho]
    rep_idx = perm[n_ho:]
    print(f"[Curated Replay] total={len(perm)} non-cytotoxic clinical drugs -> replay={len(rep_idx)}, heldout_clinical={len(ho_idx)}", flush=True)
    return rows_ecfp[rep_idx], rows_dose[rep_idx], rows_ecfp[ho_idx], rows_dose[ho_idx]


def rptec_supervised_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask_t: torch.Tensor,
    W_prog_t: torch.Tensor,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    pm = pred[:, mask_t]
    tm = target[:, mask_t]
    B, G = tm.shape
    k = max(1, int(0.10 * G))
    abs_t = tm.abs()
    thresh = torch.topk(abs_t, k, dim=1).values[:, -1:].detach()
    gw = torch.where(abs_t >= thresh, 3.0, 1.0)
    sl1 = (F.smooth_l1_loss(pm, tm, beta=0.5, reduction="none") * gw).mean(dim=1)

    pc = pm - pm.mean(dim=1, keepdim=True)
    tc = tm - tm.mean(dim=1, keepdim=True)
    row_cos = F.cosine_similarity(pc, tc, dim=1, eps=1e-8)

    p_full = pred * mask_t.float().unsqueeze(0)
    t_full = target * mask_t.float().unsqueeze(0)
    pp = p_full @ W_prog_t
    tp = t_full @ W_prog_t
    pp_c = pp - pp.mean(dim=1, keepdim=True)
    tp_c = tp - tp.mean(dim=1, keepdim=True)
    prog_cos = F.cosine_similarity(pp_c, tp_c, dim=1, eps=1e-8)

    per_sample = sl1 + 0.50 * (1.0 - row_cos) + 0.25 * (1.0 - prog_cos)
    return (per_sample * sample_weights).sum() / sample_weights.sum().clamp(min=1e-6)


def centered_ranking_loss(pred: torch.Tensor, target: torch.Tensor, mask_t: torch.Tensor) -> torch.Tensor:
    pm = pred[:, mask_t]
    tm = target[:, mask_t]
    pc = pm - pm.mean(dim=0, keepdim=True)
    tc = tm - tm.mean(dim=0, keepdim=True)
    col_row_cos = F.cosine_similarity(pc, tc, dim=1, eps=1e-8).mean()
    pn = F.normalize(pc, dim=1, eps=1e-8)
    tn = F.normalize(tc, dim=1, eps=1e-8)
    B = pm.shape[0]
    eye = torch.eye(B, device=pm.device, dtype=torch.bool)
    sim_loss = F.mse_loss((pn @ pn.T)[~eye], (tn @ tn.T)[~eye])
    return (1.0 - col_row_cos) + 0.50 * sim_loss


def train_one_seed(
    seed: int,
    rptec_obs: pd.DataFrame,
    split: dict,
    x0_978: np.ndarray,
    dx_978: np.ndarray,
    mask_978: np.ndarray,
    mol_rptec: dict,
    replay_ecfp: np.ndarray,
    replay_dose: np.ndarray,
    ho_ecfp: np.ndarray,
    ho_dose: np.ndarray,
    gtex_kid_mean: np.ndarray,
    gtex_enc: GTExCellStateEncoder,
    rev_cal: ReversePlatformCalibrator,
    p0_cache: dict,
    W_prog_np: np.ndarray,
    device: torch.device,
) -> Dict:
    set_seed(seed)
    rng = np.random.default_rng(seed)

    ck1 = torch.load(CKPT_DIR / f"stage1_fulllincs_seed{seed}.pt", map_location="cpu", weights_only=False)
    cb = torch.load(CKPT_DIR / f"stageB_gse92743_b1b2_seed{seed}.pt", map_location="cpu", weights_only=False)
    sd1 = ck1["state_dict"]
    core1 = RenalPerturbNetCore(
        StageAConfig(**ck1["cfg"]),
        cell_centroids=ck1["cell_centroids"],
        coexpr_basis=sd1["coexpr_basis"].numpy(),
        grn_prior=sd1["grn_prior"].numpy(),
    ).to(device)
    core1.load_state_dict(sd1, strict=True)
    core1.eval()
    for p in core1.parameters():
        p.requires_grad = False

    aligned = build_aligned_rptec_inputs(x0_978, mask_978, ck1, cb, gtex_kid_mean, gtex_enc, rev_cal, p0_cache, device)

    ik_map = {str(k): i for i, k in enumerate(mol_rptec["inchikey_14"])}
    smi_map = {str(s): i for i, s in enumerate(mol_rptec["smiles"])}
    ik_idx = np.array([ik_map[str(k)] for k in rptec_obs["inchikey_14"]], dtype=np.int64)
    smi_idx = np.array([smi_map[str(s)] for s in rptec_obs["canonical_smiles"]], dtype=np.int64)
    dose = rptec_obs["dose_uM"].to_numpy(dtype=np.float32)
    time_h = rptec_obs["time_h"].to_numpy(dtype=np.float32)

    tr_rows = np.array(split["train_idx"], dtype=np.int64)
    va_rows = np.array(split["val_idx"], dtype=np.int64)
    te_rows = np.array(split["test_idx"], dtype=np.int64)

    l2_all = np.linalg.norm(dx_978[:, mask_978], axis=1)
    q90 = float(np.quantile(l2_all[tr_rows], 0.90))
    sw_all = np.where(l2_all > q90, 0.35, 1.0).astype(np.float32)

    rptec_x0_mean = aligned["x0_norm"][tr_rows].mean(axis=0, keepdims=True).astype(np.float32)
    rptec_p0_mean = aligned["p0"][tr_rows].mean(axis=0, keepdims=True).astype(np.float32)
    rptec_hg_mean = aligned["h_gtex"][tr_rows].mean(axis=0, keepdims=True).astype(np.float32)

    panel_npz = np.load(BENCH_CACHE / "cell_specificity_panel.npz", allow_pickle=True)
    hg_cache = np.load(RENCURE_CACHE / "gtex_cell_context_cache.npz", allow_pickle=True)
    cnames = panel_npz["cell_names"].astype(str).tolist()
    ha1e_i = cnames.index("HA1E")
    x0_m = ck1["x0_mean"].ravel().astype(np.float32)
    x0_s = np.maximum(ck1["x0_std"].ravel().astype(np.float32), 1e-6)
    ha1e_x0_norm = np.clip((panel_npz["basal_X0_l3_978"][ha1e_i : ha1e_i + 1].astype(np.float32) - x0_m[None, :]) / x0_s[None, :], -10.0, 10.0).astype(np.float32)
    ha1e_p0 = p0_cache["panel_p0"][ha1e_i : ha1e_i + 1].astype(np.float32)
    ha1e_hg = hg_cache["panel_hg"][ha1e_i : ha1e_i + 1].astype(np.float32)

    unimol_r = torch.from_numpy(mol_rptec["emb_512"].astype(np.float32)).to(device)
    ecfp4_r = torch.from_numpy(mol_rptec["ecfp4"].astype(np.float32)).to(device)
    rdkit_r = torch.from_numpy(mol_rptec["rdkit_z"].astype(np.float32)).to(device)
    dx_t_all = torch.from_numpy(dx_978.astype(np.float32)).to(device)
    sw_t_all = torch.from_numpy(sw_all).to(device)
    mask_t = torch.from_numpy(mask_978.astype(bool)).to(device)
    W_prog_t = torch.from_numpy(W_prog_np.astype(np.float32)).to(device)

    rep_ecfp_t = torch.from_numpy(replay_ecfp).to(device)
    rep_dose_t = torch.from_numpy(replay_dose).to(device)
    ho_ecfp_t = torch.from_numpy(ho_ecfp).to(device)
    ho_dose_t = torch.from_numpy(ho_dose).to(device)

    x0_rptec_t = torch.from_numpy(rptec_x0_mean).to(device)
    p0_rptec_t = torch.from_numpy(rptec_p0_mean).to(device)
    hg_rptec_t = torch.from_numpy(rptec_hg_mean).to(device)
    x0_ha1e_t = torch.from_numpy(ha1e_x0_norm).to(device)
    p0_ha1e_t = torch.from_numpy(ha1e_p0).to(device)
    hg_ha1e_t = torch.from_numpy(ha1e_hg).to(device)

    with torch.no_grad():
        N_ho = len(ho_ecfp)
        z_uni = torch.zeros((N_ho, 512), device=device)
        z_rdk = torch.zeros((N_ho, 20), device=device)
        t24 = torch.full((N_ho,), 24.0, device=device)
        ho_s1_pred = core1(
            z_uni, ho_ecfp_t, z_rdk, ho_dose_t, t24,
            x0_rptec_t.expand(N_ho, -1), p0_rptec_t.expand(N_ho, -1), h_gtex=hg_rptec_t.expand(N_ho, -1),
        )["dx_hat"].cpu().numpy()

    model = RenalTransferModelV2(core1, adapter_rank=16, adapter_dropout=0.15, freeze_tier0=True).to(device)
    mu_ema_init = model.core.mu_ema.detach().clone()
    tiers = model.split_four_tier_params()
    t1_named, t2_named, t3_named = tiers["tier1"], tiers["tier2"], tiers["tier3"]
    t1_anchor = {n: p.detach().clone() for n, p in t1_named}
    t2_anchor = {n: p.detach().clone() for n, p in t2_named}

    # Exact Section 3.1.1 learning rates + gentle Tier-3 calibration (allows beta_gene to cancel L1000->RNAseq offset)
    optimizer = torch.optim.AdamW([
        {"params": [p for _, p in t1_named], "lr": 5e-6, "weight_decay": 1e-2},
        {"params": [p for _, p in t2_named], "lr": 1e-5, "weight_decay": 1e-2},
        {"params": [p for _, p in t3_named], "lr": 3e-4, "weight_decay": 1e-3},
    ])
    max_epochs = 80
    patience = 18
    batch_size = 128
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)

    alpha_rel = 0.40
    alpha_kd = 0.25
    alpha_rank = 0.35
    w_l2sp_t1 = 0.75
    w_l2sp_t2 = 0.35
    w_gamma = 0.03
    lam_beta = 0.02
    lam_ad = 0.03

    @torch.no_grad()
    def eval_rptec(rows: np.ndarray) -> np.ndarray:
        model.eval()
        preds = []
        for s in range(0, len(rows), 256):
            rr = rows[s : s + 256]
            ik_t = torch.from_numpy(ik_idx[rr]).to(device)
            smi_t = torch.from_numpy(smi_idx[rr]).to(device)
            p = model(
                unimol_r[ik_t], ecfp4_r[smi_t], rdkit_r[smi_t],
                torch.from_numpy(dose[rr]).to(device),
                torch.from_numpy(time_h[rr]).to(device),
                torch.from_numpy(aligned["x0_norm"][rr]).to(device),
                torch.from_numpy(aligned["p0"][rr]).to(device),
                h_gtex=torch.from_numpy(aligned["h_gtex"][rr]).to(device),
            )["dx_hat"].cpu().numpy()
            preds.append(p)
        return np.concatenate(preds, axis=0)

    @torch.no_grad()
    def eval_heldout_clinical() -> Tuple[float, float, float, float]:
        model.eval()
        N_ho = len(ho_ecfp)
        z_uni = torch.zeros((N_ho, 512), device=device)
        z_rdk = torch.zeros((N_ho, 20), device=device)
        t24 = torch.full((N_ho,), 24.0, device=device)
        ho_s2 = model(
            z_uni, ho_ecfp_t, z_rdk, ho_dose_t, t24,
            x0_rptec_t.expand(N_ho, -1), p0_rptec_t.expand(N_ho, -1), h_gtex=hg_rptec_t.expand(N_ho, -1),
        )["dx_hat"].cpu().numpy()
        return (
            mean_pairwise_cos_np(ho_s2),
            moa_spearman_retention_np(ho_s2, ho_s1_pred),
            float(ho_s2.std(axis=0).mean()),
            offset_ratio_np(ho_s2),
        )

    best_score = -1e9
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    fallback_pair = 1e9
    fallback_state = copy.deepcopy(model.state_dict())
    fallback_ep = 0
    no_imp = 0
    history = []

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(tr_rows)
        for s in range(0, len(perm), batch_size):
            rr = perm[s : s + batch_size]
            if len(rr) < 16:
                continue
            B = len(rr)
            ik_t = torch.from_numpy(ik_idx[rr]).to(device)
            smi_t = torch.from_numpy(smi_idx[rr]).to(device)
            out_r = model(
                unimol_r[ik_t], ecfp4_r[smi_t], rdkit_r[smi_t],
                torch.from_numpy(dose[rr]).to(device),
                torch.from_numpy(time_h[rr]).to(device),
                torch.from_numpy(aligned["x0_norm"][rr]).to(device),
                torch.from_numpy(aligned["p0"][rr]).to(device),
                h_gtex=torch.from_numpy(aligned["h_gtex"][rr]).to(device),
            )
            l_sup = rptec_supervised_loss(out_r["dx_hat"], dx_t_all[rr], mask_t, W_prog_t, sw_t_all[rr])
            l_rank = centered_ranking_loss(out_r["dx_hat"], dx_t_all[rr], mask_t)
            l_ad_norm = (out_r["adapter_res"] ** 2).mean()

            # 1:1 batch curated non-cytotoxic LINCS replay (50% RPTEC ctx, 50% HA1E ctx)
            rep_sel = rng.choice(len(replay_ecfp), size=B, replace=False)
            rep_sel_t = torch.from_numpy(rep_sel).to(device)
            b_half = B // 2
            x0_rep = torch.cat([x0_rptec_t.expand(b_half, -1), x0_ha1e_t.expand(B - b_half, -1)], dim=0)
            p0_rep = torch.cat([p0_rptec_t.expand(b_half, -1), p0_ha1e_t.expand(B - b_half, -1)], dim=0)
            hg_rep = torch.cat([hg_rptec_t.expand(b_half, -1), hg_ha1e_t.expand(B - b_half, -1)], dim=0)
            z_uni = torch.zeros((B, 512), device=device)
            z_rdk = torch.zeros((B, 20), device=device)
            t24 = torch.full((B,), 24.0, device=device)

            with torch.no_grad():
                dx_s1_rep = core1(z_uni, rep_ecfp_t[rep_sel_t], z_rdk, rep_dose_t[rep_sel_t], t24, x0_rep, p0_rep, h_gtex=hg_rep)["dx_hat"]
            out_rep = model(z_uni, rep_ecfp_t[rep_sel_t], z_rdk, rep_dose_t[rep_sel_t], t24, x0_rep, p0_rep, h_gtex=hg_rep)
            dx_s2_rep = out_rep["dx_hat"]

            c2 = dx_s2_rep - dx_s2_rep.mean(dim=0, keepdim=True)
            c1 = dx_s1_rep - dx_s1_rep.mean(dim=0, keepdim=True)
            u2 = F.normalize(c2, dim=1, eps=1e-8)
            u1 = F.normalize(c1, dim=1, eps=1e-8)
            l_rel_c = ((u2 @ u2.T - u1 @ u1.T) ** 2).mean()
            l_kd_c = F.mse_loss(c2, c1)

            l2_t1 = sum(((p - t1_anchor[n]) ** 2).sum() for n, p in t1_named)
            l2_t2 = sum(((2.0 if "stress_head.3.bias" in n else 1.0) * ((p - t2_anchor[n]) ** 2).sum()) for n, p in t2_named)
            l_gamma = ((model.gamma_gene - 1.0) ** 2).mean()
            l_beta = (model.beta_gene ** 2).mean()

            loss = (
                l_sup
                + alpha_rel * l_rel_c
                + alpha_kd * l_kd_c
                + alpha_rank * l_rank
                + (w_l2sp_t1 * l2_t1 + w_l2sp_t2 * l2_t2) * 1e-4
                + w_gamma * l_gamma
                + lam_beta * l_beta
                + lam_ad * l_ad_norm
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        va_p = eval_rptec(va_rows)
        va_all_r = float(np.nanmean(row_pearson_np(dx_978[va_rows][:, mask_978], va_p[:, mask_978])))
        va_cent_r = float(np.nanmean(col_centered_row_pearson_np(dx_978[va_rows][:, mask_978], va_p[:, mask_978])))
        va_prog_r = float(np.nanmean(row_pearson_np(dx_978[va_rows] @ W_prog_np, va_p @ W_prog_np)))
        ho_pair_r, ho_moa_ret, ho_dstd, ho_oratio = eval_heldout_clinical()

        score = 0.50 * va_cent_r + 0.30 * ho_moa_ret + 0.20 * va_prog_r
        history.append({
            "epoch": ep, "val_all972_r": round(va_all_r, 4), "val_drug_centered_r": round(va_cent_r, 4),
            "val_progeny_r": round(va_prog_r, 4), "heldout_moa_ret": round(ho_moa_ret, 4),
            "heldout_pairwise_r": round(ho_pair_r, 4), "ho_dstd": round(ho_dstd, 4),
            "ho_oratio": round(ho_oratio, 2), "score": round(score, 4),
        })
        if ho_pair_r < fallback_pair:
            fallback_pair = ho_pair_r
            fallback_state = copy.deepcopy(model.state_dict())
            fallback_ep = ep
        if ho_pair_r < 0.70 and score > best_score:
            best_score = score
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience and best_ep > 0:
                break

    if best_ep == 0:
        best_state = fallback_state
        best_ep = fallback_ep
    model.load_state_dict(best_state)
    mu_drift = float((model.core.mu_ema.detach() - mu_ema_init).abs().max().item())
    assert mu_drift == 0.0, f"mu_ema drifted by {mu_drift}!"

    te_p = eval_rptec(te_rows)
    ho_pair_r, ho_moa_ret, ho_dstd, ho_oratio = eval_heldout_clinical()
    g_np = torch.clamp(model.gamma_gene.detach(), 0.2, 3.0).cpu().numpy()
    b_np = model.beta_gene.detach().cpu().numpy()

    ckpt_out = CKPT_DIR / f"stage2_v2_seed{seed}.pt"
    torch.save({
        "cfg": ck1["cfg"],
        "adapter_rank": 16,
        "model_class": "RenalTransferModelV2",
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "cell_centroids": ck1["cell_centroids"],
        "x0_mean": ck1["x0_mean"],
        "x0_std": ck1["x0_std"],
        "best_epoch": best_ep,
        "best_score": best_score,
        "history": history,
        "mu_ema_drift": mu_drift,
        "heldout_pairwise_r": ho_pair_r,
        "heldout_moa_ret": ho_moa_ret,
        "heldout_drug_std": ho_dstd,
        "heldout_offset_ratio": ho_oratio,
    }, ckpt_out)

    te_all_r = float(np.nanmean(row_pearson_np(dx_978[te_rows][:, mask_978], te_p[:, mask_978])))
    te_cent_r = float(np.nanmean(col_centered_row_pearson_np(dx_978[te_rows][:, mask_978], te_p[:, mask_978])))
    print(
        f"[Seed {seed}] best_ep={best_ep:2d} | te_all972_r={te_all_r:.4f} | te_cent_r={te_cent_r:.4f} | "
        f"ho_pair_r={ho_pair_r:.4f} | ho_moa_ret={ho_moa_ret:.4f} | dstd={ho_dstd:.4f} | oratio={ho_oratio:.2f}x | "
        f"gamma=[{g_np.min():.2f},{g_np.max():.2f}] | ||beta||={np.linalg.norm(b_np):.2f} | mu_drift={mu_drift:.1e}",
        flush=True,
    )
    return {"seed": seed, "te_pred": te_p, "ho_pair_r": ho_pair_r, "ho_moa_ret": ho_moa_ret, "ho_dstd": ho_dstd, "ho_oratio": ho_oratio}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== RenCure-v2 Stage 2 Anti-Collapse Training on {device} ===", flush=True)

    rptec_obs = pd.read_parquet(RPTEC_DIR / "rptec_obs.parquet")
    with open(RPTEC_DIR / "rptec_train_val_test_split.json") as f:
        split = json.load(f)
    x0_978 = np.load(RPTEC_DIR / "rptec_X0_978.npy")
    dx_978 = np.load(RPTEC_DIR / "rptec_dX_978.npy")
    mask_978 = np.load(RPTEC_DIR / "measured_mask_978.npy").astype(bool)
    mol_rptec = dict(np.load(RENCURE_CACHE / "rptec_mol_features.npz", allow_pickle=True))
    fp_cache = dict(np.load(BENCH_CACHE / "fingerprints_cache.npz", allow_pickle=True))
    p0_cache = dict(np.load(RENCURE_CACHE / "p0_shared978_cache.npz", allow_pickle=True))
    W_prog_np = p0_cache["W_progeny"].astype(np.float32)

    df_g = np.load(PROC_GTEX_DIR / "gse92743_gtex_aligned.npz")
    gtex_kid_mean = df_g["Y_gtex_v8_2113"][df_g["tissues"].astype(str) == "Kidney - Cortex", :978].mean(axis=0).astype(np.float32)

    gck = torch.load(CKPT_DIR / "gtex_cell_state_encoder.pt", map_location="cpu", weights_only=False)
    gtex_enc = GTExCellStateEncoder(in_dim=978, hidden_dim=384, latent_dim=128).to(device)
    gtex_enc.load_state_dict(gck["state_dict"]); gtex_enc.eval()

    rck = torch.load(CKPT_DIR / "reverse_platform_calibrator.pt", map_location="cpu", weights_only=False)
    rev_cal = ReversePlatformCalibrator(dim=978, hidden_dim=512).to(device)
    rev_cal.load_state_dict(rck["state_dict"]); rev_cal.eval()

    rep_ecfp, rep_dose, ho_ecfp, ho_dose = build_curated_replay_and_heldout(rptec_obs, split, fp_cache)

    results = []
    for s in SEEDS:
        res = train_one_seed(
            s, rptec_obs, split, x0_978, dx_978, mask_978, mol_rptec,
            rep_ecfp, rep_dose, ho_ecfp, ho_dose, gtex_kid_mean,
            gtex_enc, rev_cal, p0_cache, W_prog_np, device,
        )
        results.append(res)

    te_rows = np.array(split["test_idx"], dtype=np.int64)
    ens_pred = np.mean([r["te_pred"] for r in results], axis=0)
    yt = dx_978[te_rows]
    te_obs = rptec_obs.iloc[te_rows].reset_index(drop=True)
    slices = {
        "All_Test": np.ones(len(te_rows), dtype=bool),
        "Novel_Drugs_Test": (te_obs["in_lincs_flag"].to_numpy() == False),
        "Active_RC30": (te_obs["qc_replicate_corr_978"].to_numpy() >= 0.30),
        "Active_RC40": (te_obs["qc_replicate_corr_978"].to_numpy() >= 0.40),
    }
    summary_rows = []
    print("\n=== Stage 2 v2 5-Seed Ensemble RPTEC Holdout Summary ===", flush=True)
    for sname, smask in slices.items():
        y_s = yt[smask][:, mask_978]
        p_s = ens_pred[smask][:, mask_978]
        r_all = float(np.nanmean(row_pearson_np(y_s, p_s)))
        r_cent = float(np.nanmean(col_centered_row_pearson_np(y_s, p_s)))
        top_idx = np.argsort(np.abs(y_s), axis=1)[:, -100:]
        ra = np.arange(len(y_s))[:, None]
        r_top = float(np.nanmean(row_pearson_np(y_s[ra, top_idx], p_s[ra, top_idx])))
        sign = float(np.nanmean(np.mean(np.sign(y_s[ra, top_idx]) == np.sign(p_s[ra, top_idx]), axis=1)))
        r_prog = float(np.nanmean(row_pearson_np(yt[smask] @ W_prog_np, ens_pred[smask] @ W_prog_np)))
        print(f"  {sname:18s} (n={int(smask.sum()):3d}): all972_r={r_all:.4f} | cent_r={r_cent:.4f} | top100_r={r_top:.4f} | prog14_r={r_prog:.4f} | sign={sign*100:.1f}%", flush=True)
        summary_rows.append({
            "test_slice": sname, "n": int(smask.sum()),
            "all972_r": round(r_all, 4), "centered_r": round(r_cent, 4),
            "top100_r": round(r_top, 4), "progeny14_r": round(r_prog, 4),
            "sign_acc": round(sign, 4),
            "mean_ho_pairwise_r": round(float(np.mean([r["ho_pair_r"] for r in results])), 4),
            "mean_ho_moa_ret": round(float(np.mean([r["ho_moa_ret"] for r in results])), 4),
            "mean_ho_dstd": round(float(np.mean([r["ho_dstd"] for r in results])), 4),
            "mean_ho_oratio": round(float(np.mean([r["ho_oratio"] for r in results])), 2),
        })
    pd.DataFrame(summary_rows).to_csv(OUT_TABLES / "stage2_v2_holdout_summary.csv", index=False)
    print(f"\nDone in {time.time() - t0:.1f}s -> saved stage2_v2_seed42..46.pt & stage2_v2_holdout_summary.csv", flush=True)


if __name__ == "__main__":
    main()
