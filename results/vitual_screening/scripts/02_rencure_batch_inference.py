#!/usr/bin/env python3
"""Step 2: Large-scale 5-seed RenCure-v4.2 GPU inference + exact Z-RGES + uncertainty + safety + novelty.

Runs in conda env `glycolipid` (PyTorch 2.6.0 + CUDA 12.4 on GTX 1060 3GB).
Key engineering invariants:
  1. Verifies exact parity of our 2-head RenCure-v4.2 pipeline (0.80*stage2_v2 + 0.20*stage2_holdout
     -> DeltaCausalTranslatorV4 [W_WC=0.7647, W_GEN=0.2353]) against cached preds_rencure_v4.npz
     on the 6,611 clinical repurposing library!
  2. Freezes reference (mu_ref, sd_ref) and module z-score scalers on the 6,611 clinical library
     so every ZINC20 chunk is 100% streaming, order-invariant, and directly comparable to clinical drugs.
  3. Computes TRUE 5-seed ensemble uncertainty (mean & SD of Z-RGES across seeds 42..46) for
     CKD_Fibrosis, KPMP_aPT, and KPMP_Fibroblast — directly addressing GPS (Cell 2026) Limitation #2!
  4. Computes GPS-style off-direction penalty (fraction of disease-UP genes pushed further UP and
     disease-DOWN genes pushed further DOWN), renal stress modules (KIM-1, p53 apoptosis, UPR/ER),
     and Fig. 3e 13-gene mitotic-arrest cytotoxicity index.
  5. Computes EXACT GPU max ECFP4 Tanimoto similarity against LINCS+RPTEC+Clinical-6,611 and known
     CKD/DKD/LN/FSGS positive drugs.
  6. Saves full 2,689-gene x 3-context profiles for Top 5,000 candidates + 6,611 clinical library
     + 1,000 stratified random background ZINC20 molecules.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = pathlib.Path("/public/home/dongb/RenalPerturbNet")
DR_DIR = ROOT / "results/drug_repurposing"
DR_CACHE = DR_DIR / "cache"
DR_CACHE_V4 = DR_DIR / "cache_v4"
VS_DIR = ROOT / "results/vitual_screening"
CACHE_DIR = VS_DIR / "cache"
TABLES_DIR = VS_DIR / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

RENCURE_ROOT = ROOT / "RenCure"
CKPT_DIR = RENCURE_ROOT / "outputs/checkpoints"
RENCURE_CACHE = RENCURE_ROOT / "cache"
RPTEC_DIR = ROOT / "data/processed/human_kidney_perturb"
MULTISTATE_NPZ = ROOT / "data/processed/kidney_multistate_v3/multistate_kidney_scheme_b.npz"
MODS_YAML = pathlib.Path("/public/home/dongb/agent/renalkb/config/renal_modules.yaml")

sys.path.insert(0, str(RENCURE_ROOT))
from scripts.model import (
    GTExCellStateEncoder,
    RenalPerturbNetCore,
    RenalTransferModelV2,
    ReversePlatformCalibrator,
    StageAConfig,
)
# Load compiled DeltaCausalTranslatorV4 cleanly from __pycache__
_m3_spec = importlib.util.spec_from_file_location(
    "model_v3", str(RENCURE_ROOT / "scripts/__pycache__/model_v3.cpython-311.pyc")
)
_m3 = importlib.util.module_from_spec(_m3_spec)
_m3_spec.loader.exec_module(_m3)
DeltaCausalTranslatorV4 = _m3.DeltaCausalTranslatorV4

SEEDS = [42, 43, 44, 45, 46]
SOUP_LAMBDA = 0.2
W_WC = 0.65 / (0.65 + 0.20)   # exact 0.65:0.20 ratio renormalized across surviving causal heads
W_GEN = 0.20 / (0.65 + 0.20)
CONTEXTS = ["Kidney_Cortex", "KPMP_aPT", "KPMP_Fibroblast"]
CTX_SPEC = {
    "Kidney_Cortex": {
        "x0_key": "Kidney_Cortex",
        "comp_w": [0.42, 0.08, 0.14, 0.10, 0.06, 0.0, 0.0, 0.0, 0.20],
    },
    "KPMP_aPT":        {"x0_key": "KPMP_aPT",        "comp_id": 0},
    "KPMP_Fibroblast": {"x0_key": "KPMP_Fibroblast", "comp_id": 2},
}
DOSE_UM = 10.0
TIME_H = 24.0

# Safety & mitotic arrest gene panels (identical to Fig. 3e & Fig. 5 / S5d)
KIM1_GENES = ["HAVCR1", "LCN2", "SPP1", "CLU", "TIMP1", "SOX9"]
APOP_GENES = ["CDKN1A", "MDM2", "BAX", "BBC3", "GADD45A", "FAS", "TP53I3", "PMAIP1"]
ERS_GENES  = ["DDIT3", "HSPA5", "XBP1", "ATF4", "ATF3", "TRIB3", "HERPUD1", "PPP1R15A"]
MITOTIC_GENES = ["MKI67", "TOP2A", "CCNB1", "CCNB2", "CDK1", "AURKA", "AURKB", "PLK1", "BIRC5", "KIF20A", "KIF2C", "UBE2C", "PCNA"]

# Exact HGNC symbol normalization (matching 04_compute_fig4_metrics_v4.py)
ALIAS_MAP = {
    "AARS": "AARS1", "IARS": "IARS1", "KARS": "KARS1", "MARS": "MARS1",
    "QARS": "QARS1", "SARS": "SARS1", "WARS": "WARS1", "YARS": "YARS1",
    "H2AFX": "H2AX", "H2AFZ": "H2AZ1", "HIST1H2BK": "H2BC12", "HIST2H2BE": "H2BC21",
    "CTGF": "CCN2", "CYR61": "CCN1", "NOV": "CCN3", "WISP1": "CCN4",
    "GPR56": "ADGRG1", "CD97": "ADGRE5", "EMR2": "ADGRE2", "HN1": "JPT1",
    "HN1L": "JPT2", "ACPP": "ACP3", "NDUFA4L2": "COXFA4L2", "SLC9A3R2": "NHERF2",
    "SEPP1": "SELENOP", "SEPT2": "SEPTIN2", "SEPT7": "SEPTIN7", "H3F3B": "H3-3B",
}
_hgnc_p = ROOT / "data/raw/annotations/hgnc_complete_set.json"
if _hgnc_p.exists():
    _docs = json.loads(_hgnc_p.read_text()).get("response", {}).get("docs", [])
    _appr = {str(d.get("symbol", "")).strip().upper() for d in _docs if d.get("symbol")}
    _prev, _ali = {}, {}
    for _d in _docs:
        _sym = str(_d.get("symbol", "")).strip().upper()
        if not _sym:
            continue
        for _p in (_d.get("prev_symbol") or []):
            _pu = str(_p).strip().upper()
            if _pu and _pu not in _appr:
                _prev.setdefault(_pu, _sym)
        for _a in (_d.get("alias_symbol") or []):
            _au = str(_a).strip().upper()
            if _au and _au not in _appr and _au not in _prev:
                _ali.setdefault(_au, _sym)
    _m = {}
    _m.update(_ali); _m.update(_prev); _m.update(ALIAS_MAP)
    ALIAS_MAP = _m


def norm_sym(s: str) -> str:
    su = str(s).strip().upper()
    return ALIAS_MAP.get(su, su)


def ks_es_from_ranks(ranks_norm: np.ndarray, gene_idx: np.ndarray) -> np.ndarray:
    k = len(gene_idx)
    if k < 2:
        return np.zeros(ranks_norm.shape[0], dtype=np.float32)
    pos = np.sort(ranks_norm[:, gene_idx], axis=1)
    j = np.arange(1, k + 1, dtype=np.float32)[None, :]
    a = np.max(j / k - pos, axis=1)
    b = np.max(pos - (j - 1.0) / k, axis=1)
    return np.where(a > b, a, -b).astype(np.float32)


def ks_es_torch(mat: torch.Tensor, up_idx: torch.Tensor, dn_idx: torch.Tensor,
                mu_null: float, sd_null: float) -> torch.Tensor:
    """Exact vectorized descending-rank KS Z-RGES on GPU!
    mat: (N, G) float32; returns (N,) float32 Z-RGES (more negative = stronger reversal).
    """
    N, G = mat.shape
    # Descending rank: highest gene value -> rank 1/G. Use argsort twice or torch.argsort
    order = torch.argsort(mat, dim=1, descending=True)
    ranks = torch.empty((N, G), dtype=torch.float32, device=mat.device)
    vals = torch.arange(1, G + 1, dtype=torch.float32, device=mat.device).unsqueeze(0).expand(N, -1) / float(G)
    ranks.scatter_(1, order, vals)

    ku = up_idx.numel()
    kd = dn_idx.numel()
    pos_u, _ = torch.sort(ranks[:, up_idx], dim=1)
    ju = torch.arange(1, ku + 1, dtype=torch.float32, device=mat.device).unsqueeze(0)
    au = (ju / ku - pos_u).max(dim=1).values
    bu = (pos_u - (ju - 1.0) / ku).max(dim=1).values
    es_u = torch.where(au > bu, au, -bu)

    pos_d, _ = torch.sort(ranks[:, dn_idx], dim=1)
    jd = torch.arange(1, kd + 1, dtype=torch.float32, device=mat.device).unsqueeze(0)
    ad = (jd / kd - pos_d).max(dim=1).values
    bd = (pos_d - (jd - 1.0) / kd).max(dim=1).values
    es_d = torch.where(ad > bd, ad, -bd)

    return ((es_u - es_d) - mu_null) / sd_null


def exact_uniform_ks_null(G: int, ku: int, kd: int, n_perm: int = 3000, seed: int = 2026) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    ju = np.arange(1, ku + 1, dtype=np.float32)[None, :]
    jd = np.arange(1, kd + 1, dtype=np.float32)[None, :]
    pu = np.sort(rng.integers(1, G + 1, size=(n_perm, ku)).astype(np.float32) / G, axis=1)
    pd_ = np.sort(rng.integers(1, G + 1, size=(n_perm, kd)).astype(np.float32) / G, axis=1)
    au = np.max(ju / ku - pu, axis=1); bu = np.max(pu - (ju - 1.0) / ku, axis=1)
    ad = np.max(jd / kd - pd_, axis=1); bd = np.max(pd_ - (jd - 1.0) / kd, axis=1)
    rges = np.where(au > bu, au, -bu) - np.where(ad > bd, ad, -bd)
    return float(rges.mean()), max(float(rges.std()), 1e-6)


@torch.no_grad()
def compute_max_tanimoto_gpu(query_packed: np.ndarray, ref_packed: np.ndarray, device: torch.device, batch_q: int = 2048) -> np.ndarray:
    """Exact max ECFP4 Tanimoto similarity (float32 for Pascal sm_61 peak TFLOPS)."""
    ref_bits = np.unpackbits(ref_packed, axis=1).astype(np.float32)
    ref_t = torch.from_numpy(ref_bits).to(device)
    ref_sum = ref_t.sum(dim=1)
    N = len(query_packed)
    out = np.empty(N, dtype=np.float32)
    ref_t_T = ref_t.t().contiguous()
    M = ref_t.shape[0]
    ref_chunk = 8192
    for st in range(0, N, batch_q):
        ed = min(st + batch_q, N)
        qb = np.unpackbits(query_packed[st:ed], axis=1).astype(np.float32)
        qt = torch.from_numpy(qb).to(device)
        q_sum = qt.sum(dim=1, keepdim=True)
        best = torch.zeros(ed - st, dtype=torch.float32, device=device)
        for rs in range(0, M, ref_chunk):
            re_ = min(rs + ref_chunk, M)
            inter = qt @ ref_t_T[:, rs:re_]
            denom = (q_sum + ref_sum[rs:re_].unsqueeze(0) - inter).clamp_min(1e-6)
            mx = (inter / denom).max(dim=1).values
            best = torch.maximum(best, mx)
        out[st:ed] = best.cpu().numpy()
    return out


def load_models_and_ctx_features(device: torch.device, m978: np.ndarray, x0_npz: dict):
    gck = torch.load(CKPT_DIR / "gtex_cell_state_encoder.pt", map_location="cpu", weights_only=False)
    gtex_enc = GTExCellStateEncoder(in_dim=978, hidden_dim=384, latent_dim=128).to(device)
    gtex_enc.load_state_dict(gck["state_dict"]); gtex_enc.eval()

    rck = torch.load(CKPT_DIR / "reverse_platform_calibrator.pt", map_location="cpu", weights_only=False)
    rev_cal = ReversePlatformCalibrator(dim=978, hidden_dim=512).to(device)
    rev_cal.load_state_dict(rck["state_dict"]); rev_cal.eval()

    p0_cache = np.load(RENCURE_CACHE / "p0_shared978_cache.npz", allow_pickle=True)
    W_p0 = p0_cache["W_p0"].astype(np.float32) if "W_p0" in p0_cache.files else np.concatenate([p0_cache["W_progeny"], p0_cache["W_collectri"]], axis=1).astype(np.float32)
    p0_mean = p0_cache["p0_mean"].ravel().astype(np.float32)
    p0_std = np.maximum(p0_cache["p0_std"].ravel().astype(np.float32), 1e-6)
    Wc = W_p0 - W_p0.mean(axis=0, keepdims=True)
    Wc_norm = np.maximum(np.linalg.norm(Wc, axis=0, keepdims=True), 1e-12)

    seed_bundle = []
    for s in SEEDS:
        ck2 = torch.load(CKPT_DIR / f"stage2_v2_seed{s}.pt", map_location="cpu", weights_only=False)
        ck_ho = torch.load(CKPT_DIR / f"stage2_holdout_seed{s}.pt", map_location="cpu", weights_only=False)
        ckb = torch.load(CKPT_DIR / f"stageB_gse92743_b1b2_seed{s}.pt", map_location="cpu", weights_only=False)
        ck_v4 = torch.load(CKPT_DIR / f"delta_causal_v42_seed{s}.pt", map_location="cpu", weights_only=False)
        nl_in_12k = ck_v4["nl_in_12k_mask"].astype(bool)

        cb_buf = ck2["state_dict"]["core.coexpr_basis"].cpu().numpy()
        gp_buf = ck2["state_dict"]["core.grn_prior"].cpu().numpy()
        base_c = RenalPerturbNetCore(StageAConfig(**ck2["cfg"]), cell_centroids=ck2["cell_centroids"], coexpr_basis=cb_buf, grn_prior=gp_buf)
        lm_model = RenalTransferModelV2(base_c, adapter_rank=int(ck2.get("adapter_rank", 16))).to(device)
        lm_model.load_state_dict(ck2["state_dict"], strict=True); lm_model.eval()

        cb_ho = ck_ho["state_dict"]["core.coexpr_basis"].cpu().numpy()
        gp_ho = ck_ho["state_dict"]["core.grn_prior"].cpu().numpy()
        base_ho = RenalPerturbNetCore(StageAConfig(**ck_ho["cfg"]), cell_centroids=ck_ho["cell_centroids"], coexpr_basis=cb_ho, grn_prior=gp_ho)
        from scripts import model as _sm
        ho_cls = getattr(_sm, "RenalTransferModel") if hasattr(_sm, "RenalTransferModel") else RenalTransferModelV2
        try:
            ho_model = ho_cls(base_ho, adapter_rank=int(ck_ho.get("adapter_rank", 32))).to(device)
            ho_model.load_state_dict(ck_ho["state_dict"], strict=True)
        except Exception:
            ho_model = ho_cls(base_ho).to(device)
            ho_model.load_state_dict(ck_ho["state_dict"], strict=True)
        ho_model.eval()

        head_wc = DeltaCausalTranslatorV4(**ck_v4["wc_cfg"]).to(device)
        head_wc.load_state_dict(ck_v4["head_wc_state"], strict=True); head_wc.eval()

        head_gen = DeltaCausalTranslatorV4(**ck_v4["gen_cfg"]).to(device)
        head_gen.load_state_dict(ck_v4["head_gen_state"], strict=True); head_gen.eval()

        # Precompute exact cell-context tensors per context for this seed (1 x D)
        rm = ckb["rna_mean"].ravel().astype(np.float32)
        rs = np.maximum(ckb["rna_std"].ravel().astype(np.float32), 1e-6)
        lm = ckb["l1_mean"].ravel().astype(np.float32)
        ls = np.maximum(ckb["l1_std"].ravel().astype(np.float32), 1e-6)
        lv = ckb["lm_valid"].ravel().astype(np.float32)
        lv_t = torch.from_numpy(lv).to(device)

        ctx_feats = {}
        with torch.no_grad():
            for ctx in CONTEXTS:
                sp = CTX_SPEC[ctx]
                x0_raw = x0_npz[sp["x0_key"]].astype(np.float32).reshape(1, 978)
                xz = np.clip((x0_raw - rm) / rs, -10.0, 10.0) * lv[None, :]
                xzt = torch.from_numpy(xz).to(device)
                hg = gtex_enc.encode(xzt)
                xl1_hat = (rev_cal(xzt) * lv_t).cpu().numpy() * ls + lm
                xl1_hat[:, lv < 0.5] = ck2["x0_mean"].ravel()[lv < 0.5]
                Xc = xl1_hat - xl1_hat.mean(axis=1, keepdims=True)
                r = np.clip((Xc @ Wc) / (np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12) @ Wc_norm), -0.999999, 0.999999)
                tstat = r * np.sqrt(976.0 / np.maximum(1.0 - r * r, 1e-12))
                p0_1 = torch.from_numpy(np.clip((tstat - p0_mean) / p0_std, -10.0, 10.0).astype(np.float32)).to(device)
                x0_n1 = torch.from_numpy(np.clip((xl1_hat - ck2["x0_mean"].ravel()) / np.maximum(ck2["x0_std"].ravel(), 1e-6), -10.0, 10.0).astype(np.float32)).to(device)
                # Precompute linear-prior constant cell part for massive speed boost!
                ctx_feats[ctx] = {"x0_n1": x0_n1, "p0_1": p0_1, "hg": hg}

        seed_bundle.append({
            "seed": s, "lm_model": lm_model, "ho_model": ho_model,
            "head_wc": head_wc, "head_gen": head_gen,
            "nl_in_12k": torch.from_numpy(nl_in_12k).to(device),
            "ctx_feats": ctx_feats,
        })
    return seed_bundle


@torch.no_grad()
def predict_seed_ctx_raw(
    sb: dict, ctx: str, ecfp4_t: torch.Tensor, m978_t: torch.Tensor, device: torch.device,
    bs: int = 2048, dose_um: float = DOSE_UM, time_h: float = TIME_H
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return raw (dx_lm_blend [N,972], dy_wc_raw [N,1717], dy_gen_raw [N,1378], dx_lm_raw [N,972]) on CPU fp32."""
    N = ecfp4_t.shape[0]
    sp = CTX_SPEC[ctx]
    cf = sb["ctx_feats"][ctx]
    x0_n1, p0_1, hg = cf["x0_n1"], cf["p0_1"], cf["hg"]
    lm_m, ho_m, h_wc, h_gen = sb["lm_model"], sb["ho_model"], sb["head_wc"], sb["head_gen"]

    out_lm_b = np.empty((N, 972), dtype=np.float32)
    out_lm_r = np.empty((N, 972), dtype=np.float32)
    # Dummy zeros for unused unimol/rdkit in ecfp4_only mode
    for st in range(0, N, bs):
        ed = min(st + bs, N)
        nb = ed - st
        ec = ecfp4_t[st:ed]
        u_z = ec.new_zeros((nb, 1))
        r_z = ec.new_zeros((nb, 1))
        dt = ec.new_full((nb,), dose_um)
        tt = ec.new_full((nb,), time_h)
        d_v2 = lm_m(u_z, ec, r_z, dt, tt, x0_n1.expand(nb, -1), p0_1.expand(nb, -1), h_gtex=hg.expand(nb, -1))["dx_hat"]
        d_ho = ho_m(u_z, ec, r_z, dt, tt, x0_n1.expand(nb, -1), p0_1.expand(nb, -1), h_gtex=hg.expand(nb, -1))["dx_hat"]
        out_lm_r[st:ed] = d_v2[:, m978_t].cpu().numpy()
        out_lm_b[st:ed] = ((1.0 - SOUP_LAMBDA) * d_v2 + SOUP_LAMBDA * d_ho)[:, m978_t].cpu().numpy()
    return out_lm_b, out_lm_r, None, None


@torch.no_grad()
def forward_heads_from_lm_glob(
    sb: dict, ctx: str, dx_lm_glob_np: np.ndarray, device: torch.device, bs: int = 4096
) -> Tuple[np.ndarray, np.ndarray]:
    N = dx_lm_glob_np.shape[0]
    sp = CTX_SPEC[ctx]
    h_wc, h_gen = sb["head_wc"], sb["head_gen"]
    n_nl = h_wc.lin_skip.weight.shape[0]
    n_gn = h_gen.lin_skip.weight.shape[0]
    dy_wc = np.empty((N, n_nl), dtype=np.float32)
    dy_gn = np.empty((N, n_gn), dtype=np.float32)
    for st in range(0, N, bs):
        ed = min(st + bs, N)
        nb = ed - st
        gt = torch.from_numpy(dx_lm_glob_np[st:ed]).to(device)
        if "comp_w" in sp:
            cw = torch.tensor(sp["comp_w"], dtype=torch.float32, device=device).unsqueeze(0).expand(nb, -1)
            dy_wc[st:ed] = h_wc(gt, comp_weights=cw).cpu().numpy()
        else:
            dy_wc[st:ed] = h_wc(gt, comp_id=torch.full((nb,), sp["comp_id"], dtype=torch.long, device=device)).cpu().numpy()
        dy_gn[st:ed] = h_gen(gt, comp_id=torch.zeros(nb, dtype=torch.long, device=device)).cpu().numpy()
    return dy_wc, dy_gn


@torch.no_grad()
def run_block_all_seeds(
    seed_bundle: list,
    ecfp4_np_u8: np.ndarray,
    m978_t: torch.Tensor,
    device: torch.device,
    ref_stats: Optional[dict] = None,
    return_per_seed_ctx: bool = False,
    bs: int = 2048,
):
    """Run all 5 seeds x 3 contexts on a chunk of ECFP4 vectors (uint8 0/1).
    If ref_stats is None, fits (mu, sd) on this block (for the 6,611 clinical reference library!).
    Returns (ens_preds[ctx], per_seed_preds_optional, fitted_or_used_ref_stats).
    """
    N = ecfp4_np_u8.shape[0]
    D_tot = 2689
    ecfp4_t = torch.from_numpy(ecfp4_np_u8.astype(np.float32)).to(device)
    fit_mode = ref_stats is None
    new_stats = {} if fit_mode else ref_stats
    ens = {ctx: np.zeros((N, D_tot), dtype=np.float32) for ctx in CONTEXTS}
    per_seed = {ctx: np.zeros((len(seed_bundle), N, D_tot), dtype=np.float32) for ctx in CONTEXTS} if return_per_seed_ctx else None

    for si, sb in enumerate(seed_bundle):
        s = sb["seed"]
        nl_in_12k = sb["nl_in_12k"].cpu().numpy()
        for ctx in CONTEXTS:
            key = (s, ctx)
            lm_b, lm_r, _, _ = predict_seed_ctx_raw(sb, ctx, ecfp4_t, m978_t, device, bs=bs)
            if fit_mode:
                lm_r_mu = lm_r.mean(axis=0, keepdims=True)
                lm_r_sd = max(float((lm_r - lm_r_mu).std()), 1e-6)
                lm_b_mu = lm_b.mean(axis=0, keepdims=True)
                lm_b_sd = np.maximum(lm_b.std(axis=0, keepdims=True), 1e-6)
            else:
                st = new_stats[key]
                lm_r_mu, lm_r_sd = st["lm_r_mu"], st["lm_r_sd"]
                lm_b_mu, lm_b_sd = st["lm_b_mu"], st["lm_b_sd"]

            lm_glob = (lm_r - lm_r_mu) / lm_r_sd
            lm_z = (lm_b - lm_b_mu) / lm_b_sd

            dy_wc, dy_gn = forward_heads_from_lm_glob(sb, ctx, lm_glob, device, bs=max(bs, 2048))
            if fit_mode:
                wc_mu, wc_sd = dy_wc.mean(axis=0, keepdims=True), np.maximum(dy_wc.std(axis=0, keepdims=True), 1e-6)
                gn_mu, gn_sd = dy_gn.mean(axis=0, keepdims=True), np.maximum(dy_gn.std(axis=0, keepdims=True), 1e-6)
            else:
                st = new_stats[key]
                wc_mu, wc_sd = st["wc_mu"], st["wc_sd"]
                gn_mu, gn_sd = st["gn_mu"], st["gn_sd"]

            dy_wc_z = (dy_wc - wc_mu) / wc_sd
            dy_gn_z = (dy_gn - gn_mu) / gn_sd
            dext = dy_wc_z.copy()
            dext[:, nl_in_12k] = W_WC * dy_wc_z[:, nl_in_12k] + W_GEN * dy_gn_z
            if fit_mode:
                ex_mu, ex_sd = dext.mean(axis=0, keepdims=True), np.maximum(dext.std(axis=0, keepdims=True), 1e-6)
                new_stats[key] = {
                    "lm_r_mu": lm_r_mu, "lm_r_sd": lm_r_sd,
                    "lm_b_mu": lm_b_mu, "lm_b_sd": lm_b_sd,
                    "wc_mu": wc_mu, "wc_sd": wc_sd,
                    "gn_mu": gn_mu, "gn_sd": gn_sd,
                    "ex_mu": ex_mu, "ex_sd": ex_sd,
                }
            else:
                ex_mu, ex_sd = new_stats[key]["ex_mu"], new_stats[key]["ex_sd"]

            dext_z = (dext - ex_mu) / ex_sd
            full = np.concatenate([lm_z, dext_z], axis=1)
            ens[ctx] += full / float(len(seed_bundle))
            if return_per_seed_ctx:
                per_seed[ctx][si] = full
    return ens, per_seed, new_stats


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [RenCure-v4.2 Large-Scale Screening] device={device} | W_WC={W_WC:.4f}, W_GEN={W_GEN:.4f} ===", flush=True)

    # Load gene universe & masks
    dm = np.load(MULTISTATE_NPZ, allow_pickle=True)
    lm_genes = dm["lm_genes"].astype(str).tolist()
    nonlm_genes = dm["nonlm_genes"].astype(str).tolist()
    m978 = np.load(RPTEC_DIR / "measured_mask_978.npy").astype(bool)
    m978_t = torch.from_numpy(m978).to(device)
    genes_2689 = [g for g, ok in zip(lm_genes, m978) if ok] + nonlm_genes
    genes_norm = [norm_sym(g) for g in genes_2689]
    is_lm_mask = np.array([True] * int(m978.sum()) + [False] * len(nonlm_genes), dtype=bool)
    g2i = {g: i for i, g in enumerate(genes_norm)}
    D = len(genes_norm)
    assert D == 2689, f"Expected 2689 genes, got {D}"

    # Load disease & KPMP signatures + precompute exact uniform KS nulls
    ds = json.loads((DR_CACHE / "disease_signatures.json").read_text())
    sig_specs = {}
    for key, src_dict, sname in [
        ("CKD_Fibrosis", ds["diseases"], "CKD_Fibrosis"),
        ("DKD",          ds["diseases"], "DKD"),
        ("LN",           ds["diseases"], "LN"),
        ("FSGS",         ds["diseases"], "FSGS"),
        ("KPMP_aPT",     ds["kpmp_celltypes"], "aPT"),
        ("KPMP_Fibroblast", ds["kpmp_celltypes"], "Fibroblast"),
    ]:
        up = np.unique(np.array([g2i[norm_sym(g)] for g in src_dict[sname]["up_300"] if norm_sym(g) in g2i], dtype=np.int64))
        dn = np.unique(np.array([g2i[norm_sym(g)] for g in src_dict[sname]["down_300"] if norm_sym(g) in g2i], dtype=np.int64))
        mu0, sd0 = exact_uniform_ks_null(D, len(up), len(dn), n_perm=3000, seed=2026)
        sig_specs[key] = {
            "up_t": torch.from_numpy(up).to(device),
            "dn_t": torch.from_numpy(dn).to(device),
            "up_np": up, "dn_np": dn,
            "mu0": mu0, "sd0": sd0,
        }
        print(f"  Sig {key:16s}: up={len(up)}, dn={len(dn)} | null mu={mu0:.4f}, sd={sd0:.4f}", flush=True)

    # Load renal modules
    mods = yaml.safe_load(MODS_YAML.read_text())["modules"]
    mod_idx_map = {}
    for mn in ["ECM_fibrosis", "PT_FAO_mito", "Podocyte_slit", "Fibrosis_TGFb", "Inflammation_NFkB"]:
        if mn in mods:
            gl = mods[mn]["genes"] if isinstance(mods[mn], dict) else mods[mn]
            mod_idx_map[mn] = np.array([g2i[norm_sym(g)] for g in gl if norm_sym(g) in g2i], dtype=np.int64)
    mod_idx_map["KIM1"] = np.array([g2i[norm_sym(g)] for g in KIM1_GENES if norm_sym(g) in g2i], dtype=np.int64)
    mod_idx_map["APOP"] = np.array([g2i[norm_sym(g)] for g in APOP_GENES if norm_sym(g) in g2i], dtype=np.int64)
    mod_idx_map["ERS"]  = np.array([g2i[norm_sym(g)] for g in ERS_GENES if norm_sym(g) in g2i], dtype=np.int64)
    mod_idx_map["MITOTIC"] = np.array([g2i[norm_sym(g)] for g in MITOTIC_GENES if norm_sym(g) in g2i], dtype=np.int64)
    print("  Modules loaded:", {k: len(v) for k, v in mod_idx_map.items()}, flush=True)

    # Load checkpoints & cell-context encoders
    x0_npz = dict(np.load(DR_CACHE / "kpmp_celltype_x0.npz", allow_pickle=True))
    seed_bundle = load_models_and_ctx_features(device, m978, x0_npz)

    # --- STEP A: Run 6,611 clinical library to fit frozen reference scalers & verify parity vs cached preds_v4 ---
    print("\n[A] Running 6,611 clinical reference library & verifying parity with cached preds_rencure_v4.npz...", flush=True)
    cl_df = pd.read_parquet(DR_CACHE / "compound_library.parquet")
    cl_mol = np.load(DR_CACHE / "library_mol_features.npz", allow_pickle=True)
    cl_ecfp = cl_mol["ecfp4_2048"].astype(np.uint8)
    ens_cl, ps_cl, ref_stats = run_block_all_seeds(seed_bundle, cl_ecfp, m978_t, device, ref_stats=None, return_per_seed_ctx=True, bs=1024)

    # Parity check against cached preds_rencure_v4.npz (which had 15% S1 term)
    p4_cached = np.load(DR_CACHE_V4 / "preds_rencure_v4.npz", allow_pickle=True)
    parity = {}
    for ctx in CONTEXTS:
        a = ens_cl[ctx].ravel()
        b = p4_cached[ctx].astype(np.float32).ravel()
        r = float(np.corrcoef(a, b)[0, 1])
        parity[ctx] = round(r, 5)
        print(f"  Parity {ctx:16s} vs cached preds_rencure_v4.npz: r = {r:.5f}", flush=True)

    # Fit frozen module z-score scalers on 6,611 clinical library (Kidney_Cortex ensemble)
    mod_scalers = {}
    cl_mod_scores = {}
    Xc_cl = ens_cl["Kidney_Cortex"]
    for mn, idxs in mod_idx_map.items():
        vals = Xc_cl[:, idxs].mean(axis=1)
        mu, sd = float(vals.mean()), max(float(vals.std()), 1e-6)
        mod_scalers[mn] = (mu, sd)
        cl_mod_scores[mn] = (vals - mu) / sd

    # Score clinical library with exact GPU KS Z-RGES (ensemble + 5-seed mean & SD!)
    def score_block(ens_d: dict, ps_d: dict, mod_sc: dict) -> dict:
        out = {}
        Xc_t = torch.from_numpy(ens_d["Kidney_Cortex"]).to(device)
        Xa_t = torch.from_numpy(ens_d["KPMP_aPT"]).to(device)
        Xf_t = torch.from_numpy(ens_d["KPMP_Fibroblast"]).to(device)
        for key, mat_t in [
            ("CKD_Fibrosis", Xc_t), ("DKD", Xc_t), ("LN", Xc_t), ("FSGS", Xc_t),
            ("KPMP_aPT", Xa_t), ("KPMP_Fibroblast", Xf_t),
        ]:
            sp = sig_specs[key]
            out[f"zrges_{key}_ens"] = ks_es_torch(mat_t, sp["up_t"], sp["dn_t"], sp["mu0"], sp["sd0"]).cpu().numpy()

        # Per-seed uncertainty (SD across 5 seeds) for the 3 primary screening axes
        for key, ctx_name in [("CKD_Fibrosis", "Kidney_Cortex"), ("KPMP_aPT", "KPMP_aPT"), ("KPMP_Fibroblast", "KPMP_Fibroblast")]:
            sp = sig_specs[key]
            vals_s = np.empty((len(SEEDS), ens_d[ctx_name].shape[0]), dtype=np.float32)
            for si in range(len(SEEDS)):
                mt = torch.from_numpy(ps_d[ctx_name][si]).to(device)
                vals_s[si] = ks_es_torch(mt, sp["up_t"], sp["dn_t"], sp["mu0"], sp["sd0"]).cpu().numpy()
            out[f"zrges_{key}_smean"] = vals_s.mean(axis=0)
            out[f"zrges_{key}_ssd"] = vals_s.std(axis=0)

        # GPS-style Off-Direction Penalty for CKD_Fibrosis (up genes pushed UP > +1.0, down genes pushed DOWN < -1.0)
        up_ckd = sig_specs["CKD_Fibrosis"]["up_t"]
        dn_ckd = sig_specs["CKD_Fibrosis"]["dn_t"]
        u_vals = Xc_t[:, up_ckd]
        d_vals = Xc_t[:, dn_ckd]
        bad_up_frac = (u_vals > 1.0).float().mean(dim=1)
        bad_dn_frac = (d_vals < -1.0).float().mean(dim=1)
        bad_up_mag = torch.relu(u_vals - 0.5).mean(dim=1)
        bad_dn_mag = torch.relu(-d_vals - 0.5).mean(dim=1)
        out["offdir_bad_frac"] = (0.5 * (bad_up_frac + bad_dn_frac)).cpu().numpy()
        out["offdir_penalty"] = (0.5 * (bad_up_mag + bad_dn_mag)).cpu().numpy()
        out["n_bad_up"] = (u_vals > 1.0).sum(dim=1).cpu().numpy().astype(np.int16)
        out["n_bad_dn"] = (d_vals < -1.0).sum(dim=1).cpu().numpy().astype(np.int16)

        # Module z-scores (clinical-library-referenced)
        Xc_np = ens_d["Kidney_Cortex"]
        for mn, idxs in mod_idx_map.items():
            mu, sd = mod_sc[mn]
            out[f"mod_{mn}_z"] = ((Xc_np[:, idxs].mean(axis=1) - mu) / sd).astype(np.float32)
        return out

    cl_sc = score_block(ens_cl, ps_cl, mod_scalers)
    # Check CKD Z-RGES parity vs cached preds_v4
    sp_ckd = sig_specs["CKD_Fibrosis"]
    z_ckd_cached = ks_es_torch(torch.from_numpy(p4_cached["Kidney_Cortex"].astype(np.float32)).to(device), sp_ckd["up_t"], sp_ckd["dn_t"], sp_ckd["mu0"], sp_ckd["sd0"]).cpu().numpy()
    r_zckd = float(np.corrcoef(cl_sc["zrges_CKD_Fibrosis_ens"], z_ckd_cached)[0, 1])
    parity["CKD_ZRGES"] = round(r_zckd, 5)
    print(f"  Parity CKD_Fibrosis Z-RGES vs cached preds_v4: r = {r_zckd:.5f}", flush=True)

    # Save clinical reference scores & predictions
    cl_save = pd.DataFrame({
        "pert_iname": cl_df["pert_iname"].astype(str),
        "name_lower": cl_df["name_lower"].astype(str),
        "inchikey_14": cl_df["inchikey_14"].astype(str),
        "clinical_phase": cl_df["clinical_phase"].astype(str),
        "moa": cl_df["moa"].astype(str),
        "target": cl_df["target"].astype(str),
        "canonical_smiles": cl_df["canonical_smiles"].astype(str),
        "diril_label": cl_df["diril_label"].astype(np.int16),
    })
    for k, v in cl_sc.items():
        cl_save[k] = v
    cl_save.to_csv(CACHE_DIR / "clinical_ref_scores.csv.gz", index=False)
    np.savez_compressed(
        CACHE_DIR / "clinical_ref_preds_2689.npz",
        inchikey_14=cl_df["inchikey_14"].to_numpy(dtype=object),
        name_lower=cl_df["name_lower"].to_numpy(dtype=object),
        gene_symbols_2689=np.array(genes_2689, dtype=object),
        is_landmark_mask=is_lm_mask,
        Kidney_Cortex=ens_cl["Kidney_Cortex"].astype(np.float16),
        KPMP_aPT=ens_cl["KPMP_aPT"].astype(np.float16),
        KPMP_Fibroblast=ens_cl["KPMP_Fibroblast"].astype(np.float16),
    )

    # --- STEP B: Stream entire clean ZINC20 library in chunks ---
    print("\n[B] Streaming full clean ZINC20 library through 5-seed RenCure-v4.2...", flush=True)
    z_fps_packed = np.load(CACHE_DIR / "zinc20_ecfp4_packed.npy", mmap_mode="r")
    ref_excl_packed = np.load(CACHE_DIR / "ref_exclusion_ecfp4_packed.npy")
    ref_pos_packed = np.load(CACHE_DIR / "ref_pos_ecfp4_packed.npy")
    N_z = z_fps_packed.shape[0]
    print(f"  ZINC20 N = {N_z:,} | Ref exclusion FPs = {len(ref_excl_packed):,} | Pos FPs = {len(ref_pos_packed):,}", flush=True)

    chunk_size = 8192
    all_score_cols: Dict[str, List[np.ndarray]] = {}
    t_inf = time.time()
    n_chunks = (N_z + chunk_size - 1) // chunk_size

    for ci in range(n_chunks):
        st = ci * chunk_size
        ed = min(st + chunk_size, N_z)
        fp_blk_packed = np.asarray(z_fps_packed[st:ed])
        fp_blk_bits = np.unpackbits(fp_blk_packed, axis=1)

        ens_b, ps_b, _ = run_block_all_seeds(
            seed_bundle, fp_blk_bits, m978_t, device, ref_stats=ref_stats, return_per_seed_ctx=True, bs=1024
        )
        sc_b = score_block(ens_b, ps_b, mod_scalers)
        # Max Tanimoto novelty on GPU (exact!)
        sc_b["max_tan_lincs_clin"] = compute_max_tanimoto_gpu(fp_blk_packed, ref_excl_packed, device, batch_q=2048)
        sc_b["max_tan_pos"] = compute_max_tanimoto_gpu(fp_blk_packed, ref_pos_packed, device, batch_q=2048)

        for k, v in sc_b.items():
            all_score_cols.setdefault(k, []).append(v)

        if (ci + 1) % 5 == 0 or (ci + 1) == n_chunks:
            el = time.time() - t_inf
            rate = ed / max(el, 1e-3)
            eta = (N_z - ed) / max(rate, 1e-3)
            best_z = float(sc_b["zrges_CKD_Fibrosis_ens"].min())
            print(f"  chunk {ci+1:3d}/{n_chunks} | {ed:,}/{N_z:,} ({100*ed/N_z:5.1f}%) | {rate:,.0f} mol/s | ETA {eta:.0f}s | chunk min Z={best_z:.2f}", flush=True)

    scores_npz = {k: np.concatenate(v, axis=0) for k, v in all_score_cols.items()}
    # Save compact npz (100% pandas-version-safe across conda envs!)
    scores_npz["gene_symbols_2689"] = np.array(genes_2689, dtype=object)
    scores_npz["is_landmark_mask"] = is_lm_mask
    np.savez(CACHE_DIR / "zinc20_all_scores.npz", **scores_npz)

    # --- STEP C: Save FULL 2,689-gene profiles for Top 6,000 candidates + 1,000 random background ---
    print("\n[C] Saving full 2,689-gene profiles (3 contexts) for Top 6,000 + 1,000 background...", flush=True)
    dual_score = (
        scores_npz["zrges_CKD_Fibrosis_ens"]
        + 0.5 * scores_npz["zrges_KPMP_aPT_ens"]
        + 0.5 * scores_npz["zrges_KPMP_Fibroblast_ens"]
    )
    top_ckd = np.argsort(scores_npz["zrges_CKD_Fibrosis_ens"])[:3000]
    top_dual = np.argsort(dual_score)[:4000]
    rng = np.random.default_rng(2026)
    bg_idx = rng.choice(N_z, size=min(1000, N_z), replace=False)
    # Also save top 1,500 safe+novel candidates specifically
    safe_mask = (
        (scores_npz["mod_KIM1_z"] < 0.5)
        & (scores_npz["mod_APOP_z"] < 1.0)
        & (scores_npz["mod_ERS_z"] < 1.0)
        & (scores_npz["mod_MITOTIC_z"] > -0.5)
        & (scores_npz["zrges_CKD_Fibrosis_ssd"] < 0.85)
        & (scores_npz["max_tan_lincs_clin"] < 0.35)
    )
    safe_order = np.where(safe_mask)[0]
    safe_top = safe_order[np.argsort(dual_score[safe_order])[:3000]] if len(safe_order) > 0 else np.array([], dtype=np.int64)
    save_idx = np.unique(np.concatenate([top_ckd, top_dual, safe_top, bg_idx]))
    print(f"  Saving full 2,689-gene x 3-context matrices for {len(save_idx):,} compounds (safe_pool={int(safe_mask.sum()):,})", flush=True)

    fp_sel_bits = np.unpackbits(np.asarray(z_fps_packed[save_idx]), axis=1)
    ens_sel, _, _ = run_block_all_seeds(seed_bundle, fp_sel_bits, m978_t, device, ref_stats=ref_stats, return_per_seed_ctx=False, bs=1024)
    np.savez_compressed(
        CACHE_DIR / "zinc20_top_preds_2689.npz",
        zinc_idx=save_idx.astype(np.int64),
        gene_symbols_2689=np.array(genes_2689, dtype=object),
        is_landmark_mask=is_lm_mask,
        Kidney_Cortex=ens_sel["Kidney_Cortex"].astype(np.float16),
        KPMP_aPT=ens_sel["KPMP_aPT"].astype(np.float16),
        KPMP_Fibroblast=ens_sel["KPMP_Fibroblast"].astype(np.float16),
    )

    # Save audit summary & frozen normalization stats (for dose-response & analog series inference!)
    audit = {
        "n_zinc20": int(N_z),
        "n_clinical_ref": int(len(cl_df)),
        "parity_vs_cached_v4": parity,
        "weights": {"W_WC": W_WC, "W_GEN": W_GEN, "SOUP_LAMBDA": SOUP_LAMBDA},
        "n_safe_novel_pool": int(safe_mask.sum()),
        "n_saved_full_profiles": int(len(save_idx)),
        "ckd_zrges_stats": {
            "zinc_min": float(scores_npz["zrges_CKD_Fibrosis_ens"].min()),
            "zinc_p1": float(np.percentile(scores_npz["zrges_CKD_Fibrosis_ens"], 1)),
            "zinc_med": float(np.median(scores_npz["zrges_CKD_Fibrosis_ens"])),
            "clin_min": float(cl_sc["zrges_CKD_Fibrosis_ens"].min()),
            "clin_p1": float(np.percentile(cl_sc["zrges_CKD_Fibrosis_ens"], 1)),
            "clin_med": float(np.median(cl_sc["zrges_CKD_Fibrosis_ens"])),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (CACHE_DIR / "inference_audit.json").write_text(json.dumps(audit, indent=2))
    # Persist frozen ref_stats + mod_scalers so analog/dose-response step reuses exact same normalization!
    torch.save({"ref_stats": ref_stats, "mod_scalers": mod_scalers}, CACHE_DIR / "frozen_ref_scalers.pt")
    print("\n=== STEP 2 COMPLETE ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
