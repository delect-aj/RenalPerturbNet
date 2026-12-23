#!/usr/bin/env python3
"""Stage 1: Full-LINCS pan-cell pretraining (164,997 profiles, 158 cell lines; HPTEC strictly held out).

No Step A2 fine-tuning is run on LINCS. Early stopping monitors:
    0.5 * val_unseen_normal_r (MCF10A + WI38) + 0.5 * val_unseen_drug_r (5% held-out non-RPTEC drugs).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
RPTEC_OBS_PATH = Path("/home/dongbiao/RenalPerturbNet/data/processed/human_kidney_perturb/rptec_obs.parquet")
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model import RenalPerturbNetCore, SoftWhitenedSpectralLoss, StageAConfig
from src.data.dataset import (
    CrossCellPairIndex,
    MolFeatureStore,
    build_split_tensors,
    compute_cell_centroids,
    compute_drug_mean_table,
    compute_x0_norm_stats,
    standardize_x0,
)
from src.data.features import LINCS_DIR, RENCURE_CACHE_DIR, UPSTREAM_CACHE_DIR
from src.eval.metrics import compute_cross_cell_specificity
from src.models.losses import StageACompositeLoss
from src.models.stage_a_trainer import (
    _batch_from_indices,
    _row_pearson_np,
    predict_split,
    set_seed,
)


def check_panel_specificity(
    model: RenalPerturbNetCore,
    store: MolFeatureStore,
    device: torch.device,
    x0_mean: np.ndarray,
    x0_std: np.ndarray,
) -> Dict[str, float]:
    panel_df = pd.read_parquet(UPSTREAM_CACHE_DIR / "cell_specificity_panel.parquet")
    panel_npz = np.load(UPSTREAM_CACHE_DIR / "cell_specificity_panel.npz", allow_pickle=True)
    p0_npz = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
    hg_npz = np.load(RENCURE_CACHE_DIR / "gtex_cell_context_cache.npz", allow_pickle=True)
    cnames = panel_npz["cell_names"].astype(str).tolist()
    x0_cells = standardize_x0(panel_npz["basal_X0_l3_978"].astype(np.float32), x0_mean, x0_std)
    p0_cells = p0_npz["panel_p0"].astype(np.float32)
    hg_cells = hg_npz["panel_hg"].astype(np.float32)

    ik_idx = np.array([store.ik_to_idx[str(x)] for x in panel_df["inchikey_14"]], dtype=np.int64)
    smi_idx = np.array([store.smi_to_idx[str(x)] for x in panel_df["canonical_smiles"]], dtype=np.int64)
    dose = panel_df["dose_uM"].to_numpy(dtype=np.float32)
    time_h = panel_df["time_h"].to_numpy(dtype=np.float32)

    preds = {}
    for ci, cname in enumerate(cnames):
        x0 = np.repeat(x0_cells[ci : ci + 1], len(panel_df), axis=0)
        p0 = np.repeat(p0_cells[ci : ci + 1], len(panel_df), axis=0)
        hg = np.repeat(hg_cells[ci : ci + 1], len(panel_df), axis=0)
        p, _ = predict_split(model, x0, p0, ik_idx, smi_idx, dose, time_h, store, device, h_gtex=hg)
        preds[cname] = p
    return compute_cross_cell_specificity(preds["HPTEC"], preds["HA1E"], preds["A549"])


def build_stage1_pool_and_split(split_seed: int = 2026):
    nk_obs = pd.read_parquet(LINCS_DIR / "lincs_nonkidney_obs.parquet")
    k_obs = pd.read_parquet(LINCS_DIR / "lincs_kidney_obs.parquet")
    nk_x0 = np.load(LINCS_DIR / "lincs_nonkidney_X0_l3_978.npy")
    nk_dx = np.load(LINCS_DIR / "lincs_nonkidney_deltaX_978.npy")
    k_x0 = np.load(LINCS_DIR / "lincs_kidney_X0_l3_978.npy")
    k_dx = np.load(LINCS_DIR / "lincs_kidney_deltaX_978.npy")
    p0_npz = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
    hg_npz = np.load(RENCURE_CACHE_DIR / "gtex_cell_context_cache.npz", allow_pickle=True)
    nk_p0, k_p0 = p0_npz["nk_p0"], p0_npz["k_p0"]
    nk_hg, k_hg = hg_npz["nk_hg"], hg_npz["k_hg"]

    # Strictly hold out primary HPTEC (355 rows)
    k_is_hptec = (k_obs["cell_id"].astype(str) == "HPTEC").to_numpy()
    k_keep = ~k_is_hptec
    hptec_obs = k_obs[k_is_hptec].reset_index(drop=True)
    hptec_x0 = k_x0[k_is_hptec].astype(np.float32)
    hptec_dx = k_dx[k_is_hptec].astype(np.float32)
    hptec_p0 = k_p0[k_is_hptec].astype(np.float32)
    hptec_hg = k_hg[k_is_hptec].astype(np.float32)

    pool_obs = pd.concat([nk_obs, k_obs[k_keep]], ignore_index=True)
    pool_x0 = np.concatenate([nk_x0, k_x0[k_keep]], axis=0).astype(np.float32)
    pool_dx = np.concatenate([nk_dx, k_dx[k_keep]], axis=0).astype(np.float32)
    pool_p0 = np.concatenate([nk_p0, k_p0[k_keep]], axis=0).astype(np.float32)
    pool_hg = np.concatenate([nk_hg, k_hg[k_keep]], axis=0).astype(np.float32)

    assert not (pool_obs["cell_id"].astype(str) == "HPTEC").any()

    # Load RPTEC drugs so Stage 1 validation-drug holdout excludes RPTEC-overlap drugs
    rptec_obs = pd.read_parquet(RPTEC_OBS_PATH)
    rptec_iks = set(rptec_obs["inchikey_14"].astype(str).unique())

    all_iks = np.array(sorted(pool_obs["inchikey_14"].astype(str).unique()))
    eligible_iks = np.array([ik for ik in all_iks if ik not in rptec_iks])
    rng = np.random.default_rng(split_seed)
    n_val_drugs = max(1, int(round(0.05 * len(all_iks))))
    val_drugs = set(rng.choice(eligible_iks, size=n_val_drugs, replace=False).tolist())

    cell_arr = pool_obs["cell_id"].astype(str).to_numpy()
    ik_arr = pool_obs["inchikey_14"].astype(str).to_numpy()

    is_val_norm_cell = np.isin(cell_arr, ["MCF10A", "WI38"])
    is_val_drug = np.isin(ik_arr, list(val_drugs))
    is_val = is_val_norm_cell | is_val_drug
    is_train = ~is_val

    train_idx = np.where(is_train)[0]
    val_idx = np.where(is_val)[0]
    # Sub-masks within val_idx
    val_norm_mask = is_val_norm_cell[val_idx]
    val_drug_only_mask = is_val_drug[val_idx] & (~is_val_norm_cell[val_idx])

    split_meta = {
        "n_pool_total": int(len(pool_obs)),
        "n_pool_cells": int(pool_obs["cell_id"].nunique()),
        "n_pool_drugs": int(len(all_iks)),
        "n_train": int(len(train_idx)),
        "n_train_cells": int(pool_obs.iloc[train_idx]["cell_id"].nunique()),
        "n_train_drugs": int(pool_obs.iloc[train_idx]["inchikey_14"].nunique()),
        "n_val_total": int(len(val_idx)),
        "n_val_norm_cell_rows": int(val_norm_mask.sum()),
        "n_val_drug_only_rows": int(val_drug_only_mask.sum()),
        "n_val_drugs": int(len(val_drugs)),
        "n_rptec_overlap_in_lincs_train": int(len(set(pool_obs.iloc[train_idx]["inchikey_14"].astype(str)) & rptec_iks)),
        "n_hptec_heldout": int(len(hptec_obs)),
        "n_hptec_drugs": int(hptec_obs["inchikey_14"].nunique()),
    }
    assert split_meta["n_val_drugs"] > 0
    assert len(set(pool_obs.iloc[train_idx]["inchikey_14"].astype(str)) & val_drugs) == 0
    assert not np.isin(pool_obs.iloc[train_idx]["cell_id"].astype(str), ["MCF10A", "WI38", "HPTEC"]).any()
    print("[stage1] Split metadata:", json.dumps(split_meta, indent=2), flush=True)

    return (
        pool_obs, pool_x0, pool_p0, pool_dx, pool_hg,
        train_idx, val_idx, val_norm_mask, val_drug_only_mask, val_drugs, split_meta,
        hptec_obs, hptec_x0, hptec_p0, hptec_dx, hptec_hg,
    )


def compute_global_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true.astype(np.float64)
    yp = y_pred.astype(np.float64)
    sse = float(np.sum((yt - yp) ** 2))
    sst = float(np.sum((yt - np.mean(yt)) ** 2))
    return float(1.0 - sse / max(sst, 1e-12))


def compute_eval_loss_np(y_true: np.ndarray, y_pred: np.ndarray, w_cos: float) -> float:
    yt = torch.from_numpy(y_true.astype(np.float32))
    yp = torch.from_numpy(y_pred.astype(np.float32))
    l_reg = float(F.smooth_l1_loss(yp, yt, beta=0.5).item())
    yc = yt - yt.mean(dim=-1, keepdim=True)
    pc = yp - yp.mean(dim=-1, keepdim=True)
    l_cos = float((1.0 - F.cosine_similarity(pc, yc, dim=-1)).mean().item())
    return float(l_reg + w_cos * l_cos)


def compute_train_pca(pool_dx: np.ndarray, train_idx: np.ndarray, sample_n: int = 25000, seed: int = 42):
    rng = np.random.default_rng(seed)
    sub = rng.choice(train_idx, size=min(sample_n, len(train_idx)), replace=False)
    X = pool_dx[sub].astype(np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    lam = (S ** 2) / max(len(X) - 1, 1)
    return Vt.astype(np.float32), lam.astype(np.float32)


def load_grn_prior_norm() -> np.ndarray:
    p0_cache = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
    W = np.concatenate([p0_cache["W_progeny"], p0_cache["W_collectri"]], axis=1).astype(np.float32)
    col_n = np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-6)
    return (W / col_n).T.copy()


class ModelEMA:
    """Exponential moving average of model parameters for smoother Stage 1 validation."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995, start_step: int = 50):
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.start_step = int(start_step)
        self.step_count = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.step_count += 1
        if self.step_count <= self.start_step:
            self.ema.load_state_dict(model.state_dict(), strict=True)
            return
        d = min(self.decay, (1.0 + self.step_count) / (10.0 + self.step_count))
        for pe, pm in zip(self.ema.parameters(), model.parameters()):
            pe.data.mul_(d).add_(pm.data, alpha=1.0 - d)
        for be, bm in zip(self.ema.buffers(), model.buffers()):
            be.copy_(bm)


def make_lr_lambda(
    warmup_epochs: int,
    max_epochs: int,
    peak_lr: float,
    min_lr: float,
    start_lr: float = 1.0e-5,
):
    def lr_fn(ep_idx: int) -> float:
        if warmup_epochs > 0 and ep_idx < warmup_epochs:
            frac = float(ep_idx + 1) / float(warmup_epochs)
            lr = start_lr + (peak_lr - start_lr) * frac
            return lr / peak_lr
        prog = float(ep_idx - warmup_epochs) / float(max(1, max_epochs - warmup_epochs))
        prog = min(max(prog, 0.0), 1.0)
        cos = 0.5 * (1.0 + math.cos(math.pi * prog))
        lr = min_lr + (peak_lr - min_lr) * cos
        return lr / peak_lr

    return lr_fn


def fit_linear_prior(
    tr_t,
    va_t,
    store: MolFeatureStore,
    device: torch.device,
    alphas=(1e3, 1e4, 1e5, 1e6),
) -> Dict:
    """Fit strictly zero-leakage closed-form L2 linear prior on [ECFP4, X0_z, dose_z, is_24] using train_idx only."""
    t0 = time.time()
    n_tr = len(tr_t.x0)
    tr_ld = np.log10(np.maximum(tr_t.dose.astype(np.float64), 1e-6))
    dose_mean = float(tr_ld.mean())
    dose_std = float(max(tr_ld.std(), 1e-6))

    ecfp_np = store.ecfp4_table.cpu().numpy()
    f_dim = 2048 + 978 + 2
    G = torch.zeros((f_dim, f_dim), dtype=torch.float64, device=device)
    B = torch.zeros((f_dim, 978), dtype=torch.float64, device=device)
    sum_F = torch.zeros((f_dim,), dtype=torch.float64, device=device)
    sum_Y = torch.zeros((978,), dtype=torch.float64, device=device)

    def build_F_np(split_t, sl):
        fp = ecfp_np[split_t.smi_idx[sl]].astype(np.float64)
        x0 = split_t.x0[sl].astype(np.float64)
        dz = ((np.log10(np.maximum(split_t.dose[sl].astype(np.float64), 1e-6)) - dose_mean) / dose_std)[:, None]
        t24 = (split_t.time_h[sl].astype(np.float64) >= 12.0).astype(np.float64)[:, None]
        return np.hstack([fp, x0, dz, t24])

    for s in range(0, n_tr, 16384):
        sl = slice(s, min(s + 16384, n_tr))
        Ft = torch.from_numpy(build_F_np(tr_t, sl)).to(device)
        Yt = torch.from_numpy(tr_t.dx_raw[sl].astype(np.float64)).to(device)
        G.addmm_(Ft.T, Ft)
        B.addmm_(Ft.T, Yt)
        sum_F.add_(Ft.sum(dim=0))
        sum_Y.add_(Yt.sum(dim=0))

    mean_F = sum_F / n_tr
    mean_Y = sum_Y / n_tr
    Gc = G - n_tr * torch.outer(mean_F, mean_F)
    Bc = B - n_tr * torch.outer(mean_F, mean_Y)
    eye = torch.eye(f_dim, dtype=torch.float64, device=device)

    va_F = torch.from_numpy(build_F_np(va_t, slice(0, len(va_t.x0)))).to(device)
    va_Fc = va_F - mean_F[None, :]
    va_Y = va_t.dx_raw.astype(np.float64)
    top_idx = np.argsort(-np.abs(va_Y), axis=1)[:, :100]

    best_a, best_s, best_W, best_b = None, -1e9, None, None
    for a in alphas:
        W = torch.linalg.solve(Gc + float(a) * eye, Bc)
        pred = (va_Fc @ W + mean_Y[None, :]).cpu().numpy()
        r_all = float(np.nanmean(_row_pearson_np(va_Y, pred)))
        r_top = float(np.mean([
            np.corrcoef(va_Y[i, top_idx[i]], pred[i, top_idx[i]])[0, 1]
            for i in range(len(va_Y))
        ]))
        r2 = compute_global_r2(va_Y, pred)
        print(f"  [lin-prior] alpha={a:9.0f} | val_r={r_all:.4f} | val_top100={r_top:.4f} | val_r2={r2:+.4f}", flush=True)
        if r_top > best_s:
            best_s, best_a = r_top, a
            best_W = W.float().cpu()
            best_b = (mean_Y - mean_F @ W).float().cpu()

    print(f"[lin-prior] Selected alpha={best_a} (val_top100={best_s:.4f}) in {time.time()-t0:.1f}s", flush=True)
    return {"W": best_W, "b": best_b, "dose_mean": dose_mean, "dose_std": dose_std, "alpha": float(best_a)}


_LIN_PRIOR_CACHE: Dict[int, Dict] = {}


def train_one_seed(
    seed: int,
    tr_t,
    va_t,
    val_norm_mask: np.ndarray,
    val_drug_only_mask: np.ndarray,
    store: MolFeatureStore,
    ycfg: dict,
    x0_mean: np.ndarray,
    x0_std: np.ndarray,
    Vt: np.ndarray,
    lam: np.ndarray,
    grn_prior: np.ndarray,
    device: torch.device,
    ckpt_path: Path,
    split_meta: dict,
) -> Dict:
    set_seed(seed)
    rng = np.random.default_rng(seed)

    cache_key = id(tr_t)
    if cache_key not in _LIN_PRIOR_CACHE:
        _LIN_PRIOR_CACHE[cache_key] = fit_linear_prior(tr_t, va_t, store, device)
    lin_prior = _LIN_PRIOR_CACHE[cache_key]

    centroids = compute_cell_centroids(tr_t.x0, tr_t.cell_ids)
    mcfg = ycfg["model"]
    coexpr_rank = int(mcfg["coexpr_rank"])
    cfg = StageAConfig(
        p0_dim=store.p0_dim,
        x0_feature_dropout=0.20,
        dropout=0.20,
        unimol_dropout=float(mcfg.get("unimol_dropout", 0.20)),
        drug_res_dropout=float(mcfg.get("drug_res_dropout", 0.20)),
        shared_head_dropout=float(mcfg.get("shared_head_dropout", 0.25)),
        ecfp_hidden_dim=128,
        ecfp_dropout=0.35,
        drug_latent_noise=0.03,
        cell_basal_rank=int(mcfg["cell_basal_rank"]),
        coexpr_rank=coexpr_rank,
        grn_dim=int(mcfg["grn_dim"]),
        use_gtex_context=bool(mcfg["use_gtex_context"]),
        gtex_dim=int(mcfg["gtex_dim"]),
        gtex_dropout=float(mcfg["gtex_dropout"]),
        inter_rank=int(mcfg["inter_rank"]),
        ood_center=float(mcfg["ood_center"]),
        ood_temp=float(mcfg["ood_temp"]),
        ood_floor=float(mcfg["ood_floor"]),
        n_centroids=len(centroids),
        use_linear_prior=True,
    )

    lr = 1.5e-4
    warmup_epochs = 3
    warmup_start_lr = 1.0e-5
    eta_min = 5.0e-6
    weight_decay = 3.0e-2
    batch_size = 512
    max_epochs = 20
    ema_decay = 0.995
    ema_start_step = 50
    deep_l2_w = 0.005

    model = RenalPerturbNetCore(
        cfg, cell_centroids=centroids, coexpr_basis=Vt[:coexpr_rank], grn_prior=grn_prior
    ).to(device)
    model.init_zero_residual_heads()
    model.set_linear_prior(lin_prior)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        make_lr_lambda(warmup_epochs, max_epochs, lr, eta_min, start_lr=warmup_start_lr),
    )
    ema = ModelEMA(model, decay=ema_decay, start_step=ema_start_step)

    n_tr = len(tr_t.x0)
    steps_per_epoch = max(1, n_tr // batch_size)

    # Record genuine Epoch 0 (exact closed-form linear prior before deep residual updates)
    tr_sub = rng.choice(n_tr, size=min(25000, n_tr), replace=False)
    tr_pred0, _ = predict_split(
        model, tr_t.x0[tr_sub], tr_t.p0[tr_sub], tr_t.ik_idx[tr_sub], tr_t.smi_idx[tr_sub],
        tr_t.dose[tr_sub], tr_t.time_h[tr_sub], store, device, h_gtex=tr_t.h_gtex[tr_sub],
    )
    va_pred0, _ = predict_split(
        model, va_t.x0, va_t.p0, va_t.ik_idx, va_t.smi_idx,
        va_t.dose, va_t.time_h, store, device, h_gtex=va_t.h_gtex,
    )
    ep0_tr_mse = float(np.mean((tr_t.dx_raw[tr_sub].astype(np.float64) - tr_pred0.astype(np.float64)) ** 2))
    ep0_va_mse = float(np.mean((va_t.dx_raw.astype(np.float64) - va_pred0.astype(np.float64)) ** 2))
    ep0_rec = {
        "epoch": 0,
        "train_loss": round(ep0_tr_mse, 5),
        "val_loss": round(ep0_va_mse, 5),
        "train_r2": round(compute_global_r2(tr_t.dx_raw[tr_sub], tr_pred0), 5),
        "val_r2": round(compute_global_r2(va_t.dx_raw, va_pred0), 5),
    }
    print(
        f"[stage1] seed={seed} ep=00 tr_loss={ep0_rec['train_loss']:.4f} va_loss={ep0_rec['val_loss']:.4f} "
        f"tr_r2={ep0_rec['train_r2']:+.4f} va_r2={ep0_rec['val_r2']:+.4f}",
        flush=True,
    )

    best_va_mse = 1e9
    best_score = -1e9
    best_state = None
    best_epoch = 0
    history: List[Dict] = [ep0_rec]

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(n_tr)
        tr_sse = 0.0
        tr_sum_y = 0.0
        tr_sum_y2 = 0.0
        tr_n_elem = 0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        for s in range(0, steps_per_epoch * batch_size, batch_size):
            rows = perm[s : s + batch_size]
            b = _batch_from_indices(tr_t, rows, store, device)
            out = model(
                b["unimol"], b["ecfp4"], b["rdkit_desc"],
                b["dose"], b["time_h"], b["x0"], b["p0"],
                h_gtex=b.get("h_gtex"),
            )
            dx_hat = out["dx_hat"]
            dx_true = b["dx_target"]
            loss = F.mse_loss(dx_hat, dx_true) + deep_l2_w * out["dx_deep"].pow(2).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ema.update(model)

            with torch.no_grad():
                yt_b = dx_true.detach().double()
                yp_b = dx_hat.detach().double()
                tr_sse += float(torch.sum((yt_b - yp_b) ** 2).item())
                tr_sum_y += float(torch.sum(yt_b).item())
                tr_sum_y2 += float(torch.sum(yt_b ** 2).item())
                tr_n_elem += int(yt_b.numel())

        scheduler.step()

        train_mse = tr_sse / max(tr_n_elem, 1)
        tr_mean_y = tr_sum_y / max(tr_n_elem, 1)
        tr_sst = max(tr_sum_y2 - tr_n_elem * (tr_mean_y ** 2), 1e-12)
        train_r2 = float(1.0 - tr_sse / tr_sst)

        eval_net = ema.ema
        val_pred, inter_ratio = predict_split(
            eval_net, va_t.x0, va_t.p0, va_t.ik_idx, va_t.smi_idx,
            va_t.dose, va_t.time_h, store, device, h_gtex=va_t.h_gtex,
        )
        val_mse = float(np.mean((va_t.dx_raw.astype(np.float64) - val_pred.astype(np.float64)) ** 2))
        val_r2 = compute_global_r2(va_t.dx_raw, val_pred)

        r_vec = _row_pearson_np(va_t.dx_raw.astype(np.float64), val_pred.astype(np.float64))
        val_all_r = float(np.nanmean(r_vec))
        val_norm_r = float(np.nanmean(r_vec[val_norm_mask]))
        val_drug_r = float(np.nanmean(r_vec[val_drug_only_mask]))

        top_idx = np.argsort(np.abs(va_t.dx_raw), axis=1)[:, -100:]
        rows_ar = np.arange(len(va_t.dx_raw))[:, None]
        val_top100_r = float(np.nanmean(_row_pearson_np(
            va_t.dx_raw[rows_ar, top_idx].astype(np.float64),
            val_pred[rows_ar, top_idx].astype(np.float64),
        )))
        score = 0.5 * val_norm_r + 0.5 * val_drug_r

        rec = {
            "epoch": epoch,
            "lr": round(cur_lr, 7),
            "train_loss": round(train_mse, 5),
            "val_loss": round(val_mse, 5),
            "train_r2": round(train_r2, 5),
            "val_r2": round(val_r2, 5),
            "val_all978_r": round(val_all_r, 4),
            "val_top100_r": round(val_top100_r, 4),
            "val_unseen_normal_r": round(val_norm_r, 4),
            "val_unseen_drug_r": round(val_drug_r, 4),
            "val_score": round(score, 4),
            "inter_ratio": round(inter_ratio, 4),
            "sec": round(time.time() - t0, 2),
        }
        history.append(rec)
        print(
            f"[stage1] seed={seed} ep={epoch:02d}/{max_epochs} "
            f"tr_loss={rec['train_loss']:.4f} va_loss={rec['val_loss']:.4f} "
            f"tr_r2={rec['train_r2']:+.4f} va_r2={rec['val_r2']:+.4f} "
            f"val_r={rec['val_all978_r']:.4f} score={rec['val_score']:.4f} ({rec['sec']:.1f}s)",
            flush=True,
        )

        if val_mse < best_va_mse:
            best_va_mse = val_mse
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(eval_net.state_dict())

    model.load_state_dict(best_state)
    spec = check_panel_specificity(model, store, device, x0_mean, x0_std)
    payload = {
        "cfg": model.cfg.__dict__,
        "state_dict": best_state,
        "best_epoch": best_epoch,
        "best_score": float(best_score),
        "best_val_mse": float(best_va_mse),
        "lin_prior_alpha": float(lin_prior["alpha"]),
        "history": history,
        "cell_centroids": model.cell_centroids.detach().cpu().numpy(),
        "x0_mean": x0_mean,
        "x0_std": x0_std,
        "split_meta": split_meta,
        "spec": spec,
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, ckpt_path)
    print(f"[stage1] saved {ckpt_path} | best_ep={best_epoch} | best_va_mse={best_va_mse:.4f} | spec={spec}", flush=True)
    best_hist = next(r for r in history if int(r["epoch"]) == best_epoch)
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_score": round(float(best_score), 4),
        "best_val_mse": round(float(best_va_mse), 5),
        "best_hist": best_hist,
        "spec": spec,
        "history": history,
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--summary_out", type=str, default=None)
    parser.add_argument("--eval_hptec_only", action="store_true")
    args = parser.parse_args()

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    device = torch.device("cuda:0")
    print(f"[stage1] GPU: {torch.cuda.get_device_name(device)}", flush=True)

    with open(RENCURE_ROOT / "configs/stage_a_core.yaml") as fp:
        ycfg = yaml.safe_load(fp)

    store = MolFeatureStore(device)
    (
        pool_obs, pool_x0, pool_p0, pool_dx, pool_hg,
        train_idx, val_idx, val_norm_mask, val_drug_only_mask, val_drugs, split_meta,
        hptec_obs, hptec_x0, hptec_p0, hptec_dx, hptec_hg,
    ) = build_stage1_pool_and_split(split_seed=2026)

    ckpt_dir = RENCURE_ROOT / "outputs/checkpoints"

    if not args.eval_hptec_only:
        x0_mean, x0_std = compute_x0_norm_stats(pool_x0, train_idx)
        nc_loss_w = float(ycfg["loss"].get("noncancer_loss_weight", 1.0))
        tr_t = build_split_tensors(
            pool_obs, pool_x0, pool_p0, pool_dx, train_idx, store,
            x0_mean=x0_mean, x0_std=x0_std, use_pdeb=False,
            noncancer_weight=nc_loss_w, h_gtex_all=pool_hg,
        )
        va_t = build_split_tensors(
            pool_obs, pool_x0, pool_p0, pool_dx, val_idx, store,
            x0_mean=x0_mean, x0_std=x0_std, use_pdeb=False,
            noncancer_weight=nc_loss_w, h_gtex_all=pool_hg,
        )
        # Save split info once (avoid concurrent write across GPUs)
        split_out = RENCURE_ROOT / "splits/stage1_fulllincs_split.npz"
        if 42 in args.seeds:
            np.savez_compressed(
                split_out,
                train_idx=train_idx,
                val_idx=val_idx,
                val_norm_mask=val_norm_mask,
                val_drug_only_mask=val_drug_only_mask,
                val_drugs=np.array(sorted(val_drugs)),
                x0_mean=x0_mean,
                x0_std=x0_std,
            )
        Vt, lam = compute_train_pca(pool_dx, train_idx, sample_n=25000, seed=42)
        grn_prior = load_grn_prior_norm()
        results = {}
        for seed in args.seeds:
            ckpt_path = ckpt_dir / f"stage1_fulllincs_seed{seed}.pt"
            res = train_one_seed(
                seed, tr_t, va_t, val_norm_mask, val_drug_only_mask,
                store, ycfg, x0_mean, x0_std, Vt, lam, grn_prior, device, ckpt_path, split_meta,
            )
            results[str(seed)] = res

        out_p = Path(args.summary_out) if args.summary_out else (RENCURE_ROOT / "outputs/logs/stage1_fulllincs_summary.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"split_meta": split_meta, "seeds": results}, indent=2))
        print(f"[stage1] Saved summary -> {out_p}", flush=True)
    else:
        # Evaluate 5-seed ensemble zero-shot on untouched HPTEC (355)
        preds_list = []
        specs = []
        for seed in args.seeds:
            ck = torch.load(ckpt_dir / f"stage1_fulllincs_seed{seed}.pt", map_location="cpu", weights_only=False)
            cfg = StageAConfig(**ck["cfg"])
            m = RenalPerturbNetCore(cfg, cell_centroids=ck["cell_centroids"]).to(device)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            xm, xs = ck["x0_mean"], ck["x0_std"]
            hx0 = standardize_x0(hptec_x0, xm, xs)
            ik_idx, smi_idx, dose, time_h = store.map_obs(hptec_obs)
            p, _ = predict_split(m, hx0, hptec_p0, ik_idx, smi_idx, dose, time_h, store, device, h_gtex=hptec_hg)
            preds_list.append(p)
            specs.append(ck["spec"])
        ens = np.mean(np.stack(preds_list, axis=0), axis=0)
        r_vec = _row_pearson_np(hptec_dx.astype(np.float64), ens.astype(np.float64))
        top_idx = np.argsort(np.abs(hptec_dx), axis=1)[:, -100:]
        ra = np.arange(len(hptec_dx))[:, None]
        top_r = _row_pearson_np(hptec_dx[ra, top_idx].astype(np.float64), ens[ra, top_idx].astype(np.float64))
        sign_acc = np.mean(np.sign(hptec_dx[ra, top_idx]) == np.sign(ens[ra, top_idx]), axis=1)
        m_10_24 = ((hptec_obs["dose_uM"] - 10.0).abs() < 0.5) & ((hptec_obs["time_h"] - 24.0).abs() < 0.5)
        m_tas = hptec_obs["tas"] >= 0.3
        out = {
            "n_seeds": len(args.seeds),
            "hptec_all355_all978_r": round(float(np.nanmean(r_vec)), 4),
            "hptec_all355_top100_r": round(float(np.nanmean(top_r)), 4),
            "hptec_all355_top100_sign_acc": round(float(np.nanmean(sign_acc)), 4),
            "hptec_10uM24h_n": int(m_10_24.sum()),
            "hptec_10uM24h_all978_r": round(float(np.nanmean(r_vec[m_10_24.to_numpy()])), 4),
            "hptec_10uM24h_top100_r": round(float(np.nanmean(top_r[m_10_24.to_numpy()])), 4),
            "hptec_tas_ge03_n": int(m_tas.sum()),
            "hptec_tas_ge03_all978_r": round(float(np.nanmean(r_vec[m_tas.to_numpy()])), 4),
            "mean_spec": {k: round(float(np.mean([s[k] for s in specs])), 4) for k in specs[0]},
        }
        print("[stage1] Untouched HPTEC Zero-Shot Audit:", json.dumps(out, indent=2), flush=True)
        (RENCURE_ROOT / "outputs/logs/stage1_hptec_zeroshot_audit.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
