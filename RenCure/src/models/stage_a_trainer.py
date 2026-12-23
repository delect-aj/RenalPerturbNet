"""Reusable Stage A (Step A1 + Step A2) domain-generalized trainer and predictor on single GPU."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from src.data.dataset import (
    CrossCellPairIndex,
    CrossDomainAnchorIndex,
    KidneyNonKidneyPairIndex,
    MolFeatureStore,
    SplitTensors,
    compute_cell_centroids,
    compute_drug_mean_table,
)
from src.models.losses import StageACompositeLoss
from src.models.stage_a_core import RenalPerturbNetCore, StageAConfig


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _batch_from_indices(
    split: SplitTensors,
    rows: np.ndarray,
    store: MolFeatureStore,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    ik_t = torch.from_numpy(split.ik_idx[rows]).to(device, non_blocking=True)
    smi_t = torch.from_numpy(split.smi_idx[rows]).to(device, non_blocking=True)
    batch = {
        "ik_idx": ik_t,
        "unimol": store.unimol_table[ik_t],
        "ecfp4": store.ecfp4_table[smi_t].float(),
        "rdkit_desc": store.rdkit_table[smi_t],
        "dose": torch.from_numpy(split.dose[rows]).to(device, non_blocking=True),
        "time_h": torch.from_numpy(split.time_h[rows]).to(device, non_blocking=True),
        "x0": torch.from_numpy(split.x0[rows]).to(device, non_blocking=True),
        "p0": torch.from_numpy(split.p0[rows]).to(device, non_blocking=True),
        "dx_target": torch.from_numpy(split.dx_target[rows]).to(device, non_blocking=True),
        "sw": torch.from_numpy(split.sample_weight[rows]).to(device, non_blocking=True),
    }
    if split.h_gtex is not None:
        batch["h_gtex"] = torch.from_numpy(split.h_gtex[rows]).to(device, non_blocking=True)
    return batch


@torch.no_grad()
def predict_split(
    model: RenalPerturbNetCore,
    x0: np.ndarray,
    p0: np.ndarray,
    ik_idx: np.ndarray,
    smi_idx: np.ndarray,
    dose: np.ndarray,
    time_h: np.ndarray,
    store: MolFeatureStore,
    device: torch.device,
    batch_size: int = 1024,
    h_gtex: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    model.eval()
    n = len(x0)
    preds = np.empty((n, x0.shape[1]), dtype=np.float32)
    inter_ratios = []
    use_gtex = bool(getattr(model.cfg, "use_gtex_context", False))
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        ik_t = torch.from_numpy(ik_idx[s:e]).to(device)
        smi_t = torch.from_numpy(smi_idx[s:e]).to(device)
        hg_t = torch.from_numpy(h_gtex[s:e]).to(device) if (use_gtex and h_gtex is not None) else None
        out = model(
            store.unimol_table[ik_t],
            store.ecfp4_table[smi_t].float(),
            store.rdkit_table[smi_t],
            torch.from_numpy(dose[s:e]).to(device),
            torch.from_numpy(time_h[s:e]).to(device),
            torch.from_numpy(x0[s:e]).to(device),
            torch.from_numpy(p0[s:e]).to(device),
            h_gtex=hg_t,
        )
        preds[s:e] = out["dx_hat"].float().cpu().numpy()
        num = out["dx_inter"].norm(dim=-1).mean().item()
        den = torch.clamp(out["dx_hat"].norm(dim=-1), min=1e-6).mean().item()
        inter_ratios.append(num / den)
    return preds, float(np.mean(inter_ratios))


def _row_pearson_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    num = np.sum(ac * bc, axis=1)
    den = np.maximum(np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1), 1e-12)
    return num / den


def fast_val_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mu_drug: Optional[np.ndarray] = None,
    has_mu: Optional[np.ndarray] = None,
    noncancer_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    yt = y_true.astype(np.float64)
    yp = y_pred.astype(np.float64)

    r_vec = _row_pearson_np(yt, yp)
    all_r = float(np.nanmean(r_vec))
    norm_r = (
        float(np.nanmean(r_vec[noncancer_mask]))
        if (noncancer_mask is not None and bool(np.any(noncancer_mask)))
        else float("nan")
    )

    top_idx = np.argsort(np.abs(yt), axis=1)[:, -100:]
    rows = np.arange(len(yt))[:, None]
    top_r = float(np.nanmean(_row_pearson_np(yt[rows, top_idx], yp[rows, top_idx])))

    dm_r = float("nan")
    if mu_drug is not None and has_mu is not None and np.any(has_mu):
        m = has_mu
        dm_r = float(np.nanmean(_row_pearson_np(yt[m] - mu_drug[m], yp[m] - mu_drug[m])))

    comp = 0.5 * norm_r + 0.5 * all_r if np.isfinite(norm_r) else all_r
    return {"top100_r": top_r, "all978_r": all_r, "norm_all978_r": norm_r, "dm_r": dm_r, "composite": comp}


def train_step_a1(
    nk_train: SplitTensors,
    nk_val: SplitTensors,
    store: MolFeatureStore,
    cfg: StageAConfig,
    seed: int,
    device: torch.device,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    batch_size: int = 512,
    n_pairs: int = 128,
    max_epochs: int = 30,
    min_epochs: int = 6,
    patience: int = 8,
    w_cell_diff: float = 0.70,
    inter_l2_weight: float = 0.03,
    ckpt_path: Optional[Path] = None,
    x0_norm: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[RenalPerturbNetCore, Dict]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    centroids = compute_cell_centroids(nk_train.x0, nk_train.cell_ids)
    cfg_use = copy.deepcopy(cfg)
    cfg_use.n_centroids = len(centroids)
    model = RenalPerturbNetCore(cfg_use, cell_centroids=centroids).to(device)
    criterion = StageACompositeLoss(
        store.W_progeny,
        deg_weight=2.0,
        w_cos=0.75,
        w_cell_diff=w_cell_diff,
        inter_l2_weight=inter_l2_weight,
    ).to(device)

    n_iks = len(store.ik_list)
    mu_table, has_mu_table = compute_drug_mean_table(nk_train.ik_idx, nk_train.dx_target, n_iks, device)
    pair_index = CrossCellPairIndex(nk_train.ik_idx, nk_train.dose, nk_train.time_h, nk_train.cell_ids)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)

    n_tr = len(nk_train.x0)
    n_rand = batch_size - 2 * n_pairs
    steps_per_epoch = max(1, n_tr // batch_size)

    counts = pd.Series(nk_train.cell_ids).value_counts().to_dict()
    is_ca = nk_train.is_cancer if nk_train.is_cancer is not None else np.ones(n_tr, dtype=bool)
    row_p = np.array(
        [(1.0 / math.sqrt(counts[str(c)])) * (1.0 if bool(is_ca[i]) else 2.5)
         for i, c in enumerate(nk_train.cell_ids)],
        dtype=np.float64,
    )
    row_p /= row_p.sum()

    val_mu_np = mu_table[torch.from_numpy(nk_val.ik_idx).to(device)].cpu().numpy()
    val_has_mu_np = has_mu_table[torch.from_numpy(nk_val.ik_idx).to(device)].cpu().numpy()
    val_noncancer_mask = (~nk_val.is_cancer) if nk_val.is_cancer is not None else None

    best_score = -1e9
    best_state = None
    best_epoch = -1
    no_imp = 0
    history: List[Dict] = []

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        ep_losses, ep_cdiff = [], []

        for _ in range(steps_per_epoch):
            r_rows = rng.choice(n_tr, size=n_rand, replace=True, p=row_p)
            if w_cell_diff > 0.0:
                pa, pb = pair_index.sample_pairs(n_pairs, rng)
                all_rows = np.concatenate([pa, pb, r_rows])
                pair_a_t = torch.arange(0, n_pairs, device=device, dtype=torch.long)
                pair_b_t = torch.arange(n_pairs, 2 * n_pairs, device=device, dtype=torch.long)
            else:
                extra = rng.choice(n_tr, size=2 * n_pairs, replace=True, p=row_p)
                all_rows = np.concatenate([extra, r_rows])
                pair_a_t, pair_b_t = None, None

            b = _batch_from_indices(nk_train, all_rows, store, device)
            out = model(
                b["unimol"], b["ecfp4"], b["rdkit_desc"],
                b["dose"], b["time_h"], b["x0"], b["p0"],
                h_gtex=b.get("h_gtex"),
            )
            ldict = criterion(
                out["dx_hat"],
                b["dx_target"],
                out["dx_inter"],
                b["sw"],
                dx_cell_basal=out["dx_cell_basal"],
                mu_drug=mu_table[b["ik_idx"]],
                has_mu_drug=has_mu_table[b["ik_idx"]],
                pair_a=pair_a_t,
                pair_b=pair_b_t,
            )
            optimizer.zero_grad(set_to_none=True)
            ldict["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_losses.append(float(ldict["total"].item()))
            ep_cdiff.append(float(ldict["l_cell_diff"].item()))

        scheduler.step()
        val_pred, inter_ratio = predict_split(
            model, nk_val.x0, nk_val.p0, nk_val.ik_idx, nk_val.smi_idx,
            nk_val.dose, nk_val.time_h, store, device, h_gtex=nk_val.h_gtex,
        )
        vm = fast_val_metrics(nk_val.dx_raw, val_pred, val_mu_np, val_has_mu_np, noncancer_mask=val_noncancer_mask)
        rec = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(ep_losses)), 4),
            "l_cdiff": round(float(np.mean(ep_cdiff)), 4),
            "val_top100_r": round(vm["top100_r"], 4),
            "val_all978_r": round(vm["all978_r"], 4),
            "norm_val_all978_r": round(vm["norm_all978_r"], 4) if np.isfinite(vm["norm_all978_r"]) else None,
            "val_dm_r": round(vm["dm_r"], 4) if np.isfinite(vm["dm_r"]) else None,
            "inter_ratio": round(inter_ratio, 4),
            "sec": round(time.time() - t0, 2),
        }
        history.append(rec)

        if vm["composite"] > best_score:
            best_score = vm["composite"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        elif epoch >= min_epochs:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    if ckpt_path is not None:
        payload = {
            "cfg": model.cfg.__dict__,
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "history": history,
            "cell_centroids": centroids,
        }
        if x0_norm is not None:
            payload["x0_mean"] = x0_norm[0]
            payload["x0_std"] = x0_norm[1]
        torch.save(payload, ckpt_path)
    return model, {"best_epoch": best_epoch, "best_score": float(best_score), "history": history}


def train_step_a2(
    a1_model: RenalPerturbNetCore,
    k_train: SplitTensors,
    k_val: SplitTensors,
    nk_train: SplitTensors,
    store: MolFeatureStore,
    seed: int,
    device: torch.device,
    lr: float = 5e-5,
    weight_decay: float = 1e-2,
    l2_sp_weight: float = 0.02,
    n_kidney_per_batch: int = 96,
    max_epochs: int = 25,
    min_epochs: int = 5,
    patience: int = 7,
    w_cell_diff: float = 0.70,
    inter_l2_weight: float = 0.03,
    ckpt_path: Optional[Path] = None,
    x0_norm: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    nk_val: Optional[SplitTensors] = None,
    nk_norm_train: Optional[SplitTensors] = None,
) -> Tuple[RenalPerturbNetCore, Dict]:
    set_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model = copy.deepcopy(a1_model).to(device)
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    criterion = StageACompositeLoss(
        store.W_progeny,
        deg_weight=2.0,
        w_cos=0.75,
        w_cell_diff=w_cell_diff,
        inter_l2_weight=inter_l2_weight,
    ).to(device)

    n_iks = len(store.ik_list)
    comb_ik = np.concatenate([nk_train.ik_idx, k_train.ik_idx])
    comb_dx = np.concatenate([nk_train.dx_target, k_train.dx_target], axis=0)
    mu_table, has_mu_table = compute_drug_mean_table(comb_ik, comb_dx, n_iks, device)

    use_joint_normal = nk_norm_train is not None and len(nk_norm_train.x0) > 0
    if use_joint_normal:
        k_counts = pd.Series(k_train.cell_ids).value_counts().to_dict()
        k_p = np.array([1.0 / (k_counts[str(c)] ** 0.75) for c in k_train.cell_ids], dtype=np.float64)
        k_p /= k_p.sum()

        n_counts = pd.Series(nk_norm_train.cell_ids).value_counts().to_dict()
        n_p = np.array([1.0 / math.sqrt(n_counts[str(c)]) for c in nk_norm_train.cell_ids], dtype=np.float64)
        n_p /= n_p.sum()

        pair_k = CrossDomainAnchorIndex(
            k_train.ik_idx, k_train.dose, k_train.time_h, k_train.cell_ids,
            nk_train.ik_idx, nk_train.dose, nk_train.time_h, nk_train.cell_ids,
        )
        pair_n = CrossDomainAnchorIndex(
            nk_norm_train.ik_idx, nk_norm_train.dose, nk_norm_train.time_h, nk_norm_train.cell_ids,
            nk_train.ik_idx, nk_train.dose, nk_train.time_h, nk_train.cell_ids,
        )
    else:
        k_counts = pd.Series(k_train.cell_ids).value_counts().to_dict()
        k_p = np.array([1.0 / math.sqrt(k_counts[str(c)]) for c in k_train.cell_ids], dtype=np.float64)
        k_p /= k_p.sum()
        pair_idx = KidneyNonKidneyPairIndex(
            k_train.ik_idx, k_train.dose, k_train.time_h,
            nk_train.ik_idx, nk_train.dose, nk_train.time_h,
        )

    norm_val_idx = (
        np.where(~nk_val.is_cancer)[0]
        if (nk_val is not None and nk_val.is_cancer is not None and bool(np.any(~nk_val.is_cancer)))
        else None
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)

    n_k = len(k_train.x0)
    steps_per_epoch = max(1, int(np.ceil(n_k / n_kidney_per_batch)))

    best_score = -1e9
    best_state = None
    best_epoch = -1
    no_imp = 0
    history: List[Dict] = []

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        ep_losses, ep_l2sp, ep_cdiff = [], [], []

        for _ in range(steps_per_epoch):
            if use_joint_normal:
                k_rows = rng.choice(n_k, size=n_kidney_per_batch, replace=True, p=k_p)
                norm_rows = rng.choice(len(nk_norm_train.x0), size=n_kidney_per_batch, replace=True, p=n_p)
                half = n_kidney_per_batch // 2
                ank_k, vk = pair_k.match(k_rows[:half], rng)
                ank_n, vn = pair_n.match(norm_rows[:half], rng)

                bk = _batch_from_indices(k_train, k_rows, store, device)
                bn = _batch_from_indices(nk_norm_train, norm_rows, store, device)
                ba = _batch_from_indices(nk_train, np.concatenate([ank_k, ank_n]), store, device)
                cat_b = {k: torch.cat([bk[k], bn[k], ba[k]], dim=0) for k in bk}

                if w_cell_diff > 0.0:
                    qa_list, qb_list = [], []
                    if np.any(vk):
                        vp = np.where(vk)[0]
                        qa_list.append(vp)
                        qb_list.append(vp + 2 * n_kidney_per_batch)
                    if np.any(vn):
                        vp = np.where(vn)[0]
                        qa_list.append(vp + n_kidney_per_batch)
                        qb_list.append(vp + 2 * n_kidney_per_batch + half)
                    if qa_list:
                        pair_a_t = torch.from_numpy(np.concatenate(qa_list)).to(device, dtype=torch.long)
                        pair_b_t = torch.from_numpy(np.concatenate(qb_list)).to(device, dtype=torch.long)
                    else:
                        pair_a_t, pair_b_t = None, None
                else:
                    pair_a_t, pair_b_t = None, None
            else:
                k_rows = rng.choice(n_k, size=n_kidney_per_batch, replace=True, p=k_p)
                nk_rows, valid_pair = pair_idx.match_nk(k_rows, rng)
                bk = _batch_from_indices(k_train, k_rows, store, device)
                bnk = _batch_from_indices(nk_train, nk_rows, store, device)
                cat_b = {k: torch.cat([bk[k], bnk[k]], dim=0) for k in bk}
                m = len(k_rows)
                if w_cell_diff > 0.0 and np.any(valid_pair):
                    vp = np.where(valid_pair)[0]
                    pair_a_t = torch.from_numpy(vp).to(device, dtype=torch.long)
                    pair_b_t = torch.from_numpy(vp + m).to(device, dtype=torch.long)
                else:
                    pair_a_t, pair_b_t = None, None

            out = model(
                cat_b["unimol"], cat_b["ecfp4"], cat_b["rdkit_desc"],
                cat_b["dose"], cat_b["time_h"], cat_b["x0"], cat_b["p0"],
                h_gtex=cat_b.get("h_gtex"),
            )
            ldict = criterion(
                out["dx_hat"],
                cat_b["dx_target"],
                out["dx_inter"],
                cat_b["sw"],
                dx_cell_basal=out["dx_cell_basal"],
                mu_drug=mu_table[cat_b["ik_idx"]],
                has_mu_drug=has_mu_table[cat_b["ik_idx"]],
                pair_a=pair_a_t,
                pair_b=pair_b_t,
            )

            l2sp = cat_b["dx_target"].new_zeros(())
            if l2_sp_weight > 0.0:
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        l2sp = l2sp + 0.5 * (p - anchor_params[name]).pow(2).sum()
                l2sp = l2_sp_weight * l2sp

            loss = ldict["total"] + l2sp
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_losses.append(float(ldict["total"].item()))
            ep_l2sp.append(float(l2sp.item()))
            ep_cdiff.append(float(ldict["l_cell_diff"].item()))

        scheduler.step()
        val_pred, inter_ratio = predict_split(
            model, k_val.x0, k_val.p0, k_val.ik_idx, k_val.smi_idx,
            k_val.dose, k_val.time_h, store, device, h_gtex=k_val.h_gtex,
        )
        vm = fast_val_metrics(k_val.dx_raw, val_pred)

        if norm_val_idx is not None:
            nv_hg = nk_val.h_gtex[norm_val_idx] if nk_val.h_gtex is not None else None
            nv_pred, _ = predict_split(
                model, nk_val.x0[norm_val_idx], nk_val.p0[norm_val_idx],
                nk_val.ik_idx[norm_val_idx], nk_val.smi_idx[norm_val_idx],
                nk_val.dose[norm_val_idx], nk_val.time_h[norm_val_idx],
                store, device, h_gtex=nv_hg,
            )
            norm_val_all = float(np.nanmean(_row_pearson_np(nk_val.dx_raw[norm_val_idx], nv_pred)))
            score = 0.5 * norm_val_all + 0.5 * vm["all978_r"]
        else:
            norm_val_all = float("nan")
            score = vm["all978_r"]

        rec = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(ep_losses)), 4),
            "l_cdiff": round(float(np.mean(ep_cdiff)), 4),
            "l2sp": round(float(np.mean(ep_l2sp)), 4),
            "k_val_top100_r": round(vm["top100_r"], 4),
            "k_val_all978_r": round(vm["all978_r"], 4),
            "norm_val_all978_r": round(norm_val_all, 4) if np.isfinite(norm_val_all) else None,
            "inter_ratio": round(inter_ratio, 4),
            "sec": round(time.time() - t0, 2),
        }
        history.append(rec)

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        elif epoch >= min_epochs:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    if ckpt_path is not None:
        payload = {
            "cfg": model.cfg.__dict__,
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "history": history,
            "cell_centroids": model.cell_centroids.detach().cpu().numpy(),
        }
        if x0_norm is not None:
            payload["x0_mean"] = x0_norm[0]
            payload["x0_std"] = x0_norm[1]
        torch.save(payload, ckpt_path)
    return model, {"best_epoch": best_epoch, "best_score": float(best_score), "history": history}
