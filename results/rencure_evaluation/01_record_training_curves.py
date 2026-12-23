#!/usr/bin/env python3
"""
Record deterministic per-epoch Train/Val Loss and R^2 curves for upgraded RenCure Stage A
(Step A1 non-kidney pretraining -> Step A2 normal-primary & kidney adaptation, seed=42).
Saves results/rencure_evaluation/tables/training_curves.csv without overwriting production checkpoints.
"""

from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import r2_score

ROOT_DIR = Path("/home/dongbiao/RenalPerturbNet")
RENCURE_ROOT = ROOT_DIR / "RenCure"
EVAL_DIR = ROOT_DIR / "results/rencure_evaluation"
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model import RenalPerturbNetCore, StageAConfig
from src.data.dataset import (
    CrossCellPairIndex,
    CrossDomainAnchorIndex,
    MolFeatureStore,
    SplitTensors,
    build_split_tensors,
    compute_cell_centroids,
    compute_drug_mean_table,
    compute_x0_norm_stats,
)
from src.data.features import LINCS_DIR, RENCURE_CACHE_DIR, RENCURE_SPLITS_DIR
from src.models.losses import StageACompositeLoss
from src.models.stage_a_trainer import _batch_from_indices, fast_val_metrics, predict_split, set_seed


def sample_wise_r2(raw_x0: np.ndarray, dx_true: np.ndarray, dx_pred: np.ndarray) -> float:
    x1_true = raw_x0.astype(np.float64) + dx_true.astype(np.float64)
    x1_pred = raw_x0.astype(np.float64) + dx_pred.astype(np.float64)
    scores = [r2_score(x1_true[i], x1_pred[i]) for i in range(len(x1_true))]
    return float(np.mean(scores))


@torch.no_grad()
def eval_split_loss(
    model: RenalPerturbNetCore,
    split: SplitTensors,
    row_subset: np.ndarray,
    store: MolFeatureStore,
    criterion: StageACompositeLoss,
    mu_table: torch.Tensor,
    has_mu_table: torch.Tensor,
    device: torch.device,
    batch_size: int = 1024,
) -> float:
    model.eval()
    losses = []
    weights = []
    for s in range(0, len(row_subset), batch_size):
        rows = row_subset[s : s + batch_size]
        b = _batch_from_indices(split, rows, store, device)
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
            pair_a=None,
            pair_b=None,
        )
        losses.append(float(ldict["total"].item()) * len(rows))
        weights.append(len(rows))
    return float(sum(losses) / sum(weights))


def main() -> None:
    seed = 42
    device = torch.device("cuda:0")
    print(f"[01_curves] Running on {torch.cuda.get_device_name(device)}", flush=True)

    with open(RENCURE_ROOT / "configs/stage_a_core.yaml") as fp:
        ycfg = yaml.safe_load(fp)

    store = MolFeatureStore(device)
    nk_obs = pd.read_parquet(LINCS_DIR / "lincs_nonkidney_obs.parquet")
    k_obs = pd.read_parquet(LINCS_DIR / "lincs_kidney_obs.parquet")
    nk_x0 = np.load(LINCS_DIR / "lincs_nonkidney_X0_l3_978.npy", mmap_mode="r")
    nk_dx = np.load(LINCS_DIR / "lincs_nonkidney_deltaX_978.npy", mmap_mode="r")
    k_x0 = np.load(LINCS_DIR / "lincs_kidney_X0_l3_978.npy", mmap_mode="r")
    k_dx = np.load(LINCS_DIR / "lincs_kidney_deltaX_978.npy", mmap_mode="r")
    p0_npz = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
    hg_npz = np.load(RENCURE_CACHE_DIR / "gtex_cell_context_cache.npz", allow_pickle=True)
    nk_p0, k_p0 = p0_npz["nk_p0"], p0_npz["k_p0"]
    nk_hg, k_hg = hg_npz["nk_hg"], hg_npz["k_hg"]

    sp = np.load(RENCURE_SPLITS_DIR / "exam1_kidney_adapt_splits.npz")
    x0_mean, x0_std = compute_x0_norm_stats(nk_x0, sp["nk_train_idx"])

    nk_tr_idx = sp["nk_train_idx"]
    nk_tr_is_ca = nk_obs.iloc[nk_tr_idx]["is_cancer"].to_numpy(dtype=bool)
    norm_rel_idx = nk_tr_idx[~nk_tr_is_ca]

    nk_tr = build_split_tensors(nk_obs, nk_x0, nk_p0, nk_dx, nk_tr_idx, store, x0_mean=x0_mean, x0_std=x0_std, use_pdeb=True, h_gtex_all=nk_hg)
    nk_norm_tr = build_split_tensors(nk_obs, nk_x0, nk_p0, nk_dx, norm_rel_idx, store, x0_mean=x0_mean, x0_std=x0_std, use_pdeb=True, h_gtex_all=nk_hg)
    nk_va = build_split_tensors(nk_obs, nk_x0, nk_p0, nk_dx, sp["nk_val_idx"], store, x0_mean=x0_mean, x0_std=x0_std, use_pdeb=False, h_gtex_all=nk_hg)
    k_tr = build_split_tensors(k_obs, k_x0, k_p0, k_dx, sp["k_train_idx"], store, x0_mean=x0_mean, x0_std=x0_std, use_pdeb=True, h_gtex_all=k_hg)
    k_va = build_split_tensors(k_obs, k_x0, k_p0, k_dx, sp["k_val_idx"], store, x0_mean=x0_mean, x0_std=x0_std, use_pdeb=False, h_gtex_all=k_hg)

    raw_nk_tr_x0 = np.asarray(nk_x0[nk_tr_idx, :978], dtype=np.float32)
    raw_nk_va_x0 = np.asarray(nk_x0[sp["nk_val_idx"], :978], dtype=np.float32)
    raw_k_tr_x0 = np.asarray(k_x0[sp["k_train_idx"], :978], dtype=np.float32)
    raw_k_va_x0 = np.asarray(k_x0[sp["k_val_idx"], :978], dtype=np.float32)

    nk_eval_rows = np.linspace(0, len(nk_tr.x0) - 1, num=8192, dtype=np.int64)
    nk_val_rows = np.arange(len(nk_va.x0), dtype=np.int64)
    k_tr_rows = np.arange(len(k_tr.x0), dtype=np.int64)
    k_va_rows = np.arange(len(k_va.x0), dtype=np.int64)

    centroids = compute_cell_centroids(nk_tr.x0, nk_tr.cell_ids)
    cfg = StageAConfig(
        p0_dim=store.p0_dim,
        use_gtex_context=bool(ycfg["model"]["use_gtex_context"]),
        gtex_dim=int(ycfg["model"]["gtex_dim"]),
        gtex_dropout=float(ycfg["model"]["gtex_dropout"]),
        inter_rank=int(ycfg["model"]["inter_rank"]),
        ood_center=float(ycfg["model"]["ood_center"]),
        ood_temp=float(ycfg["model"]["ood_temp"]),
        ood_floor=float(ycfg["model"]["ood_floor"]),
        n_centroids=len(centroids),
    )

    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = RenalPerturbNetCore(cfg, cell_centroids=centroids).to(device)

    w_cdiff = float(ycfg["loss"]["w_cell_diff"])
    deg_w = float(ycfg["loss"]["deg_weight"])
    w_cos = float(ycfg["loss"]["w_cos"])
    a1_cfg = ycfg["training"]["step_a1"]
    a2_cfg = ycfg["training"]["step_a2"]

    train_crit = StageACompositeLoss(
        store.W_progeny, deg_weight=deg_w, w_cos=w_cos, w_cell_diff=w_cdiff, inter_l2_weight=float(a1_cfg["inter_l2_weight"])
    ).to(device)
    eval_crit = StageACompositeLoss(
        store.W_progeny, deg_weight=deg_w, w_cos=w_cos, w_cell_diff=0.0, inter_l2_weight=float(a1_cfg["inter_l2_weight"])
    ).to(device)

    mu_table, has_mu_table = compute_drug_mean_table(nk_tr.ik_idx, nk_tr.dx_target, len(store.ik_list), device)
    val_mu_np = mu_table[torch.from_numpy(nk_va.ik_idx).to(device)].cpu().numpy()
    val_has_mu_np = has_mu_table[torch.from_numpy(nk_va.ik_idx).to(device)].cpu().numpy()
    val_noncancer_mask = ~nk_va.is_cancer

    pair_index = CrossCellPairIndex(nk_tr.ik_idx, nk_tr.dose, nk_tr.time_h, nk_tr.cell_ids)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(a1_cfg["lr"]), weight_decay=float(a1_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(a1_cfg["max_epochs"]), eta_min=1e-6)

    n_tr = len(nk_tr.x0)
    bs1 = int(a1_cfg["batch_size"])
    np1 = int(a1_cfg["n_pairs_per_batch"])
    n_rand = bs1 - 2 * np1
    steps_per_epoch = max(1, n_tr // bs1)

    counts = pd.Series(nk_tr.cell_ids).value_counts().to_dict()
    row_p = np.array(
        [(1.0 / math.sqrt(counts[str(c)])) * (1.0 if bool(nk_tr.is_cancer[i]) else 2.5) for i, c in enumerate(nk_tr.cell_ids)],
        dtype=np.float64,
    )
    row_p /= row_p.sum()

    records = []
    global_epoch = 0
    best_score = -1e9
    best_state = None
    best_epoch = -1
    no_imp = 0

    # --- Step A1: Non-Kidney Pretraining ---
    for epoch in range(1, int(a1_cfg["max_epochs"]) + 1):
        t0 = time.time()
        model.train()
        for _ in range(steps_per_epoch):
            r_rows = rng.choice(n_tr, size=n_rand, replace=True, p=row_p)
            pa, pb = pair_index.sample_pairs(np1, rng)
            all_rows = np.concatenate([pa, pb, r_rows])
            pa_t = torch.arange(0, np1, device=device, dtype=torch.long)
            pb_t = torch.arange(np1, 2 * np1, device=device, dtype=torch.long)

            b = _batch_from_indices(nk_tr, all_rows, store, device)
            out = model(b["unimol"], b["ecfp4"], b["rdkit_desc"], b["dose"], b["time_h"], b["x0"], b["p0"], h_gtex=b.get("h_gtex"))
            ldict = train_crit(
                out["dx_hat"], b["dx_target"], out["dx_inter"], b["sw"],
                dx_cell_basal=out["dx_cell_basal"],
                mu_drug=mu_table[b["ik_idx"]], has_mu_drug=has_mu_table[b["ik_idx"]],
                pair_a=pa_t, pair_b=pb_t,
            )
            optimizer.zero_grad(set_to_none=True)
            ldict["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        scheduler.step()
        tr_loss = eval_split_loss(model, nk_tr, nk_eval_rows, store, eval_crit, mu_table, has_mu_table, device)
        va_loss = eval_split_loss(model, nk_va, nk_val_rows, store, eval_crit, mu_table, has_mu_table, device)
        tr_pred, _ = predict_split(
            model, nk_tr.x0[nk_eval_rows], nk_tr.p0[nk_eval_rows],
            nk_tr.ik_idx[nk_eval_rows], nk_tr.smi_idx[nk_eval_rows],
            nk_tr.dose[nk_eval_rows], nk_tr.time_h[nk_eval_rows], store, device, h_gtex=nk_tr.h_gtex[nk_eval_rows],
        )
        va_pred, _ = predict_split(
            model, nk_va.x0, nk_va.p0, nk_va.ik_idx, nk_va.smi_idx,
            nk_va.dose, nk_va.time_h, store, device, h_gtex=nk_va.h_gtex,
        )
        tr_r2 = sample_wise_r2(raw_nk_tr_x0[nk_eval_rows], nk_tr.dx_raw[nk_eval_rows], tr_pred)
        va_r2 = sample_wise_r2(raw_nk_va_x0, nk_va.dx_raw, va_pred)
        tr_all = fast_val_metrics(nk_tr.dx_raw[nk_eval_rows], tr_pred)["all978_r"]
        vm = fast_val_metrics(nk_va.dx_raw, va_pred, val_mu_np, val_has_mu_np, noncancer_mask=val_noncancer_mask)

        global_epoch += 1
        records.append({
            "phase": "Step A1: Non-Kidney Pretraining",
            "global_epoch": global_epoch,
            "phase_epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(va_loss, 5),
            "train_r2": round(tr_r2, 5),
            "val_r2": round(va_r2, 5),
            "train_all978_r": round(tr_all, 5),
            "val_all978_r": round(vm["all978_r"], 5),
        })
        print(f"  [StepA1 ep={epoch:02d}] tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} | tr_r2={tr_r2:.4f} va_r2={va_r2:.4f} | va_all={vm['all978_r']:.4f} ({time.time()-t0:.1f}s)", flush=True)

        if vm["composite"] > best_score:
            best_score = vm["composite"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        elif epoch >= 6:
            no_imp += 1
            if no_imp >= int(a1_cfg["patience"]):
                print(f"  [StepA1] Early stop at ep={epoch}, best_ep={best_epoch}", flush=True)
                break

    model.load_state_dict(best_state)

    # --- Step A2: Normal-Primary & Kidney Domain Adaptation ---
    set_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    comb_ik = np.concatenate([nk_tr.ik_idx, k_tr.ik_idx])
    comb_dx = np.concatenate([nk_tr.dx_target, k_tr.dx_target], axis=0)
    mu2, has_mu2 = compute_drug_mean_table(comb_ik, comb_dx, len(store.ik_list), device)

    train_crit2 = StageACompositeLoss(
        store.W_progeny, deg_weight=deg_w, w_cos=w_cos, w_cell_diff=w_cdiff, inter_l2_weight=float(a2_cfg["inter_l2_weight"])
    ).to(device)
    eval_crit2 = StageACompositeLoss(
        store.W_progeny, deg_weight=deg_w, w_cos=w_cos, w_cell_diff=0.0, inter_l2_weight=float(a2_cfg["inter_l2_weight"])
    ).to(device)

    tr_loss0 = eval_split_loss(model, k_tr, k_tr_rows, store, eval_crit2, mu2, has_mu2, device)
    va_loss0 = eval_split_loss(model, k_va, k_va_rows, store, eval_crit2, mu2, has_mu2, device)
    tr_p0, _ = predict_split(model, k_tr.x0, k_tr.p0, k_tr.ik_idx, k_tr.smi_idx, k_tr.dose, k_tr.time_h, store, device, h_gtex=k_tr.h_gtex)
    va_p0, _ = predict_split(model, k_va.x0, k_va.p0, k_va.ik_idx, k_va.smi_idx, k_va.dose, k_va.time_h, store, device, h_gtex=k_va.h_gtex)
    records.append({
        "phase": "Step A2: Kidney Adaptation",
        "global_epoch": global_epoch + 1,
        "phase_epoch": 0,
        "train_loss": round(tr_loss0, 5),
        "val_loss": round(va_loss0, 5),
        "train_r2": round(sample_wise_r2(raw_k_tr_x0, k_tr.dx_raw, tr_p0), 5),
        "val_r2": round(sample_wise_r2(raw_k_va_x0, k_va.dx_raw, va_p0), 5),
        "train_all978_r": round(fast_val_metrics(k_tr.dx_raw, tr_p0)["all978_r"], 5),
        "val_all978_r": round(fast_val_metrics(k_va.dx_raw, va_p0)["all978_r"], 5),
    })
    global_epoch += 1

    k_counts = pd.Series(k_tr.cell_ids).value_counts().to_dict()
    k_p = np.array([1.0 / (k_counts[str(c)] ** 0.75) for c in k_tr.cell_ids], dtype=np.float64)
    k_p /= k_p.sum()
    n_counts = pd.Series(nk_norm_tr.cell_ids).value_counts().to_dict()
    n_p = np.array([1.0 / math.sqrt(n_counts[str(c)]) for c in nk_norm_tr.cell_ids], dtype=np.float64)
    n_p /= n_p.sum()

    pair_k = CrossDomainAnchorIndex(k_tr.ik_idx, k_tr.dose, k_tr.time_h, k_tr.cell_ids, nk_tr.ik_idx, nk_tr.dose, nk_tr.time_h, nk_tr.cell_ids)
    pair_n = CrossDomainAnchorIndex(nk_norm_tr.ik_idx, nk_norm_tr.dose, nk_norm_tr.time_h, nk_norm_tr.cell_ids, nk_tr.ik_idx, nk_tr.dose, nk_tr.time_h, nk_tr.cell_ids)
    norm_val_idx = np.where(~nk_va.is_cancer)[0]

    optimizer2 = torch.optim.AdamW(model.parameters(), lr=float(a2_cfg["lr"]), weight_decay=float(a2_cfg["weight_decay"]))
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=int(a2_cfg["max_epochs"]), eta_min=1e-6)
    nk_batch = int(a2_cfg["n_kidney_per_batch"])
    half = nk_batch // 2
    steps2 = max(1, int(np.ceil(len(k_tr.x0) / nk_batch)))
    l2_sp_w = float(a2_cfg["l2_sp_weight"])

    best_score2, best_ep2, no_imp2 = -1e9, -1, 0
    for epoch in range(1, int(a2_cfg["max_epochs"]) + 1):
        t0 = time.time()
        model.train()
        for _ in range(steps2):
            k_rows = rng.choice(len(k_tr.x0), size=nk_batch, replace=True, p=k_p)
            norm_rows = rng.choice(len(nk_norm_tr.x0), size=nk_batch, replace=True, p=n_p)
            ank_k, vk = pair_k.match(k_rows[:half], rng)
            ank_n, vn = pair_n.match(norm_rows[:half], rng)

            bk = _batch_from_indices(k_tr, k_rows, store, device)
            bn = _batch_from_indices(nk_norm_tr, norm_rows, store, device)
            ba = _batch_from_indices(nk_tr, np.concatenate([ank_k, ank_n]), store, device)
            cat_b = {k: torch.cat([bk[k], bn[k], ba[k]], dim=0) for k in bk}

            qa_l, qb_l = [], []
            if np.any(vk):
                vp = np.where(vk)[0]; qa_l.append(vp); qb_l.append(vp + 2 * nk_batch)
            if np.any(vn):
                vp = np.where(vn)[0]; qa_l.append(vp + nk_batch); qb_l.append(vp + 2 * nk_batch + half)
            pa_t = torch.from_numpy(np.concatenate(qa_l)).to(device, dtype=torch.long) if qa_l else None
            pb_t = torch.from_numpy(np.concatenate(qb_l)).to(device, dtype=torch.long) if qb_l else None

            out = model(cat_b["unimol"], cat_b["ecfp4"], cat_b["rdkit_desc"], cat_b["dose"], cat_b["time_h"], cat_b["x0"], cat_b["p0"], h_gtex=cat_b.get("h_gtex"))
            ldict = train_crit2(
                out["dx_hat"], cat_b["dx_target"], out["dx_inter"], cat_b["sw"],
                dx_cell_basal=out["dx_cell_basal"], mu_drug=mu2[cat_b["ik_idx"]], has_mu_drug=has_mu2[cat_b["ik_idx"]],
                pair_a=pa_t, pair_b=pb_t,
            )
            l2sp = l2_sp_w * sum(0.5 * (p - anchor_params[n]).pow(2).sum() for n, p in model.named_parameters() if p.requires_grad)
            loss = ldict["total"] + l2sp
            optimizer2.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer2.step()

        scheduler2.step()
        tr_loss = eval_split_loss(model, k_tr, k_tr_rows, store, eval_crit2, mu2, has_mu2, device)
        va_loss = eval_split_loss(model, k_va, k_va_rows, store, eval_crit2, mu2, has_mu2, device)
        tr_pred, _ = predict_split(model, k_tr.x0, k_tr.p0, k_tr.ik_idx, k_tr.smi_idx, k_tr.dose, k_tr.time_h, store, device, h_gtex=k_tr.h_gtex)
        va_pred, _ = predict_split(model, k_va.x0, k_va.p0, k_va.ik_idx, k_va.smi_idx, k_va.dose, k_va.time_h, store, device, h_gtex=k_va.h_gtex)
        nv_pred, _ = predict_split(
            model, nk_va.x0[norm_val_idx], nk_va.p0[norm_val_idx],
            nk_va.ik_idx[norm_val_idx], nk_va.smi_idx[norm_val_idx],
            nk_va.dose[norm_val_idx], nk_va.time_h[norm_val_idx],
            store, device, h_gtex=nk_va.h_gtex[norm_val_idx],
        )
        nv_all = fast_val_metrics(nk_va.dx_raw[norm_val_idx], nv_pred)["all978_r"]
        vm2 = fast_val_metrics(k_va.dx_raw, va_pred)
        score2 = 0.5 * nv_all + 0.5 * vm2["all978_r"]

        tr_r2 = sample_wise_r2(raw_k_tr_x0, k_tr.dx_raw, tr_pred)
        va_r2 = sample_wise_r2(raw_k_va_x0, k_va.dx_raw, va_pred)
        tr_all = fast_val_metrics(k_tr.dx_raw, tr_pred)["all978_r"]

        global_epoch += 1
        records.append({
            "phase": "Step A2: Kidney Adaptation",
            "global_epoch": global_epoch,
            "phase_epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(va_loss, 5),
            "train_r2": round(tr_r2, 5),
            "val_r2": round(va_r2, 5),
            "train_all978_r": round(tr_all, 5),
            "val_all978_r": round(vm2["all978_r"], 5),
        })
        print(f"  [StepA2 ep={epoch:02d}] tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} | tr_r2={tr_r2:.4f} va_r2={va_r2:.4f} | k_va_all={vm2['all978_r']:.4f} ({time.time()-t0:.1f}s)", flush=True)

        if score2 > best_score2:
            best_score2, best_ep2, no_imp2 = score2, epoch, 0
        elif epoch >= 5:
            no_imp2 += 1
            if no_imp2 >= int(a2_cfg["patience"]):
                print(f"  [StepA2] Early stop at ep={epoch}, best_ep={best_ep2}", flush=True)
                break

    out_csv = EVAL_DIR / "tables/training_curves.csv"
    pd.DataFrame(records).to_csv(out_csv, index=False)
    print(f"[01_curves] Saved {len(records)} epoch rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
