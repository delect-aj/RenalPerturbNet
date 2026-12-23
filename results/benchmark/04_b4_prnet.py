#!/usr/bin/env python3
"""
Step 3.4 (B4): PRnet (Nat Commun 2024) Trained From Scratch on Pure Non-Kidney Tier 1.
Imports official PGM architecture (PAdaptor, PEncoder, PDecoder) with FCFP4 * log10(dose + 1)
and Gaussian NLL ('GUSS') loss. Zero kidney cells and zero Arena 1 unseen scaffolds during training.
Evaluates Arena 1 (main leak-free), Arena 2 (Tier 2A Zero-Shot), and 50-drug cell-specificity panel.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics

EXT_DIR = metrics.BENCH_DIR / "external"
sys.path.insert(0, str(EXT_DIR / "PRnet"))
from models.PRnet import PGM  # noqa: E402

ALIGNED_DIR = metrics.ALIGNED_DIR
SPLITS_DIR = metrics.SPLITS_DIR
CACHE_DIR = metrics.BENCH_DIR / "cache"
PRED_DIR = metrics.BENCH_DIR / "predictions"
TABLES_DIR = metrics.BENCH_DIR / "tables"

SEED = 42
C_SHIFT = 0.0  # X0_l3_978 is already native positive LINCS Level 3 [2.07, 15.0]
BATCH_SIZE = 512
MAX_EPOCHS = 80
PATIENCE = 15


def weight_init(m):
    if isinstance(m, nn.BatchNorm1d):
        m.weight.data.normal_(1.0, 0.02)
        if m.bias is not None:
            m.bias.data.zero_()
    elif isinstance(m, nn.Linear):
        m.weight.data.normal_(0.0, 0.02)
        if m.bias is not None:
            m.bias.data.zero_()


@torch.no_grad()
def predict_prnet(model: PGM, x0_978: np.ndarray, smi_idx: np.ndarray, log_dose_p1: np.ndarray,
                  fcfp4_t: torch.Tensor, device: torch.device, mc_samples: int = 0) -> np.ndarray:
    """
    Predict deltaX_978 = pred_x1_mean - control_pos.
    If mc_samples == 0, uses deterministic n=0; otherwise averages gene_means over mc_samples Gaussian noise draws.
    """
    model.eval()
    N = len(x0_978)
    out = np.empty((N, 978), dtype=np.float32)
    bs = 1024
    for s in range(0, N, bs):
        e = min(s + bs, N)
        ctrl = torch.from_numpy(np.maximum(x0_978[s:e] + C_SHIFT, 0.0)).to(device=device, dtype=torch.float32)
        si = torch.from_numpy(smi_idx[s:e]).to(device=device, dtype=torch.long)
        dl = torch.from_numpy(log_dose_p1[s:e, None]).to(device=device, dtype=torch.float32)
        c = fcfp4_t[si] * dl

        if mc_samples <= 0:
            noise = torch.zeros((e - s, 10), device=device, dtype=torch.float32)
            rec = model(ctrl, c, noise)
            mean_x1 = rec[:, :978]
        else:
            mean_acc = torch.zeros((e - s, 978), device=device, dtype=torch.float32)
            for _ in range(mc_samples):
                noise = torch.randn((e - s, 10), device=device, dtype=torch.float32)
                mean_acc += model(ctrl, c, noise)[:, :978]
            mean_x1 = mean_acc / float(mc_samples)
        out[s:e] = (mean_x1 - ctrl).cpu().numpy()
    return out


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[B4] Using device: {device}")

    pan_obs = pd.read_parquet(ALIGNED_DIR / "lincs_nonkidney_obs.parquet", columns=["canonical_smiles", "dose_uM"])
    pan_splits = np.load(SPLITS_DIR / "nonkidney_split_indices.npz")
    train_idx = pan_splits["train_idx"]
    val_idx = pan_splits["val_idx"]

    fp_cache = np.load(CACHE_DIR / "fingerprints_cache.npz", allow_pickle=True)
    smi_to_idx = {s: i for i, s in enumerate(fp_cache["smiles"].tolist())}
    fcfp4_t = torch.from_numpy(fp_cache["fcfp4"]).to(device=device, dtype=torch.float32)

    pan_x0 = np.load(ALIGNED_DIR / "lincs_nonkidney_X0_l3_978.npy", mmap_mode="r")
    pan_dx = np.load(ALIGNED_DIR / "lincs_nonkidney_deltaX_978.npy", mmap_mode="r")

    print("[B4] Loading train & val tensors to host memory...")
    tr_x0_np = np.asarray(pan_x0[train_idx, :978], dtype=np.float32)
    tr_dx_np = np.asarray(pan_dx[train_idx, :978], dtype=np.float32)
    tr_ctrl_t = torch.from_numpy(np.maximum(tr_x0_np + C_SHIFT, 0.0))
    tr_tgt_t = torch.from_numpy(np.maximum(tr_x0_np + tr_dx_np + C_SHIFT, 0.0))
    del tr_x0_np, tr_dx_np

    tr_smi_t = torch.from_numpy(np.array([smi_to_idx[s] for s in pan_obs.iloc[train_idx]["canonical_smiles"]], dtype=np.int64))
    tr_ld_t = torch.from_numpy(np.log10(np.maximum(pan_obs.iloc[train_idx]["dose_uM"].to_numpy(dtype=np.float32), 0.0) + 1.0)[:, None])

    va_x0_np = np.asarray(pan_x0[val_idx, :978], dtype=np.float32)
    va_dx_np = np.asarray(pan_dx[val_idx, :978], dtype=np.float32)
    va_ctrl_np = np.maximum(va_x0_np + C_SHIFT, 0.0)
    va_tgt_np = np.maximum(va_x0_np + va_dx_np + C_SHIFT, 0.0)
    va_smi_np = np.array([smi_to_idx[s] for s in pan_obs.iloc[val_idx]["canonical_smiles"]], dtype=np.int64)
    va_ld_np = np.log10(np.maximum(pan_obs.iloc[val_idx]["dose_uM"].to_numpy(dtype=np.float32), 0.0) + 1.0)

    # Initialize official PGM architecture (exact train_lincs.py hyperparams)
    model = PGM(
        x_dim=978,
        c_dim=64,
        n_dim=10,
        hidden_layer_sizes=[128],
        z_dimension=64,
        adaptor_layer_sizes=[128],
        comb_adapt_dim=1024,
        dr_rate=0.05,
    ).to(device)
    model.apply(weight_init)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-8)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-8)
    criterion = nn.GaussianNLLLoss()

    n_train = len(train_idx)
    n_val = len(val_idx)
    ckpt_path = EXT_DIR / "PRnet/best_prnet_lincs_clean.pt"

    W_prog, _ = metrics.load_progeny_matrix()
    best_val_loss = float("inf")
    best_epoch = -1
    wait = 0
    history = []

    print(f"[B4] Training official PRnet PGM on {n_train} pure non-kidney samples (val={n_val})...")
    for epoch in range(MAX_EPOCHS):
        ep_t0 = time.time()
        model.train()
        perm = torch.randperm(n_train)
        tr_loss_sum = 0.0
        n_steps = 0

        for s in range(0, n_train, BATCH_SIZE):
            idx = perm[s : s + BATCH_SIZE]
            if len(idx) < 2:
                continue  # BatchNorm1d requires batch >= 2
            ctrl_b = tr_ctrl_t[idx].to(device, non_blocking=True)
            tgt_b = tr_tgt_t[idx].to(device, non_blocking=True)
            c_b = fcfp4_t[tr_smi_t[idx].to(device)] * tr_ld_t[idx].to(device)
            noise_b = torch.randn((len(idx), 10), device=device, dtype=torch.float32)

            optimizer.zero_grad()
            rec = model(ctrl_b, c_b, noise_b)
            means = rec[:, :978]
            vars_ = F.softplus(rec[:, 978:]) + 1e-6
            loss = criterion(means, tgt_b, vars_)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite PRnet training loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(idx)
            n_steps += len(idx)

        tr_loss = tr_loss_sum / n_steps

        # Validation Gaussian NLL (eval mode, deterministic noise=0)
        model.eval()
        va_loss_sum = 0.0
        va_pred_dx = np.empty((n_val, 978), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, n_val, 1024):
                e = min(s + 1024, n_val)
                ctrl_v = torch.from_numpy(va_ctrl_np[s:e]).to(device)
                tgt_v = torch.from_numpy(va_tgt_np[s:e]).to(device)
                c_v = fcfp4_t[torch.from_numpy(va_smi_np[s:e]).to(device)] * torch.from_numpy(va_ld_np[s:e, None]).to(device)
                noise_v = torch.zeros((e - s, 10), device=device, dtype=torch.float32)
                rec_v = model(ctrl_v, c_v, noise_v)
                means_v = rec_v[:, :978]
                vars_v = F.softplus(rec_v[:, 978:]) + 1e-6
                l_v = criterion(means_v, tgt_v, vars_v)
                va_loss_sum += float(l_v.item()) * (e - s)
                va_pred_dx[s:e] = (means_v - ctrl_v).cpu().numpy()

        va_loss = va_loss_sum / n_val
        # Quick sample DEG pearson_r on subset of 2000 val rows for fast monitoring
        sub_r = metrics.evaluate_predictions(va_dx_np[:2000], va_pred_dx[:2000], W_prog)["pearson_top100_deg"].mean()
        scheduler.step(va_loss)
        cur_lr = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch,
                "train_gnll": round(tr_loss, 6),
                "val_gnll": round(va_loss, 6),
                "val_top100_deg_r_2k": round(float(sub_r), 5),
                "lr": cur_lr,
                "sec": round(time.time() - ep_t0, 2),
            }
        )
        print(f"  Epoch {epoch:03d} | tr_gnll={tr_loss:.4f} | va_gnll={va_loss:.4f} | va_top100_r={sub_r:.4f} | lr={cur_lr:.2e} | {time.time()-ep_t0:.1f}s")

        if va_loss < best_val_loss - 1e-5:
            best_val_loss = va_loss
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"[B4] Early stopping at epoch {epoch} (best epoch {best_epoch}, val_gnll={best_val_loss:.4f})")
                break

    # Load best checkpoint and compare n=0 vs mc_samples=5 on full pan_val
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    val_pred_det = predict_prnet(model, va_x0_np, va_smi_np, va_ld_np, fcfp4_t, device, mc_samples=0)
    val_pred_mc5 = predict_prnet(model, va_x0_np, va_smi_np, va_ld_np, fcfp4_t, device, mc_samples=5)
    r_det = float(metrics.evaluate_predictions(va_dx_np[:4000], val_pred_det[:4000], W_prog)["pearson_top100_deg"].mean())
    r_mc5 = float(metrics.evaluate_predictions(va_dx_np[:4000], val_pred_mc5[:4000], W_prog)["pearson_top100_deg"].mean())
    use_mc = 5 if r_mc5 > r_det else 0
    print(f"[B4] Val inference mode check: det(n=0)={r_det:.4f} vs mc5={r_mc5:.4f} -> using mc_samples={use_mc}")

    # Evaluate Cancer Cell Lines (Known Drugs)
    c_meta = pd.read_parquet(SPLITS_DIR / "cancer_test.parquet")
    c_data = np.load(SPLITS_DIR / "cancer_data.npz")
    c_smi = np.array([smi_to_idx[s] for s in c_meta["canonical_smiles"]], dtype=np.int64)
    c_ld = np.log10(np.maximum(c_meta["dose_uM"].to_numpy(dtype=np.float32), 0.0) + 1.0)
    c_pred = predict_prnet(model, c_data["X0_l3_978"], c_smi, c_ld, fcfp4_t, device, mc_samples=use_mc)
    c_df = metrics.evaluate_predictions(c_data["deltaX_978"], c_pred, W_prog, c_meta)

    # Evaluate Immortalized Kidney (HA1E / NKDBA)
    a1_meta = pd.read_parquet(SPLITS_DIR / "kidney_immort_test.parquet")
    a1_data = np.load(SPLITS_DIR / "kidney_immort_data.npz")
    a1_smi = np.array([smi_to_idx[s] for s in a1_meta["canonical_smiles"]], dtype=np.int64)
    a1_ld = np.log10(np.maximum(a1_meta["dose_uM"].to_numpy(dtype=np.float32), 0.0) + 1.0)
    a1_pred = predict_prnet(model, a1_data["X0_l3_978"], a1_smi, a1_ld, fcfp4_t, device, mc_samples=use_mc)
    a1_df = metrics.evaluate_predictions(a1_data["deltaX_978"], a1_pred, W_prog, a1_meta)

    # Evaluate Primary Kidney (HPTEC)
    a2_meta = pd.read_parquet(SPLITS_DIR / "kidney_primary_test.parquet")
    a2_data = np.load(SPLITS_DIR / "kidney_primary_data.npz")
    a2_smi = np.array([smi_to_idx[s] for s in a2_meta["canonical_smiles"]], dtype=np.int64)
    a2_ld = np.log10(np.maximum(a2_meta["dose_uM"].to_numpy(dtype=np.float32), 0.0) + 1.0)
    a2_pred = predict_prnet(model, a2_data["X0_l3_978"], a2_smi, a2_ld, fcfp4_t, device, mc_samples=use_mc)
    a2_df = metrics.evaluate_predictions(a2_data["deltaX_978"], a2_pred, W_prog, a2_meta)

    # Evaluate Within-LINCS Cell-Specificity Panel
    panel_df = pd.read_parquet(CACHE_DIR / "cell_specificity_panel.parquet")
    panel_npz = np.load(CACHE_DIR / "cell_specificity_panel.npz", allow_pickle=True)
    p_smi = np.array([smi_to_idx[s] for s in panel_df["canonical_smiles"]], dtype=np.int64)
    p_ld = np.log10(np.maximum(panel_df["dose_uM"].to_numpy(dtype=np.float32), 0.0) + 1.0)
    cell_preds = {}
    for idx_c, cname in enumerate(panel_npz["cell_names"]):
        cname = str(cname)
        x0_rep = np.repeat(panel_npz["basal_X0_l3_978"][idx_c][None, :], len(panel_df), axis=0)
        cell_preds[cname] = predict_prnet(model, x0_rep, p_smi, p_ld, fcfp4_t, device, mc_samples=use_mc)
    spec_stats = metrics.compute_cell_specificity(cell_preds)

    np.savez_compressed(
        PRED_DIR / "b4_prnet.npz",
        cancer_pred=c_pred,
        immort_pred=a1_pred,
        primary_pred=a2_pred,
        panel_hptec=cell_preds["HPTEC"],
        panel_ha1e=cell_preds["HA1E"],
        panel_a549=cell_preds["A549"],
    )

    summary = {
        "model": "B4_PRnet",
        "elapsed_sec": round(time.time() - t0, 2),
        "best_epoch": best_epoch,
        "best_val_gnll": round(best_val_loss, 6),
        "eval_mc_samples": use_mc,
        "c_shift": C_SHIFT,
        "training_history": history,
        "cancer_overall": metrics.summarize_metrics_df(c_df).to_dict(orient="records"),
        "immort_overall": metrics.summarize_metrics_df(a1_df).to_dict(orient="records"),
        "primary_overall": metrics.summarize_metrics_df(a2_df).to_dict(orient="records"),
        "cell_specificity": spec_stats,
        "gene_coverage": metrics.compute_gene_coverage(metrics.load_core_gene_space().iloc[:978]["gene_symbol"]),
    }
    metrics.save_json(summary, TABLES_DIR / "b4_metrics.json")
    print("[B4] Summary:\n", json.dumps({k: v for k, v in summary.items() if k != "training_history"}, indent=2))


if __name__ == "__main__":
    main()
