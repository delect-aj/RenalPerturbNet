#!/usr/bin/env python3
"""
Step 3.5 (B5): Tuned UniCure (FlexPert + Decoder) Trained Strictly on Non-Kidney LINCS.

Uses frozen baseline-only UCE-LoRA cell embeddings (159 cell lines) and Uni-Mol 512-d
molecule embeddings, trains FlexPert + Decoder strictly on nonkidney_train (0 kidney cells)
with UniCure's combined MSE + Cosine-Similarity objective, and evaluates zero-shot on
held-out Unseen Cancer (A549), Unseen Kidney (HA1E, HEK293), and the 50-drug panel.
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

sys.path.insert(0, "/home/dongbiao/RenalPerturbNet/results/benchmark")
import metrics

EXT_DIR = metrics.BENCH_DIR / "external"
UC_DIR = EXT_DIR / "UniCure"
UC_STAGE = EXT_DIR / "UniCure_stage"
sys.path.insert(0, str(UC_DIR))

from model import UniCure  # noqa: E402

DATA_DIR = metrics.DATA_DIR
SPLITS_DIR = metrics.SPLITS_DIR
CACHE_DIR = metrics.BENCH_DIR / "cache"
PRED_DIR = metrics.BENCH_DIR / "predictions"
TABLES_DIR = metrics.BENCH_DIR / "tables"

SEED = 42
BATCH_SIZE = 512
MAX_EPOCHS = 60
PATIENCE = 15


def make_drug_528_tensor(ik_series, dose_arr, ik_to_idx: dict, unimol_t: torch.Tensor, device: torch.device) -> torch.Tensor:
    d_idx = torch.tensor([ik_to_idx[str(ik)] for ik in ik_series], dtype=torch.long, device=device)
    um = unimol_t[d_idx]
    ld = torch.log10(torch.clamp(torch.tensor(dose_arr, dtype=torch.float32, device=device), min=0.0) + 1.0).unsqueeze(1).repeat(1, 16)
    return torch.cat([um, ld], dim=1)


@torch.no_grad()
def predict_unicure(model: UniCure, cell_names, ik_series, dose_arr,
                    cell_to_idx: dict, uce_k5_t: torch.Tensor,
                    ik_to_idx: dict, unimol_t: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    N = len(cell_names)
    c_idx = torch.tensor([cell_to_idx[str(c)] for c in cell_names], dtype=torch.long, device=device)
    drug_528 = make_drug_528_tensor(ik_series, dose_arr, ik_to_idx, unimol_t, device)

    pred_acc = torch.zeros((N, 978), dtype=torch.float32, device=device)
    K = uce_k5_t.shape[0]
    bs = 1024
    for k in range(K):
        for s in range(0, N, bs):
            e = min(s + bs, N)
            cb = uce_k5_t[k, c_idx[s:e]]
            db = drug_528[s:e]
            pred_acc[s:e] += model("pertrub_forward", cb, db)
    return (pred_acc / float(K)).cpu().numpy()


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[B5] Training Tuned UniCure FlexPert+Decoder on {device} (lr=3e-4, MSE+0.5*CosineLoss, epochs={MAX_EPOCHS})", flush=True)

    um_npz = np.load(CACHE_DIR / "unimol_512_by_ik14.npz", allow_pickle=True)
    ik_list = [str(x) for x in um_npz["inchikey_14"].tolist()]
    ik_to_idx = {ik: i for i, ik in enumerate(ik_list)}
    unimol_t = torch.from_numpy(um_npz["emb_512"]).to(device=device, dtype=torch.float32)

    uce_npz = np.load(CACHE_DIR / "uce_cell_emb_159.npz", allow_pickle=True)
    cell_list = [str(x) for x in uce_npz["cell_ids"].tolist()]
    cell_to_idx = {c: i for i, c in enumerate(cell_list)}
    uce_k5_t = torch.from_numpy(uce_npz["emb_k5_1280"]).to(device=device, dtype=torch.float32)

    nk_obs = pd.read_parquet(DATA_DIR / "lincs_nonkidney_obs.parquet", columns=["cell_id", "inchikey_14", "dose_uM"])
    splits = np.load(SPLITS_DIR / "nonkidney_split_indices.npz")
    train_idx, val_idx = splits["train_idx"], splits["val_idx"]
    nk_dx = np.load(DATA_DIR / "lincs_nonkidney_deltaX_978.npy", mmap_mode="r")

    tr_c_idx = torch.tensor([cell_to_idx[str(c)] for c in nk_obs.iloc[train_idx]["cell_id"]], dtype=torch.long, device=device)
    tr_d_idx = torch.tensor([ik_to_idx[str(ik)] for ik in nk_obs.iloc[train_idx]["inchikey_14"]], dtype=torch.long, device=device)
    tr_ld = torch.log10(torch.clamp(torch.tensor(nk_obs.iloc[train_idx]["dose_uM"].to_numpy(dtype=np.float32), device=device), min=0.0) + 1.0).unsqueeze(1).repeat(1, 16)
    tr_y = torch.from_numpy(np.asarray(nk_dx[train_idx, :978], dtype=np.float32)).to(device)

    va_obs = nk_obs.iloc[val_idx]
    va_y_np = np.asarray(nk_dx[val_idx, :978], dtype=np.float32)

    W_prog, _ = metrics.load_progeny_matrix()
    model = UniCure(output_size=978, dropout_rate=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)

    ckpt_path = UC_STAGE / "best_unicure_nonkidney.pt"
    best_val_r = -1e9
    best_epoch = -1
    wait = 0
    history = []
    n_train = len(train_idx)

    for epoch in range(MAX_EPOCHS):
        ep_t0 = time.time()
        model.train()
        perm = torch.randperm(n_train, device=device)
        k_rand = torch.randint(0, 5, (n_train,), device=device)
        loss_sum = 0.0
        steps = 0

        for s in range(0, n_train, BATCH_SIZE):
            b_idx = perm[s : s + BATCH_SIZE]
            cb = uce_k5_t[k_rand[b_idx], tr_c_idx[b_idx]]
            db = torch.cat([unimol_t[tr_d_idx[b_idx]], tr_ld[b_idx]], dim=1)
            yb = tr_y[b_idx]

            optimizer.zero_grad()
            pred = model("pertrub_forward", cb, db)
            mse_loss = F.mse_loss(pred, yb)
            corr_loss = 1.0 - F.cosine_similarity(pred, yb, dim=1).mean()
            loss = mse_loss + 0.5 * corr_loss
            assert torch.isfinite(loss), f"Non-finite loss at epoch {epoch}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(b_idx)
            steps += len(b_idx)

        scheduler.step()
        tr_loss = loss_sum / steps

        va_pred = predict_unicure(model, va_obs["cell_id"], va_obs["inchikey_14"], va_obs["dose_uM"].to_numpy(),
                                  cell_to_idx, uce_k5_t, ik_to_idx, unimol_t, device)
        va_mse = float(np.mean((va_pred - va_y_np) ** 2))
        va_r = float(metrics.evaluate_predictions(va_y_np, va_pred, W_prog)["pearson_top100_deg"].mean())

        rec = {"epoch": epoch + 1, "train_loss": round(tr_loss, 5), "val_mse": round(va_mse, 5), "val_top100_r": round(va_r, 4), "sec": round(time.time() - ep_t0, 2)}
        history.append(rec)

        if va_r > best_val_r:
            best_val_r = va_r
            best_epoch = epoch + 1
            wait = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            wait += 1

        if (epoch + 1) % 5 == 0 or epoch == 0 or wait == 0:
            print(f"  [B5] Epoch {epoch+1:02d}/{MAX_EPOCHS}: tr_loss={tr_loss:.4f}, va_mse={va_mse:.4f}, va_top100_r={va_r:.4f} (best={best_val_r:.4f}@{best_epoch}, {rec['sec']}s)", flush=True)
        if wait >= PATIENCE:
            print(f"[B5] Early stopping at epoch {epoch+1}, best={best_val_r:.4f} @ epoch {best_epoch}", flush=True)
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    c_meta = pd.read_parquet(SPLITS_DIR / "cancer_test.parquet")
    c_data = np.load(SPLITS_DIR / "cancer_data.npz")
    c_pred = predict_unicure(model, c_meta["cell_id"], c_meta["inchikey_14"], c_meta["dose_uM"].to_numpy(),
                             cell_to_idx, uce_k5_t, ik_to_idx, unimol_t, device)
    c_df = metrics.evaluate_predictions(c_data["deltaX_978"], c_pred, W_prog, c_meta)

    imm_meta = pd.read_parquet(SPLITS_DIR / "kidney_immort_test.parquet")
    imm_data = np.load(SPLITS_DIR / "kidney_immort_data.npz")
    imm_pred = predict_unicure(model, imm_meta["cell_id"], imm_meta["inchikey_14"], imm_meta["dose_uM"].to_numpy(),
                               cell_to_idx, uce_k5_t, ik_to_idx, unimol_t, device)
    imm_df = metrics.evaluate_predictions(imm_data["deltaX_978"], imm_pred, W_prog, imm_meta)

    pri_meta = pd.read_parquet(SPLITS_DIR / "kidney_primary_test.parquet")
    pri_data = np.load(SPLITS_DIR / "kidney_primary_data.npz")
    pri_pred = predict_unicure(model, pri_meta["cell_id"], pri_meta["inchikey_14"], pri_meta["dose_uM"].to_numpy(),
                               cell_to_idx, uce_k5_t, ik_to_idx, unimol_t, device)
    pri_df = metrics.evaluate_predictions(pri_data["deltaX_978"], pri_pred, W_prog, pri_meta)

    panel_df = pd.read_parquet(CACHE_DIR / "cell_specificity_panel.parquet")
    panel_npz = np.load(CACHE_DIR / "cell_specificity_panel.npz", allow_pickle=True)
    cell_preds = {}
    for cname in panel_npz["cell_names"]:
        cname = str(cname)
        cell_preds[cname] = predict_unicure(model, [cname] * len(panel_df), panel_df["inchikey_14"], panel_df["dose_uM"].to_numpy(),
                                            cell_to_idx, uce_k5_t, ik_to_idx, unimol_t, device)
    spec_stats = metrics.compute_cell_specificity(cell_preds)

    np.savez_compressed(
        PRED_DIR / "b5_unicure.npz",
        cancer_pred=c_pred,
        immort_pred=imm_pred,
        primary_pred=pri_pred,
        panel_hptec=cell_preds["HPTEC"],
        panel_ha1e=cell_preds["HA1E"],
        panel_a549=cell_preds["A549"],
    )

    summary = {
        "model": "B5_UniCure",
        "elapsed_sec": round(time.time() - t0, 2),
        "best_epoch": best_epoch,
        "best_val_top100_r": round(best_val_r, 4),
        "training_history": history,
        "cancer_overall": metrics.summarize_metrics_df(c_df).to_dict(orient="records"),
        "immort_overall": metrics.summarize_metrics_df(imm_df).to_dict(orient="records"),
        "primary_overall": metrics.summarize_metrics_df(pri_df).to_dict(orient="records"),
        "cell_specificity": spec_stats,
        "gene_coverage": metrics.compute_gene_coverage(metrics.load_core_gene_space().iloc[:978]["gene_symbol"]),
    }
    metrics.save_json(summary, TABLES_DIR / "b5_metrics.json")
    print("[B5 Tuned UniCure] A549:", round(summary["cancer_overall"][0]["pearson_top100_deg_mean"], 4),
          "| HA1E:", round(summary["immort_overall"][0]["pearson_top100_deg_mean"], 4),
          "| HEK293:", round(summary["primary_overall"][0]["pearson_top100_deg_mean"], 4),
          "| Spec:", {k: round(v, 4) for k, v in spec_stats.items() if k.startswith("r_")})


if __name__ == "__main__":
    main()
