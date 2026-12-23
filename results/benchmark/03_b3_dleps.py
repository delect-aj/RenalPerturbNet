#!/usr/bin/env python3
"""
Step 3.3 (B3): DLEPS Trained From Scratch Strictly on Non-Kidney LINCS.

Freezes DLEPS's pretrained ZINC Grammar-VAE chemical encoder (56-d latent loaded
from external/DLEPS_30000.h5, trained strictly on chemical SMILES grammar with zero
gene expression data) and trains DLEPS's exact 5-layer cell-agnostic MLP
(56 -> 1024 -> 1024 -> 1024 -> 1024 -> 978, ReLU/ReLU/ReLU/Tanh/Linear, p=0.25)
strictly on nonkidney_train, then evaluates on the matched unseen cell-type tests.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import h5py
import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem

sys.path.insert(0, "/home/dongbiao/RenalPerturbNet/results/benchmark")
import metrics

EXT_DIR = metrics.BENCH_DIR / "external"
sys.path.insert(0, str(EXT_DIR / "DLEPS/code/DLEPS"))
import zinc_grammar  # noqa: E402

DATA_DIR = metrics.DATA_DIR
SPLITS_DIR = metrics.SPLITS_DIR
CACHE_DIR = metrics.BENCH_DIR / "cache"
PRED_DIR = metrics.BENCH_DIR / "predictions"
TABLES_DIR = metrics.BENCH_DIR / "tables"

SEED = 42
BATCH_SIZE = 512
MAX_EPOCHS = 40
PATIENCE = 10
MAX_LEN = 277

_PRODS = zinc_grammar.GCFG.productions()
_N_CHARS = len(_PRODS)
_PROD_MAP = {p: i for i, p in enumerate(_PRODS)}
_LONG_TOKENS = [a for a in list(zinc_grammar.GCFG._lexical_index.keys()) if len(a) > 1]
_REPS = ["$", "%", "^"]
_WORKER_PARSER = None


def _init_worker():
    global _WORKER_PARSER
    _WORKER_PARSER = nltk.ChartParser(zinc_grammar.GCFG)


def _tokenize(smi: str) -> list[str]:
    for a, r in zip(_LONG_TOKENS, _REPS):
        smi = smi.replace(a, r)
    return [_LONG_TOKENS[_REPS.index(ch)] if ch in _REPS else ch for ch in smi]


def _parse_single_smiles(smi: str) -> tuple[bool, list[int]]:
    global _WORKER_PARSER
    if _WORKER_PARSER is None:
        _WORKER_PARSER = nltk.ChartParser(zinc_grammar.GCFG)
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            return False, []
        can = Chem.MolToSmiles(mol)
        tree = next(_WORKER_PARSER.parse(_tokenize(can)))
        idxs = [_PROD_MAP[p] for p in tree.productions()]
        return True, idxs[:MAX_LEN]
    except Exception:
        return False, []


def encode_grammar_onehot_batch(parsed_items: list[tuple[bool, list[int]]]) -> np.ndarray:
    arr = np.zeros((len(parsed_items), MAX_LEN, _N_CHARS), dtype=np.float32)
    for i, (ok, idxs) in enumerate(parsed_items):
        if not ok or len(idxs) == 0:
            arr[i, :, -1] = 1.0
            continue
        n = min(len(idxs), MAX_LEN)
        arr[i, np.arange(n), idxs[:n]] = 1.0
        if n < MAX_LEN:
            arr[i, n:, -1] = 1.0
    return arr


def build_or_load_z56_cache(device: torch.device) -> tuple[list[str], np.ndarray]:
    cache_path = CACHE_DIR / "dleps_z56_by_ik14.npz"
    if cache_path.exists():
        z_npz = np.load(cache_path, allow_pickle=True)
        print(f"[B3] Loaded cached ZINC Grammar-VAE z56: {z_npz['z_56'].shape}", flush=True)
        return [str(x) for x in z_npz["inchikey_14"].tolist()], z_npz["z_56"].astype(np.float32)

    t0 = time.time()
    nk_df = pd.read_parquet(DATA_DIR / "lincs_nonkidney_obs.parquet", columns=["inchikey_14", "canonical_smiles"])
    kid_df = pd.read_parquet(DATA_DIR / "lincs_kidney_obs.parquet", columns=["inchikey_14", "canonical_smiles"])
    both = pd.concat([nk_df, kid_df], ignore_index=True).drop_duplicates("inchikey_14").reset_index(drop=True)
    iks = both["inchikey_14"].astype(str).tolist()
    smis = both["canonical_smiles"].astype(str).tolist()
    print(f"[B3] Precomputing DLEPS ZINC Grammar-VAE z56 for {len(iks):,} unique drugs using 16 workers...", flush=True)

    with mp.Pool(processes=16, initializer=_init_worker) as pool:
        parsed = list(pool.map(_parse_single_smiles, smis, chunksize=64))
    parsed_mask = np.array([ok for ok, _ in parsed], dtype=bool)
    print(f"[B3] Parsed {int(parsed_mask.sum()):,} / {len(iks):,} SMILES in {time.time() - t0:.1f}s", flush=True)

    with h5py.File(EXT_DIR / "DLEPS_30000.h5", "r") as f:
        mw = f["model_weights"]
        def get_wb(layer: str, sub: str) -> tuple[torch.Tensor, torch.Tensor]:
            w = torch.from_numpy(mw[layer][sub]["kernel:0"][:]).to(device=device, dtype=torch.float32)
            b = torch.from_numpy(mw[layer][sub]["bias:0"][:]).to(device=device, dtype=torch.float32)
            return w, b
        c1w, c1b = get_wb("conv_1", "conv_1_2")
        c2w, c2b = get_wb("conv_2", "conv_2_2")
        c3w, c3b = get_wb("conv_3", "conv_3_2")
        d1w, d1b = get_wb("dense_1", "dense_1_2")
        zmw, zmb = get_wb("z_mean", "z_mean_2")

    z56 = np.zeros((len(iks), 56), dtype=np.float32)
    bs = 256
    with torch.no_grad():
        for s in range(0, len(iks), bs):
            e = min(s + bs, len(iks))
            x_np = encode_grammar_onehot_batch(parsed[s:e])
            x = torch.from_numpy(x_np).to(device=device, dtype=torch.float32).permute(0, 2, 1)
            x = F.relu(F.conv1d(x, c1w.permute(2, 1, 0), c1b))
            x = F.relu(F.conv1d(x, c2w.permute(2, 1, 0), c2b))
            x = F.relu(F.conv1d(x, c3w.permute(2, 1, 0), c3b))
            x = x.permute(0, 2, 1).contiguous().view(x.size(0), -1)
            x = F.relu(x @ d1w + d1b)
            z = x @ zmw + zmb
            z56[s:e] = z.cpu().numpy()

    if (~parsed_mask).any():
        z_mean_valid = z56[parsed_mask].mean(axis=0, keepdims=True)
        z56[~parsed_mask] = z_mean_valid

    np.savez_compressed(
        cache_path,
        inchikey_14=np.array(iks, dtype=object),
        z_56=z56,
        parsed_mask=parsed_mask,
    )
    print(f"[B3] Saved {cache_path} in {time.time() - t0:.1f}s total", flush=True)
    return iks, z56


class DLEPSMLP(nn.Module):
    """Exact cell-agnostic 5-layer expression decoder from DLEPS (56 -> 978)."""

    def __init__(self, in_dim: int = 56, out_dim: int = 978, drop: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(1024, 1024),
            nn.Tanh(),
            nn.Dropout(drop),
            nn.Linear(1024, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


@torch.no_grad()
def predict_dleps(model: nn.Module, ik_series, ik_to_idx: dict[str, int], z56_t: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    d_idx = torch.tensor([ik_to_idx[str(ik)] for ik in ik_series], dtype=torch.long, device=device)
    preds = []
    for s in range(0, len(d_idx), 2048):
        preds.append(model(z56_t[d_idx[s : s + 2048]]).cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[B3] Running DLEPS (frozen ZINC Grammar-VAE + trained 5-layer MLP) on {device}", flush=True)

    iks, z56_np = build_or_load_z56_cache(device)
    ik_to_idx = {ik: i for i, ik in enumerate(iks)}
    z56_t = torch.from_numpy(z56_np).to(device=device, dtype=torch.float32)

    nk_obs = pd.read_parquet(DATA_DIR / "lincs_nonkidney_obs.parquet", columns=["inchikey_14"])
    splits = np.load(SPLITS_DIR / "nonkidney_split_indices.npz")
    train_idx, val_idx = splits["train_idx"], splits["val_idx"]
    nk_dx = np.load(DATA_DIR / "lincs_nonkidney_deltaX_978.npy", mmap_mode="r")

    tr_d_idx = torch.tensor([ik_to_idx[str(ik)] for ik in nk_obs.iloc[train_idx]["inchikey_14"]], dtype=torch.long, device=device)
    tr_y = torch.from_numpy(np.asarray(nk_dx[train_idx, :978], dtype=np.float32)).to(device)
    va_obs = nk_obs.iloc[val_idx]
    va_y_np = np.asarray(nk_dx[val_idx, :978], dtype=np.float32)

    W_prog, _ = metrics.load_progeny_matrix()
    model = DLEPSMLP(in_dim=56, out_dim=978, drop=0.25).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)

    ckpt_path = CACHE_DIR / "best_dleps_nonkidney.pt"
    best_val_r = -1e9
    best_epoch = -1
    wait = 0
    history = []
    n_train = len(train_idx)

    for epoch in range(MAX_EPOCHS):
        ep_t0 = time.time()
        model.train()
        perm = torch.randperm(n_train, device=device)
        loss_sum = 0.0
        steps = 0

        for s in range(0, n_train, BATCH_SIZE):
            b_idx = perm[s : s + BATCH_SIZE]
            zb = z56_t[tr_d_idx[b_idx]]
            yb = tr_y[b_idx]

            optimizer.zero_grad()
            pred = model(zb)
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

        va_pred = predict_dleps(model, va_obs["inchikey_14"], ik_to_idx, z56_t, device)
        va_mse = float(np.mean((va_pred - va_y_np) ** 2))
        va_r = float(metrics.evaluate_predictions(va_y_np, va_pred, W_prog)["pearson_top100_deg"].mean())

        rec = {
            "epoch": epoch + 1,
            "train_loss": round(tr_loss, 5),
            "val_mse": round(va_mse, 5),
            "val_top100_r": round(va_r, 4),
            "sec": round(time.time() - ep_t0, 2),
        }
        history.append(rec)

        if va_r > best_val_r:
            best_val_r = va_r
            best_epoch = epoch + 1
            wait = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            wait += 1

        if (epoch + 1) % 5 == 0 or epoch == 0 or wait == 0:
            print(f"  [B3] Epoch {epoch+1:02d}/{MAX_EPOCHS}: tr_loss={tr_loss:.4f}, va_mse={va_mse:.4f}, va_top100_r={va_r:.4f} (best={best_val_r:.4f}@{best_epoch}, {rec['sec']}s)", flush=True)
        if wait >= PATIENCE:
            print(f"[B3] Early stopping at epoch {epoch+1}, best={best_val_r:.4f} @ epoch {best_epoch}", flush=True)
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    c_meta = pd.read_parquet(SPLITS_DIR / "cancer_test.parquet")
    c_data = np.load(SPLITS_DIR / "cancer_data.npz")
    c_pred = predict_dleps(model, c_meta["inchikey_14"], ik_to_idx, z56_t, device)
    c_df = metrics.evaluate_predictions(c_data["deltaX_978"], c_pred, W_prog, c_meta)

    imm_meta = pd.read_parquet(SPLITS_DIR / "kidney_immort_test.parquet")
    imm_data = np.load(SPLITS_DIR / "kidney_immort_data.npz")
    imm_pred = predict_dleps(model, imm_meta["inchikey_14"], ik_to_idx, z56_t, device)
    imm_df = metrics.evaluate_predictions(imm_data["deltaX_978"], imm_pred, W_prog, imm_meta)

    pri_meta = pd.read_parquet(SPLITS_DIR / "kidney_primary_test.parquet")
    pri_data = np.load(SPLITS_DIR / "kidney_primary_data.npz")
    pri_pred = predict_dleps(model, pri_meta["inchikey_14"], ik_to_idx, z56_t, device)
    pri_df = metrics.evaluate_predictions(pri_data["deltaX_978"], pri_pred, W_prog, pri_meta)

    panel_df = pd.read_parquet(CACHE_DIR / "cell_specificity_panel.parquet")
    panel_pred = predict_dleps(model, panel_df["inchikey_14"], ik_to_idx, z56_t, device)
    cell_preds = {"HPTEC": panel_pred.copy(), "HA1E": panel_pred.copy(), "A549": panel_pred.copy()}
    spec_stats = metrics.compute_cell_specificity(cell_preds)

    np.savez_compressed(
        PRED_DIR / "b3_dleps.npz",
        cancer_pred=c_pred,
        immort_pred=imm_pred,
        primary_pred=pri_pred,
        panel_hptec=cell_preds["HPTEC"],
        panel_ha1e=cell_preds["HA1E"],
        panel_a549=cell_preds["A549"],
    )

    summary = {
        "model": "B3_DLEPS",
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
    metrics.save_json(summary, TABLES_DIR / "b3_metrics.json")
    print(
        "[B3 Leak-Free DLEPS] A549:", round(summary["cancer_overall"][0]["pearson_top100_deg_mean"], 4),
        "| HA1E:", round(summary["immort_overall"][0]["pearson_top100_deg_mean"], 4),
        "| HEK293:", round(summary["primary_overall"][0]["pearson_top100_deg_mean"], 4),
        "| Spec:", {k: round(v, 4) for k, v in spec_stats.items() if k.startswith("r_")},
    )


if __name__ == "__main__":
    main()
