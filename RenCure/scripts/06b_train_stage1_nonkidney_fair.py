#!/usr/bin/env python3
"""Train 5-seed upgraded RenCure Stage 1 strictly on nonkidney_train (129,374 profiles; 0 kidney, 0 A549).

Matches the exact zero-leakage protocol of /home/dongbiao/RenalPerturbNet/results/benchmark/benchmark_results_analysis.ipynb
so Stage 1 comparisons against Drug Average / Ridge / DLEPS / PRnet / UniCure are 100% fair.
Saves outputs/checkpoints/stage1_nonkidney_seed{42..46}.pt.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
sys.path.insert(0, str(RENCURE_ROOT))

from src.data.dataset import MolFeatureStore, build_split_tensors, compute_x0_norm_stats
from src.data.features import LINCS_DIR, RENCURE_CACHE_DIR, RENCURE_SPLITS_DIR

spec06 = importlib.util.spec_from_file_location("s06", str(RENCURE_ROOT / "scripts/06_train_stage1_full_lincs.py"))
s06 = importlib.util.module_from_spec(spec06)
spec06.loader.exec_module(s06)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = parser.parse_args()

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    device = torch.device("cuda:0")
    print(f"[stage1-nk] GPU: {torch.cuda.get_device_name(device)}", flush=True)

    with open(RENCURE_ROOT / "configs/stage_a_core.yaml") as fp:
        ycfg = yaml.safe_load(fp)

    store = MolFeatureStore(device)
    nk_obs = pd.read_parquet(LINCS_DIR / "lincs_nonkidney_obs.parquet")
    nk_x0 = np.load(LINCS_DIR / "lincs_nonkidney_X0_l3_978.npy")
    nk_dx = np.load(LINCS_DIR / "lincs_nonkidney_deltaX_978.npy")
    p0_npz = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
    hg_npz = np.load(RENCURE_CACHE_DIR / "gtex_cell_context_cache.npz", allow_pickle=True)
    nk_p0, nk_hg = p0_npz["nk_p0"], hg_npz["nk_hg"]

    sp = np.load(RENCURE_SPLITS_DIR / "exam1_kidney_adapt_splits.npz")
    tr_idx = sp["nk_train_idx"]
    va_idx = sp["nk_val_idx"]
    assert not (nk_obs.iloc[tr_idx]["cell_id"].astype(str) == "A549").any()

    va_obs = nk_obs.iloc[va_idx]
    va_norm_mask = (~va_obs["is_cancer"].to_numpy(dtype=bool))
    va_drug_mask = (~va_norm_mask)
    if int(va_norm_mask.sum()) == 0:
        va_norm_mask = np.ones(len(va_obs), dtype=bool)
        va_drug_mask = np.ones(len(va_obs), dtype=bool)

    x0_mean, x0_std = compute_x0_norm_stats(nk_x0, tr_idx)
    nc_loss_w = float(ycfg["loss"].get("noncancer_loss_weight", 1.0))
    tr_t = build_split_tensors(nk_obs, nk_x0, nk_p0, nk_dx, tr_idx, store, x0_mean=x0_mean, x0_std=x0_std, use_pdeb=False, noncancer_weight=nc_loss_w, h_gtex_all=nk_hg)
    va_t = build_split_tensors(nk_obs, nk_x0, nk_p0, nk_dx, va_idx, store, x0_mean=x0_mean, x0_std=x0_std, use_pdeb=False, noncancer_weight=nc_loss_w, h_gtex_all=nk_hg)

    Vt, lam = s06.compute_train_pca(nk_dx, tr_idx, sample_n=25000, seed=42)
    grn_prior = s06.load_grn_prior_norm()
    split_meta = {
        "protocol": "nonkidney_train_fair_vs_step3",
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_val_noncancer": int(va_norm_mask.sum()),
        "n_val_cancer": int(va_drug_mask.sum()),
    }
    print("[stage1-nk] Split meta:", json.dumps(split_meta), flush=True)

    ckpt_dir = RENCURE_ROOT / "outputs/checkpoints"
    for seed in args.seeds:
        ckpt_path = ckpt_dir / f"stage1_nonkidney_seed{seed}.pt"
        s06.train_one_seed(
            seed, tr_t, va_t, va_norm_mask, va_drug_mask,
            store, ycfg, x0_mean, x0_std, Vt, lam, grn_prior, device, ckpt_path, split_meta,
        )


if __name__ == "__main__":
    main()
