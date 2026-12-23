#!/usr/bin/env python3
"""Pretrain GTEx v8 normal-tissue cell state encoder and project LINCS X0 via Stage B calibrator."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
PROC_GTEX_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/gse92743_gtex_paired")
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model import GTExCellStateEncoder, StageBPretrainCalibTranslator
from src.data.features import LINCS_DIR, RENCURE_CACHE_DIR, UPSTREAM_CACHE_DIR, UPSTREAM_SPLITS_DIR


def row_pearson_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    num = np.sum(ac * bc, axis=1)
    den = np.maximum(np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1), 1e-12)
    return num / den


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    d_v8 = np.load(PROC_GTEX_DIR / "gtex_v8_full_2113.npz")
    ckpt_b = torch.load(
        RENCURE_ROOT / "outputs/checkpoints/stageB_gse92743_b1b2_seed42.pt",
        map_location=device,
        weights_only=False,
    )
    rna_mean = ckpt_b["rna_mean"].astype(np.float32)
    rna_std = ckpt_b["rna_std"].astype(np.float32)
    l1_mean = ckpt_b["l1_mean"].astype(np.float32)
    l1_std = ckpt_b["l1_std"].astype(np.float32)
    lm_valid = ckpt_b["lm_valid"].astype(bool)

    y_978 = d_v8["Y_v8_full_2113"][:, :978].astype(np.float32)
    pre_mask = d_v8["pretrain_mask"].astype(bool)

    def norm_rna(arr: np.ndarray) -> np.ndarray:
        z = np.clip((arr - rna_mean) / np.maximum(rna_std, 1e-6), -10.0, 10.0).astype(np.float32)
        z[:, ~lm_valid] = 0.0
        return z

    x_tr = norm_rna(y_978[pre_mask])
    x_va = norm_rna(y_978[~pre_mask])
    print(f"[prepare_gtex_cell_context] Training GTExCellStateEncoder on {len(x_tr)} train / {len(x_va)} val samples...")

    encoder = GTExCellStateEncoder().to(device)
    opt = torch.optim.AdamW(encoder.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=1e-5)
    rng = np.random.default_rng(42)

    x_tr_t = torch.from_numpy(x_tr)
    x_va_t = torch.from_numpy(x_va).to(device)
    lm_t = torch.from_numpy(lm_valid.astype(np.float32)).to(device)

    best_r, best_st = -1.0, None
    for _ in range(40):
        encoder.train()
        perm = rng.permutation(len(x_tr))
        for s in range(0, len(x_tr), 512):
            idx = perm[s : s + 512]
            xb = x_tr_t[idx].to(device)
            rec, _ = encoder(xb, mask_prob=0.25)
            rec_m = rec * lm_t
            loss = F.mse_loss(rec_m, xb) + 0.5 * (1.0 - F.cosine_similarity(rec_m, xb, dim=-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        encoder.eval()
        with torch.no_grad():
            vr, _ = encoder(x_va_t, mask_prob=0.0)
            vr_np = (vr * lm_t).cpu().numpy()
            val_r = float(np.nanmean(row_pearson_np(x_va[:, lm_valid], vr_np[:, lm_valid])))
        if val_r > best_r:
            best_r = val_r
            best_st = copy.deepcopy(encoder.state_dict())

    assert best_r > 0.93, f"Expected GTEx encoder val sample_r > 0.93, got {best_r:.4f}"
    print(f"[prepare_gtex_cell_context] Best GTEx reconstruction val sample_r = {best_r:.4f}")
    encoder.load_state_dict(best_st)
    encoder.eval()

    ckpt_out = RENCURE_ROOT / "outputs/checkpoints/gtex_cell_state_encoder.pt"
    torch.save({"state_dict": best_st, "val_sample_r": best_r, "latent_dim": 128}, ckpt_out)

    stage_b = StageBPretrainCalibTranslator(lm_valid).to(device)
    stage_b.load_state_dict(ckpt_b["state_dict"], strict=True)
    stage_b.eval()

    l1_mean_t = torch.from_numpy(l1_mean).to(device)
    l1_std_t = torch.from_numpy(np.maximum(l1_std, 1e-6)).to(device)
    lm_mask_t = torch.from_numpy(lm_valid.astype(np.float32)).to(device).unsqueeze(0)

    @torch.no_grad()
    def encode_lincs_x0(x0_arr: np.ndarray) -> np.ndarray:
        n = len(x0_arr)
        out = np.empty((n, 128), dtype=np.float32)
        for s in range(0, n, 2048):
            e = min(s + 2048, n)
            xb = torch.from_numpy(np.array(x0_arr[s:e], dtype=np.float32, copy=True)).to(device)
            xz = torch.clamp((xb - l1_mean_t) / l1_std_t, -10.0, 10.0) * lm_mask_t
            x_cal = stage_b.calibrator(xz) * lm_mask_t
            out[s:e] = encoder.encode(x_cal).cpu().numpy()
        return out

    nk_x0 = np.load(LINCS_DIR / "lincs_nonkidney_X0_l3_978.npy", mmap_mode="r")
    k_x0 = np.load(LINCS_DIR / "lincs_kidney_X0_l3_978.npy", mmap_mode="r")
    cancer_x0 = np.load(UPSTREAM_SPLITS_DIR / "cancer_data.npz")["X0_l3_978"]
    immort_x0 = np.load(UPSTREAM_SPLITS_DIR / "kidney_immort_data.npz")["X0_l3_978"]
    primary_x0 = np.load(UPSTREAM_SPLITS_DIR / "kidney_primary_data.npz")["X0_l3_978"]
    panel_x0 = np.load(UPSTREAM_CACHE_DIR / "cell_specificity_panel.npz", allow_pickle=True)["basal_X0_l3_978"]

    cache_out = RENCURE_CACHE_DIR / "gtex_cell_context_cache.npz"
    np.savez_compressed(
        cache_out,
        nk_hg=encode_lincs_x0(nk_x0),
        k_hg=encode_lincs_x0(k_x0),
        cancer_hg=encode_lincs_x0(cancer_x0),
        immort_hg=encode_lincs_x0(immort_x0),
        primary_hg=encode_lincs_x0(primary_x0),
        panel_hg=encode_lincs_x0(panel_x0),
        dae_val_r=np.array([best_r], dtype=np.float32),
    )
    print(f"[prepare_gtex_cell_context] Saved checkpoint -> {ckpt_out} and cache -> {cache_out}")


if __name__ == "__main__":
    main()
