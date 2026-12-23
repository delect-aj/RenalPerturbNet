#!/usr/bin/env python3
"""
Step 5B-B1+B2: Two-Step Zero-Circularity Stage B
  - Step B1: Nonlinear CoreGeneTranslator pretraining on ~15,896 full GTEx v8 real RNA-seq samples (0 val/test donor overlap)
  - Step B2: Same-tube GSE92743 L1000 <-> GTEx v8 PlatformCalibrator + CoreGeneTranslator L2-SP fine-tuning
Benchmarked head-to-head against Broad Official OLS and Ridge on Donor-Disjoint Test Set & Within-Tissue Deviations.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
PROC_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/gse92743_gtex_paired")
PAIRED_NPZ = PROC_DIR / "gse92743_gtex_aligned.npz"
FULL_GTEX_NPZ = PROC_DIR / "gtex_v8_full_2113.npz"
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model import (
    CoreGeneTranslator,
    PlatformCalibrator,
    StageBPretrainCalibTranslator,
    eval_rna_metrics,
    translator_loss,
)
from src.models.stage_a_trainer import set_seed


@torch.no_grad()
def eval_core(model: CoreGeneTranslator, X_z: np.ndarray, Y: np.ndarray, device: torch.device, batch_size: int = 512):
    model.eval()
    n = len(X_z)
    preds = np.empty_like(Y, dtype=np.float32)
    ls = 0.0
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = torch.from_numpy(X_z[s:e]).to(device)
        yb = torch.from_numpy(Y[s:e]).to(device)
        out, _ = model(xb)
        ls += float(translator_loss(out, yb).item()) * (e - s)
        preds[s:e] = out.cpu().numpy()
    return float(ls / n), preds


@torch.no_grad()
def eval_full(model: StageBPretrainCalibTranslator, X_l1_z: np.ndarray, Y: np.ndarray, device: torch.device, batch_size: int = 256):
    model.eval()
    n = len(X_l1_z)
    preds = np.empty_like(Y, dtype=np.float32)
    ls = 0.0
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = torch.from_numpy(X_l1_z[s:e]).to(device)
        yb = torch.from_numpy(Y[s:e]).to(device)
        out, _, _ = model(xb)
        ls += float(translator_loss(out, yb).item()) * (e - s)
        preds[s:e] = out.cpu().numpy()
    return float(ls / n), preds


def within_tissue_metrics(tissues: np.ndarray, Y_true: np.ndarray, Y_pred: np.ndarray, min_count: int = 5) -> Dict[str, float]:
    yr, pr = [], []
    for t in np.unique(tissues):
        mask = tissues == t
        if mask.sum() >= min_count:
            yr.append(Y_true[mask] - Y_true[mask].mean(axis=0, keepdims=True))
            pr.append(Y_pred[mask] - Y_pred[mask].mean(axis=0, keepdims=True))
    return eval_rna_metrics(np.concatenate(yr, axis=0), np.concatenate(pr, axis=0))


def main() -> None:
    device = torch.device("cuda:0")
    print(f"[02b_b1b2] Device: {torch.cuda.get_device_name(device)}", flush=True)

    d_p = np.load(PAIRED_NPZ)
    d_f = np.load(FULL_GTEX_NPZ)

    X_l1_raw = d_p["X_l1000_978"].astype(np.float32)
    Y_v8_paired = d_p["Y_gtex_v8_2113"].astype(np.float32)
    Y_ols_all = d_p["Y_broad_ols_2113"].astype(np.float32)
    lm_valid = d_p["lm_valid_mask"].astype(bool)
    v8_valid = d_p["v8_valid_mask"].astype(bool)
    donors = d_p["donor_ids"]
    tissues = d_p["tissues"]
    spaces = d_p["gene_spaces"]

    non_lm_mask = (np.arange(2113) >= 978) & v8_valid
    tgt_idx = np.where(non_lm_mask)[0]
    tgt_spaces = spaces[tgt_idx]
    sub_bi = np.where(tgt_spaces == "best inferred")[0]
    sub_inf = np.where(tgt_spaces == "inferred")[0]
    sub_825 = np.where((tgt_spaces == "best inferred") | (tgt_spaces == "inferred"))[0]
    sub_unm = np.where(tgt_spaces == "unmeasured")[0]

    # Exact same donor-disjoint split as 02_train_stage_b_gse92743.py
    all_idx = np.arange(len(X_l1_raw))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    trva_idx, test_idx = next(gss1.split(all_idx, groups=donors))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=42)
    tr_rel, va_rel = next(gss2.split(trva_idx, groups=donors[trva_idx]))
    train_idx = trva_idx[tr_rel]
    val_idx = trva_idx[va_rel]

    # Pretraining GTEx v8 data (zero val/test donor overlap)
    pre_mask = d_f["pretrain_mask"].astype(bool)
    Y_pre_full = d_f["Y_v8_full_2113"][pre_mask]
    X_b1_tr_raw = Y_pre_full[:, :978].astype(np.float32)
    Y_b1_tr = Y_pre_full[:, tgt_idx].astype(np.float32)

    rna_mean = X_b1_tr_raw.mean(axis=0, keepdims=True)
    rna_std = np.maximum(X_b1_tr_raw.std(axis=0, keepdims=True), 1e-6)

    def norm_rna978(arr: np.ndarray) -> np.ndarray:
        z = np.clip((arr - rna_mean) / rna_std, -10.0, 10.0).astype(np.float32)
        z[:, ~lm_valid] = 0.0
        return z

    X_b1_tr_z = norm_rna978(X_b1_tr_raw)
    X_b1_va_z = norm_rna978(Y_v8_paired[val_idx, :978])
    Y_rna978_tr_z = norm_rna978(Y_v8_paired[train_idx, :978])

    # Paired L1000 input stats strictly from train_idx
    l1_mean = X_l1_raw[train_idx].mean(axis=0, keepdims=True)
    l1_std = np.maximum(X_l1_raw[train_idx].std(axis=0, keepdims=True), 1e-6)
    X_l1_z = np.clip((X_l1_raw - l1_mean) / l1_std, -10.0, 10.0).astype(np.float32)
    X_l1_z[:, ~lm_valid] = 0.0

    X_tr_l1, Y_tr = X_l1_z[train_idx], Y_v8_paired[train_idx][:, tgt_idx]
    X_va_l1, Y_va = X_l1_z[val_idx], Y_v8_paired[val_idx][:, tgt_idx]
    X_te_l1, Y_te = X_l1_z[test_idx], Y_v8_paired[test_idx][:, tgt_idx]

    print(f"Step B1 GTEx pretrain: {len(X_b1_tr_z)} samples | Step B2 paired train/val/test: {len(X_tr_l1)}/{len(X_va_l1)}/{len(X_te_l1)}")

    # Compute Ridge baseline (exact same as 02_train_stage_b_gse92743.py) & Broad OLS
    Xt = torch.from_numpy(X_tr_l1.astype(np.float64)).to(device)
    Yt = torch.from_numpy(Y_tr.astype(np.float64)).to(device)
    mx, my = Xt.mean(0, keepdim=True), Yt.mean(0, keepdim=True)
    Xc, Yc = Xt - mx, Yt - my
    G, B = Xc.T @ Xc, Xc.T @ Yc
    eye = torch.eye(978, dtype=torch.float64, device=device)
    Xvc = torch.from_numpy(X_va_l1.astype(np.float64)).to(device) - mx
    best_alpha, best_vr, best_W = None, -1e9, None
    for alpha in [10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0, 10000.0]:
        W = torch.linalg.solve(G + alpha * eye, B)
        pv = (Xvc @ W + my).cpu().numpy()
        r = eval_rna_metrics(Y_va, pv)["gene_pearson_mean"]
        if r > best_vr:
            best_vr, best_alpha, best_W = r, alpha, W.cpu().numpy()
    ridge_te_pred = ((X_te_l1.astype(np.float64) - mx.cpu().numpy()) @ best_W + my.cpu().numpy()).astype(np.float32)

    seeds = [42, 43, 44, 45, 46]
    b1_epochs = 30
    b2_epochs = 40
    histories = {}
    best_epochs = {}
    test_preds_seeds = []
    lm_mask_t = torch.from_numpy(lm_valid).to(device)

    for seed in seeds:
        set_seed(seed)
        rng = np.random.default_rng(seed)
        full_model = StageBPretrainCalibTranslator(lm_valid).to(device)

        # --- Step B1: Full GTEx v8 Pretraining ---
        opt1 = torch.optim.AdamW(full_model.core.parameters(), lr=1e-3, weight_decay=1e-3)
        sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=b1_epochs, eta_min=1e-5)
        best_b1_vl, best_b1_state = 1e9, None
        for ep in range(1, b1_epochs + 1):
            full_model.core.train()
            perm = rng.permutation(len(X_b1_tr_z))
            for s in range(0, len(X_b1_tr_z), 256):
                rows = perm[s : s + 256]
                noise = rng.normal(0.0, 0.05, size=(len(rows), 978)).astype(np.float32)
                noise[:, ~lm_valid] = 0.0
                xb = torch.from_numpy(X_b1_tr_z[rows] + noise).to(device)
                yb = torch.from_numpy(Y_b1_tr[rows]).to(device)
                opt1.zero_grad(set_to_none=True)
                pred_b1, pi_b1 = full_model.core(xb)
                l_lb1 = 0.01 * 8.0 * (pi_b1.mean(dim=0) ** 2).sum()
                loss = translator_loss(pred_b1, yb) + l_lb1
                loss.backward()
                torch.nn.utils.clip_grad_norm_(full_model.core.parameters(), 2.0)
                opt1.step()
            sch1.step()
            vl1, vp1 = eval_core(full_model.core, X_b1_va_z, Y_va, device)
            if vl1 < best_b1_vl:
                best_b1_vl = vl1
                best_b1_state = copy.deepcopy(full_model.core.state_dict())

        full_model.core.load_state_dict(best_b1_state)
        b1_m = eval_rna_metrics(Y_va, eval_core(full_model.core, X_b1_va_z, Y_va, device)[1])
        anchor_core = {n: p.detach().clone() for n, p in full_model.core.named_parameters() if p.requires_grad}

        # --- Step B2: Same-Tube L1000 <-> GTEx v8 Calibration & Joint Fine-Tuning ---
        opt2 = torch.optim.AdamW(
            [
                {"params": full_model.calibrator.parameters(), "lr": 1.5e-3, "weight_decay": 5e-3},
                {"params": full_model.core.parameters(), "lr": 2.0e-4, "weight_decay": 5e-3},
            ]
        )
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=b2_epochs, eta_min=1e-5)

        best_b2_vl = 1e9
        best_b2_ep = -1
        best_b2_state = None
        hist = []

        for ep in range(1, b2_epochs + 1):
            t0 = time.time()
            full_model.train()
            perm = rng.permutation(len(X_tr_l1))
            for s in range(0, len(X_tr_l1), 128):
                rows = perm[s : s + 128]
                noise = rng.normal(0.0, 0.05, size=(len(rows), 978)).astype(np.float32)
                noise[:, ~lm_valid] = 0.0
                xb = torch.from_numpy(X_tr_l1[rows] + noise).to(device)
                yb = torch.from_numpy(Y_tr[rows]).to(device)
                yr978_b = torch.from_numpy(Y_rna978_tr_z[rows]).to(device)

                opt2.zero_grad(set_to_none=True)
                pred_1134, x_cal, pi_b2 = full_model(xb)
                l_main = translator_loss(pred_1134, yb)
                l_cal = F.mse_loss(x_cal[:, lm_mask_t], yr978_b[:, lm_mask_t])
                l_lb2 = 0.01 * 8.0 * (pi_b2.mean(dim=0) ** 2).sum()
                l_sp = yb.new_zeros(())
                for n, p in full_model.core.named_parameters():
                    if p.requires_grad:
                        l_sp = l_sp + 0.5 * (p - anchor_core[n]).pow(2).sum()
                loss = l_main + 0.40 * l_cal + l_lb2 + 1e-3 * l_sp
                loss.backward()
                torch.nn.utils.clip_grad_norm_(full_model.parameters(), 2.0)
                opt2.step()
            sch2.step()

            tr_l, tr_p = eval_full(full_model, X_tr_l1, Y_tr, device)
            va_l, va_p = eval_full(full_model, X_va_l1, Y_va, device)
            tr_m = eval_rna_metrics(Y_tr, tr_p)
            va_m = eval_rna_metrics(Y_va, va_p)
            va_unm_m = eval_rna_metrics(Y_va[:, sub_unm], va_p[:, sub_unm])

            rec = {
                "epoch": ep,
                "train_loss": round(tr_l, 5),
                "val_loss": round(va_l, 5),
                "train_r2": tr_m["overall_r2"],
                "val_r2": va_m["overall_r2"],
                "val_gene_r": va_m["gene_pearson_mean"],
                "val_unm309_gene_r": va_unm_m["gene_pearson_mean"],
                "sec": round(time.time() - t0, 2),
            }
            hist.append(rec)
            if va_l < best_b2_vl:
                best_b2_vl = va_l
                best_b2_ep = ep
                best_b2_state = copy.deepcopy({k: v.cpu() for k, v in full_model.state_dict().items()})

        full_model.load_state_dict({k: v.to(device) for k, v in best_b2_state.items()})
        _, te_p = eval_full(full_model, X_te_l1, Y_te, device)
        test_preds_seeds.append(te_p)
        histories[str(seed)] = hist
        best_epochs[str(seed)] = best_b2_ep
        torch.save(
            {
                "state_dict": best_b2_state,
                "best_epoch": best_b2_ep,
                "best_val_loss": best_b2_vl,
                "l1_mean": l1_mean,
                "l1_std": l1_std,
                "rna_mean": rna_mean,
                "rna_std": rna_std,
                "tgt_idx": tgt_idx,
                "lm_valid": lm_valid,
                "history": hist,
            },
            RENCURE_ROOT / f"outputs/checkpoints/stageB_gse92743_b1b2_seed{seed}.pt",
        )
        print(
            f"  [seed={seed}] StepB1 rna_val_r2={b1_m['overall_r2']:.4f} | StepB2 best_ep={best_b2_ep:02d} "
            f"val_loss={best_b2_vl:.4f} val_r2={hist[best_b2_ep-1]['val_r2']:.4f} "
            f"val_gene_r={hist[best_b2_ep-1]['val_gene_r']:.4f} val_unm309_r={hist[best_b2_ep-1]['val_unm309_gene_r']:.4f}",
            flush=True,
        )

    ens_pred = np.mean(test_preds_seeds, axis=0)
    te_tissues = tissues[test_idx]

    def full_eval_block(pred_mat: np.ndarray, include_wt: bool = True) -> Dict:
        out = {
            "bi717": eval_rna_metrics(Y_te[:, sub_bi], pred_mat[:, sub_bi]),
            "inf108": eval_rna_metrics(Y_te[:, sub_inf], pred_mat[:, sub_inf]),
            "sup825": eval_rna_metrics(Y_te[:, sub_825], pred_mat[:, sub_825]),
            "unmeasured309": eval_rna_metrics(Y_te[:, sub_unm], pred_mat[:, sub_unm]),
            "all1134": eval_rna_metrics(Y_te, pred_mat),
        }
        if include_wt:
            out["within_tissue"] = {
                "bi717": within_tissue_metrics(te_tissues, Y_te[:, sub_bi], pred_mat[:, sub_bi]),
                "inf108": within_tissue_metrics(te_tissues, Y_te[:, sub_inf], pred_mat[:, sub_inf]),
                "unmeasured309": within_tissue_metrics(te_tissues, Y_te[:, sub_unm], pred_mat[:, sub_unm]),
                "all1134": within_tissue_metrics(te_tissues, Y_te, pred_mat),
            }
        return out

    ols_bi_pred = Y_ols_all[test_idx][:, tgt_idx[sub_bi]]
    ols_inf_pred = Y_ols_all[test_idx][:, tgt_idx[sub_inf]]
    broad_ols_res = {
        "bi717_vs_gtex_v8": eval_rna_metrics(Y_te[:, sub_bi], ols_bi_pred),
        "inf108_vs_gtex_v8": eval_rna_metrics(Y_te[:, sub_inf], ols_inf_pred),
        "within_tissue": {
            "bi717": within_tissue_metrics(te_tissues, Y_te[:, sub_bi], ols_bi_pred),
            "inf108": within_tissue_metrics(te_tissues, Y_te[:, sub_inf], ols_inf_pred),
        },
    }

    summary = {
        "split_info": {
            "n_b1_pretrain": int(len(X_b1_tr_z)),
            "n_b2_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_test_donor_disjoint": int(len(test_idx)),
        },
        "Broad_Official_OLS": broad_ols_res,
        "Ridge_Baseline": full_eval_block(ridge_te_pred, include_wt=True),
        "RenCure_StageB_B1B2_5Seed": full_eval_block(ens_pred, include_wt=True),
        "histories": histories,
    }
    summary["Ridge_Baseline"]["best_alpha"] = best_alpha
    summary["RenCure_StageB_B1B2_5Seed"]["best_epochs"] = best_epochs

    out_json = RENCURE_ROOT / "outputs/tables/stage_b_gse92743_b1b2_benchmark.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print("\n=== TWO-STEP STAGE B (B1 GTEx PRETRAIN + B2 SAME-TUBE CALIBRATION) TEST BENCHMARK ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "histories"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
