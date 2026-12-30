#!/usr/bin/env python3
"""RenCure-v4.2 Step 2: Train Two Decoupled Perturbation-Domain Heads (Head_WC & Head_Gen).

Key upgrades over v4.1:
  1. Healthy-Reference Perturbation Centering (Head_WC):
       Center each compartment strictly around its train-split healthy reference mean
       (is_healthy == True; fallback to compartment train mean if <2 healthy samples) so
       training vectors represent healthy-to-perturbed kidney state transitions.
  2. Cortical-Balanced Compartment Weighting (Bal-6, pure 1/N_c):
       Assign equal weight 1/6 to each of the 6 cortical disease compartments
       (sc_PT=0, sc_POD=1, sc_FIB=2, sc_EC=3, sc_MC=4, sc_IMM=8) and 0 weight to distal
       medulla compartments (sc_TAL=5, sc_DCT=6, sc_CD=7). Early stopping monitors
       wc_snr_gene_r strictly on cortical validation rows.
  3. Well-Conditioned High-Shrinkage Ridge Warm-Start (alpha=1500.0, rel_l2_sp=0.50):
       Prevents noisy small-eigenvalue inversion under N_cort=624 < P=972 while preserving
       KPMP lineage specificity via compartment-FiLM SwiGLU residuals.
  - Head_Gen (972 -> 1,378, n_comp=1) matches v4.1 (alpha=1000.0, rel_l2_sp=0.30).
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge

ROOT = Path("/public/home/dongb/RenalPerturbNet")
RENCURE_ROOT = ROOT / "RenCure"
RPTEC_DIR = ROOT / "data/processed/human_kidney_perturb"
MULTISTATE_NPZ = ROOT / "data/processed/kidney_multistate_v3/multistate_kidney_scheme_b.npz"
GENETIC_NPZ = ROOT / "data/processed/renalkb_v3/genetic_causal_scheme_b.npz"
CKPT_DIR = RENCURE_ROOT / "outputs/checkpoints"
TABLE_DIR = RENCURE_ROOT / "outputs/tables"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model_v3 import DeltaCausalTranslatorV4

SEEDS = [42, 43, 44, 45, 46]
COMP_NAMES = ["sc_PT", "sc_POD", "sc_FIB", "sc_EC", "sc_MC", "sc_TAL", "sc_DCT", "sc_CD", "sc_IMM"]
CORT_COMPS = [0, 1, 2, 3, 4, 8]


def set_seed(s: int) -> None:
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def row_pearson_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    den = np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1)
    return np.where(den > 1e-12, np.sum(ac * bc, axis=1) / np.maximum(den, 1e-12), np.nan)


def col_pearson_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    den = np.linalg.norm(ac, axis=0) * np.linalg.norm(bc, axis=0)
    return np.where(den > 1e-12, np.sum(ac * bc, axis=0) / np.maximum(den, 1e-12), np.nan)


def wc_snr_gene_r(pred: np.ndarray, tgt: np.ndarray, comp_ids: np.ndarray, snr_mask: np.ndarray) -> Tuple[float, float, float]:
    vals = []
    for c in np.unique(comp_ids):
        m = comp_ids == c
        if m.sum() < 4:
            continue
        sm = snr_mask[int(c)].astype(bool)
        if not sm.any():
            continue
        rc = col_pearson_np(pred[m][:, sm], tgt[m][:, sm])
        vals.extend(rc[np.isfinite(rc)].tolist())
    wc_snr = float(np.mean(vals)) if vals else float("nan")
    glob = float(np.nanmean(col_pearson_np(pred, tgt)))
    samp = float(np.nanmean(row_pearson_np(pred, tgt)))
    return wc_snr, glob, samp


def compute_cos_losses(pred: torch.Tensor, tgt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    l_row = (1.0 - F.cosine_similarity(pred, tgt, dim=1)).mean()
    pc = pred - pred.mean(dim=0, keepdim=True)
    tc = tgt - tgt.mean(dim=0, keepdims=True)
    vg = (pc.norm(dim=0) > 1e-5) & (tc.norm(dim=0) > 1e-5)
    l_col = (1.0 - F.cosine_similarity(pc[:, vg], tc[:, vg], dim=0)).mean() if bool(vg.any()) else pred.new_zeros(())
    return l_row, l_col


def rel_l2_sp(weight: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    return (weight - anchor).pow(2).mean() / anchor.pow(2).mean().clamp_min(1e-8)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== RenCure-v4.2 Step 2: Healthy-Ref Bal-6 Head_WC (a=1500, sp=0.50) + Head_Gen on {device} ===", flush=True)

    m978 = np.load(RPTEC_DIR / "measured_mask_978.npy").astype(bool)
    ms = np.load(MULTISTATE_NPZ, allow_pickle=True)
    X_ms = ms["X_lm"][:, m978].astype(np.float32)
    Y_ms = ms["Y_nonlm"].astype(np.float32)
    comp = ms["compartment_id"].astype(np.int64)
    ish = ms["is_healthy"].astype(bool)
    split = ms["split"].astype(str)
    snr_mask = ms["snr_mask"].astype(bool)
    n_comp = int(len(ms["compartments"]))
    n_lm = int(m978.sum())
    n_nl = int(Y_ms.shape[1])

    tr_ms = split == "train"
    va_ms = split == "val"
    te_ms = split == "test"

    # (1) Healthy-reference centering strictly per compartment using train-split healthy samples ONLY
    X_hr = np.zeros_like(X_ms, dtype=np.float32)
    Y_hr = np.zeros_like(Y_ms, dtype=np.float32)
    comp_x_mean = np.zeros((n_comp, n_lm), dtype=np.float32)
    comp_y_mean = np.zeros((n_comp, n_nl), dtype=np.float32)
    for c in range(n_comp):
        idx_c = comp == c
        if not idx_c.any():
            continue
        th_c = idx_c & tr_ms & ish
        if int(th_c.sum()) < 2:
            th_c = idx_c & tr_ms
            print(f"  [WARN] comp {c} ({COMP_NAMES[c]}): <2 healthy train samples, using train comp mean", flush=True)
        else:
            print(f"  [HR] comp {c} ({COMP_NAMES[c]:6s}): n_healthy_tr={int(th_c.sum()):3d}, n_tr={int((idx_c & tr_ms).sum()):3d}", flush=True)
        ref_x = X_ms[th_c].mean(axis=0, keepdims=True)
        ref_y = Y_ms[th_c].mean(axis=0, keepdims=True)
        comp_x_mean[c] = ref_x.ravel()
        comp_y_mean[c] = ref_y.ravel()
        X_hr[idx_c] = X_ms[idx_c] - ref_x
        Y_hr[idx_c] = Y_ms[idx_c] - ref_y

    wc_x_std = np.maximum(X_hr[tr_ms].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    wc_y_std = np.maximum(Y_hr[tr_ms].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    X_hr_z = np.clip(X_hr / wc_x_std, -8.0, 8.0).astype(np.float32)
    Y_hr_z = np.clip(Y_hr / wc_y_std, -8.0, 8.0).astype(np.float32)

    # (2) Pure 1/N_c Bal-6 cortical compartment weighting (DO NOT multiply by dsw!)
    sw_all = np.zeros(len(X_ms), dtype=np.float32)
    for c in CORT_COMPS:
        mc = (comp == c) & tr_ms
        cnt = int(mc.sum())
        assert cnt > 0, f"No train rows for cortical compartment {c}"
        sw_all[mc] = (1.0 / float(len(CORT_COMPS))) / float(cnt)
    tr_cort_ms = tr_ms & (sw_all > 0.0)
    va_cort_ms = va_ms & np.isin(comp, CORT_COMPS)
    te_cort_ms = te_ms & np.isin(comp, CORT_COMPS)
    sw_all[tr_cort_ms] = sw_all[tr_cort_ms] * float(tr_cort_ms.sum()) / max(float(sw_all[tr_cort_ms].sum()), 1e-8)

    # Sanity check equal total weight per cortical compartment
    for c in CORT_COMPS:
        wc_sum = float(sw_all[(comp == c) & tr_cort_ms].sum())
        print(f"  [Bal-6] comp {c} ({COMP_NAMES[c]:6s}): tr_n={int(((comp==c)&tr_cort_ms).sum()):3d}, weight_sum={wc_sum:.2f}, per_sample={wc_sum/max(int(((comp==c)&tr_cort_ms).sum()),1):.3f}", flush=True)

    # (3) Well-conditioned high-shrinkage Ridge warm-start (alpha=1500.0)
    t_r = time.time()
    W_wc_ridge = Ridge(alpha=1500.0, fit_intercept=False).fit(
        X_hr_z[tr_cort_ms], Y_hr_z[tr_cort_ms], sample_weight=sw_all[tr_cort_ms]
    ).coef_.astype(np.float32)
    print(f"Fitted W_wc_ridge {W_wc_ridge.shape} (Bal-6 HR, alpha=1500) in {time.time() - t_r:.1f}s", flush=True)

    # Genetic causal perturbations (31,082 x 972 -> 1,378)
    gc = np.load(GENETIC_NPZ, allow_pickle=True)
    nl_in_12k = gc["nl_in_12k_mask"].astype(bool)
    n_gen_out = int(nl_in_12k.sum())
    X_gen_raw = gc["dx_lm978"][:, m978].astype(np.float32)
    Y_gen_raw = gc["dx_nl1717"][:, nl_in_12k].astype(np.float32)
    n_gen = len(X_gen_raw)
    print(
        f"SC cortical HR: tr={int(tr_cort_ms.sum())}, va={int(va_cort_ms.sum())}, te={int(te_cort_ms.sum())} | "
        f"Genetic causal: N={n_gen} -> {n_gen_out} genes",
        flush=True,
    )

    X_wc_t = torch.from_numpy(X_hr_z).to(device)
    Y_wc_t = torch.from_numpy(Y_hr_z).to(device)
    comp_t = torch.from_numpy(comp).to(device)
    sw_t = torch.from_numpy(sw_all).to(device)
    snr_mask_t = torch.from_numpy(snr_mask).to(device)

    tr_idx = np.where(tr_cort_ms)[0]
    va_idx = np.where(va_cort_ms)[0]
    te_idx = np.where(te_cort_ms)[0]
    w_tr_norm = sw_t[tr_idx] / sw_t[tr_idx].mean().clamp_min(1e-6)

    wc_cfg = dict(in_dim=n_lm, out_dim=n_nl, hidden_dim=512, n_compartments=n_comp, cond_dim=64, dropout=0.25)
    gen_cfg = dict(in_dim=n_lm, out_dim=n_gen_out, hidden_dim=512, n_compartments=1, cond_dim=16, dropout=0.25)

    summary = []
    for seed in SEEDS:
        ts = time.time()
        set_seed(seed)
        rng = np.random.default_rng(seed)

        # ---- (1) Train Head_WC strictly on Bal-6 cortical Healthy-Ref scRNA ----
        head_wc = DeltaCausalTranslatorV4(**wc_cfg).to(device)
        with torch.no_grad():
            head_wc.lin_skip.weight.copy_(torch.from_numpy(W_wc_ridge).to(device))
            head_wc.res_scale.fill_(0.15)
        w_wc_anchor = head_wc.lin_skip.weight.detach().clone()

        opt_wc = torch.optim.AdamW([
            {"params": list(head_wc.lin_skip.parameters()), "lr": 1.5e-4, "weight_decay": 1e-2},
            {"params": [p for n, p in head_wc.named_parameters() if not n.startswith("lin_skip.")], "lr": 5e-4, "weight_decay": 3e-2},
        ])
        max_ep_wc, pat_wc = 50, 12
        sch_wc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_wc, T_max=max_ep_wc, eta_min=1e-5)
        best_wc_score, best_wc_ep, no_imp = -1e9, 0, 0
        best_wc_state = copy.deepcopy(head_wc.state_dict())

        for ep in range(1, max_ep_wc + 1):
            head_wc.train()
            p_sc = rng.permutation(len(tr_idx))
            for st in range(0, len(p_sc), 128):
                b_loc = p_sc[st : st + 128]
                bt = torch.from_numpy(tr_idx[b_loc]).to(device)
                bw = w_tr_norm[torch.from_numpy(b_loc).to(device)]
                cb = comp_t[bt]

                pred_wc, res_wc = head_wc.forward_with_res(X_wc_t[bt], comp_id=cb)
                tgt_wc = Y_wc_t[bt]
                sm_b = torch.where(snr_mask_t[cb], 1.0, 0.25)
                mse_wc = ((pred_wc - tgt_wc).pow(2) * sm_b).mean(dim=1)
                l_mse_wc = (mse_wc * bw).mean()
                l_row_wc, l_col_wc = compute_cos_losses(pred_wc, tgt_wc)
                loss_wc = l_mse_wc + 0.35 * l_row_wc + 0.25 * l_col_wc
                l_sp_wc = rel_l2_sp(head_wc.lin_skip.weight, w_wc_anchor)
                loss = loss_wc + 0.50 * l_sp_wc + 0.10 * res_wc.pow(2).mean()

                opt_wc.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head_wc.parameters(), 2.0)
                opt_wc.step()
            sch_wc.step()

            head_wc.eval()
            with torch.no_grad():
                vp_wc = head_wc(X_wc_t[va_idx], comp_id=comp_t[va_idx]).cpu().numpy()
                va_snr_r, _, _ = wc_snr_gene_r(vp_wc, Y_hr_z[va_idx], comp[va_idx], snr_mask)
            if va_snr_r > best_wc_score + 1e-5:
                best_wc_score, best_wc_ep, no_imp = va_snr_r, ep, 0
                best_wc_state = copy.deepcopy(head_wc.state_dict())
            else:
                no_imp += 1
                if no_imp >= pat_wc:
                    break

        head_wc.load_state_dict(best_wc_state)
        head_wc.eval()
        with torch.no_grad():
            tp_wc = head_wc(X_wc_t[te_idx], comp_id=comp_t[te_idx]).cpu().numpy()
            te_snr_r, te_glob_r, te_samp_r = wc_snr_gene_r(tp_wc, Y_hr_z[te_idx], comp[te_idx], snr_mask)
            wc_res_eff = float(0.35 * torch.tanh(head_wc.res_scale).item())
            wc_rel_dw = float(rel_l2_sp(head_wc.lin_skip.weight, w_wc_anchor).sqrt().item())

        # ---- (2) Train Head_Gen exclusively on 29,528 causal genetic perturbations (identical to v4.1) ----
        perm_g = rng.permutation(n_gen)
        n_gva = int(round(0.05 * n_gen))
        g_va, g_tr = perm_g[:n_gva], perm_g[n_gva:]

        gx_mu = X_gen_raw[g_tr].mean(axis=0, keepdims=True)
        gx_sd = np.maximum(X_gen_raw[g_tr].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        gy_mu = Y_gen_raw[g_tr].mean(axis=0, keepdims=True)
        gy_sd = np.maximum(Y_gen_raw[g_tr].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        X_gen_z = np.clip((X_gen_raw - gx_mu) / gx_sd, -8.0, 8.0).astype(np.float32)
        Y_gen_z = np.clip((Y_gen_raw - gy_mu) / gy_sd, -8.0, 8.0).astype(np.float32)

        W_gen_ridge = Ridge(alpha=1000.0, fit_intercept=False).fit(X_gen_z[g_tr], Y_gen_z[g_tr]).coef_.astype(np.float32)
        X_gtr_t = torch.from_numpy(X_gen_z[g_tr]).to(device)
        Y_gtr_t = torch.from_numpy(Y_gen_z[g_tr]).to(device)
        X_gva_t = torch.from_numpy(X_gen_z[g_va]).to(device)
        Y_gva_np = Y_gen_z[g_va]

        head_gen = DeltaCausalTranslatorV4(**gen_cfg).to(device)
        with torch.no_grad():
            head_gen.lin_skip.weight.copy_(torch.from_numpy(W_gen_ridge).to(device))
            head_gen.res_scale.fill_(0.15)
        w_gen_anchor = head_gen.lin_skip.weight.detach().clone()

        opt_g = torch.optim.AdamW([
            {"params": list(head_gen.lin_skip.parameters()), "lr": 1.5e-4, "weight_decay": 1e-2},
            {"params": [p for n, p in head_gen.named_parameters() if not n.startswith("lin_skip.")], "lr": 5e-4, "weight_decay": 3e-2},
        ])
        max_ep_g, pat_g = 35, 10
        sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max_ep_g, eta_min=1e-5)
        best_g_score, best_g_ep, no_imp = -1e9, 0, 0
        best_g_state = copy.deepcopy(head_gen.state_dict())

        for ep in range(1, max_ep_g + 1):
            head_gen.train()
            p_g = rng.permutation(len(X_gtr_t))
            for st in range(0, len(p_g), 512):
                gi = torch.from_numpy(p_g[st : st + 512]).to(device)
                gc0 = torch.zeros(len(gi), dtype=torch.long, device=device)
                pred_g, res_g = head_gen.forward_with_res(X_gtr_t[gi], comp_id=gc0)
                tgt_g = Y_gtr_t[gi]
                l_mse_g = F.mse_loss(pred_g, tgt_g)
                l_row_g, l_col_g = compute_cos_losses(pred_g, tgt_g)
                loss_gen = l_mse_g + 0.35 * l_row_g + 0.25 * l_col_g
                l_sp_g = rel_l2_sp(head_gen.lin_skip.weight, w_gen_anchor)
                loss = loss_gen + 0.30 * l_sp_g + 0.10 * res_g.pow(2).mean()

                opt_g.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head_gen.parameters(), 2.0)
                opt_g.step()
            sch_g.step()

            head_gen.eval()
            with torch.no_grad():
                cid0 = torch.zeros(len(X_gva_t), dtype=torch.long, device=device)
                vp_g = head_gen(X_gva_t, comp_id=cid0).cpu().numpy()
                g_val_cos = float(np.nanmean(row_pearson_np(vp_g, Y_gva_np)))
            if g_val_cos > best_g_score + 1e-5:
                best_g_score, best_g_ep, no_imp = g_val_cos, ep, 0
                best_g_state = copy.deepcopy(head_gen.state_dict())
            else:
                no_imp += 1
                if no_imp >= pat_g:
                    break

        head_gen.load_state_dict(best_g_state)
        head_gen.eval()
        with torch.no_grad():
            g_res_eff = float(0.35 * torch.tanh(head_gen.res_scale).item())
            g_rel_dw = float(rel_l2_sp(head_gen.lin_skip.weight, w_gen_anchor).sqrt().item())

        print(
            f"  [Seed {seed}] ({time.time()-ts:.1f}s) | "
            f"Head_WC(Bal6-HR) ep={best_wc_ep:2d} te_snr_r={te_snr_r:.4f} glob_r={te_glob_r:.4f} samp_r={te_samp_r:.4f} (res={wc_res_eff:.3f}, rel_dw={wc_rel_dw:.3f}) | "
            f"Head_Gen ep={best_g_ep:2d} val_r={best_g_score:.4f} (res={g_res_eff:.3f}, rel_dw={g_rel_dw:.3f})",
            flush=True,
        )

        torch.save({
            "version": "v4.2_bal6_hr_a1500_sp050",
            "head_wc_state": {k: v.cpu() for k, v in best_wc_state.items()},
            "head_gen_state": {k: v.cpu() for k, v in best_g_state.items()},
            "wc_cfg": wc_cfg,
            "gen_cfg": gen_cfg,
            "seed": seed,
            "compartments": COMP_NAMES,
            "cortical_compartments": CORT_COMPS,
            "nl_in_12k_mask": nl_in_12k,
            "wc_x_std": wc_x_std.ravel(),
            "wc_y_std": wc_y_std.ravel(),
            "comp_x_mean": comp_x_mean,
            "comp_y_mean": comp_y_mean,
            "wc_best_ep": best_wc_ep,
            "wc_val_snr_r": best_wc_score,
            "wc_test_snr_r": te_snr_r,
            "wc_test_glob_r": te_glob_r,
            "wc_test_samp_r": te_samp_r,
            "wc_rel_dw": wc_rel_dw,
            "wc_res_eff": wc_res_eff,
            "gen_best_ep": best_g_ep,
            "gen_val_r": best_g_score,
            "gen_rel_dw": g_rel_dw,
            "gen_res_eff": g_res_eff,
        }, CKPT_DIR / f"delta_causal_v42_seed{seed}.pt")
        summary.append({
            "seed": seed, "wc_best_ep": best_wc_ep, "wc_val_snr_r": best_wc_score,
            "wc_test_snr_r": te_snr_r, "wc_test_glob_r": te_glob_r, "wc_test_samp_r": te_samp_r,
            "wc_rel_dw": wc_rel_dw, "wc_res_eff": wc_res_eff,
            "gen_best_ep": best_g_ep, "gen_val_r": best_g_score, "gen_rel_dw": g_rel_dw, "gen_res_eff": g_res_eff,
        })

    out_json = TABLE_DIR / "delta_causal_v42_summary.json"
    out_json.write_text(json.dumps({"version": "v4.2_bal6_hr_a1500_sp050", "seeds": summary}, indent=2))
    print(f"Done Step 2 (v4.2 dual-head) in {time.time() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
