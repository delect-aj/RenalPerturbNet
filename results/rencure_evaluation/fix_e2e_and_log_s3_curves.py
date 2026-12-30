#!/usr/bin/env python3
"""1) Fix E2E natural-scale 3-branch fusion in stage3_end2end_2070_non_ols_benchmark.csv.
2) Log real 5-seed learning curves for finalized Stage 3 (Head_WC + Head_Gen, read-only to ckpts)
   into results/rencure_evaluation/tables/stage3_holdout_training_history.json.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge

ROOT = Path("/public/home/dongb/RenalPerturbNet")
RENCURE_ROOT = ROOT / "RenCure"
CKPT_DIR = RENCURE_ROOT / "outputs/checkpoints"
RPTEC_DIR = ROOT / "data/processed/human_kidney_perturb"
PROC_GTEX_DIR = ROOT / "data/processed/gse92743_gtex_paired"
MULTISTATE_NPZ = ROOT / "data/processed/kidney_multistate_v3/multistate_kidney_scheme_b.npz"
GENETIC_NPZ = ROOT / "data/processed/renalkb_v3/genetic_causal_scheme_b.npz"
RENCURE_CACHE = RENCURE_ROOT / "cache"
EVAL_TABLES = ROOT / "results/rencure_evaluation/tables"

sys.path.insert(0, str(RENCURE_ROOT))
from scripts.model import (
    GTExCellStateEncoder,
    RenalPerturbNetCore,
    RenalTransferModelV2,
    ReversePlatformCalibrator,
    StageAConfig,
)
from scripts.model_v3 import DeltaCausalTranslatorV4, DirectPerturb2350V3

spec_s2 = importlib.util.spec_from_file_location("train_s2_v2", RENCURE_ROOT / "scripts/13_train_stage2_v2.py")
mod_s2 = importlib.util.module_from_spec(spec_s2)
spec_s2.loader.exec_module(mod_s2)

spec_v42 = importlib.util.spec_from_file_location("train_v42", RENCURE_ROOT / "scripts/22b_train_delta_causal_v42.py")
mod_v42 = importlib.util.module_from_spec(spec_v42)
spec_v42.loader.exec_module(mod_v42)

SEEDS = [42, 43, 44, 45, 46]
CORT_COMPS = [0, 1, 2, 3, 4, 8]


def row_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a0 = a.astype(np.float64) - a.astype(np.float64).mean(axis=1, keepdims=True)
    b0 = b.astype(np.float64) - b.astype(np.float64).mean(axis=1, keepdims=True)
    num = (a0 * b0).sum(axis=1)
    den = np.sqrt((a0 * a0).sum(axis=1) * (b0 * b0).sum(axis=1))
    out = np.full(a.shape[0], np.nan, dtype=np.float64)
    ok = den > 1e-12
    out[ok] = num[ok] / den[ok]
    return out


def col_centered_row_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ac = a.astype(np.float64) - a.astype(np.float64).mean(axis=0, keepdims=True)
    bc = b.astype(np.float64) - b.astype(np.float64).mean(axis=0, keepdims=True)
    return row_pearson(ac, bc)


def global_r2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    ss_res = float(np.sum((af - bf) ** 2))
    ss_tot = float(np.sum((af - af.mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def topk_metrics(y_true: np.ndarray, y_pred: np.ndarray, k: int = 100) -> tuple[float, float]:
    k = min(k, y_true.shape[1])
    top_idx = np.argsort(np.abs(y_true), axis=1)[:, -k:]
    ra = np.arange(len(y_true))[:, None]
    yt_k = y_true[ra, top_idx]
    yp_k = y_pred[ra, top_idx]
    return float(np.nanmean(row_pearson(yt_k, yp_k))), float(np.nanmean(np.mean(np.sign(yt_k) == np.sign(yp_k), axis=1)))


def glob_rms_np(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    return (x / max(rms, eps)).astype(np.float32)


def update_e2e_natural_scale(device: torch.device) -> None:
    print("=== Part 1: Natural-scale 3-branch E2E update ===", flush=True)
    rptec_obs = pd.read_parquet(RPTEC_DIR / "rptec_obs.parquet")
    split = json.loads((RPTEC_DIR / "rptec_train_val_test_split.json").read_text())
    te_idx = np.array(split["test_idx"], dtype=np.int64)
    te_obs = rptec_obs.iloc[te_idx].reset_index(drop=True)
    rc30_mask = (te_obs["qc_replicate_corr_978"].to_numpy() >= 0.30)

    x0_978 = np.load(RPTEC_DIR / "rptec_X0_978.npy").astype(np.float32)
    dx_978 = np.load(RPTEC_DIR / "rptec_dX_978.npy").astype(np.float32)
    mask_978 = np.load(RPTEC_DIR / "measured_mask_978.npy").astype(bool)
    dx_nonlm = np.load(RPTEC_DIR / "rptec_dX_nonlm_scheme_b.npy").astype(np.float32)
    mask_nonlm = np.load(RPTEC_DIR / "measured_mask_nonlm_scheme_b.npy").astype(bool)

    mol_rptec = dict(np.load(RENCURE_CACHE / "rptec_mol_features.npz", allow_pickle=True))
    p0_cache = dict(np.load(RENCURE_CACHE / "p0_shared978_cache.npz", allow_pickle=True))
    df_g = np.load(PROC_GTEX_DIR / "gse92743_gtex_aligned.npz")
    gtex_kid_mean = df_g["Y_gtex_v8_2113"][df_g["tissues"].astype(str) == "Kidney - Cortex", :978].mean(axis=0).astype(np.float32)

    gck = torch.load(CKPT_DIR / "gtex_cell_state_encoder.pt", map_location="cpu", weights_only=False)
    gtex_enc = GTExCellStateEncoder(in_dim=978, hidden_dim=384, latent_dim=128).to(device)
    gtex_enc.load_state_dict(gck["state_dict"]); gtex_enc.eval()

    rck = torch.load(CKPT_DIR / "reverse_platform_calibrator.pt", map_location="cpu", weights_only=False)
    rev_cal = ReversePlatformCalibrator(dim=978, hidden_dim=512).to(device)
    rev_cal.load_state_dict(rck["state_dict"]); rev_cal.eval()

    ik_map = {str(k): i for i, k in enumerate(mol_rptec["inchikey_14"])}
    smi_map = {str(s): i for i, s in enumerate(mol_rptec["smiles"])}
    ik_idx = np.array([ik_map[str(k)] for k in rptec_obs["inchikey_14"]], dtype=np.int64)
    smi_idx = np.array([smi_map[str(s)] for s in rptec_obs["canonical_smiles"]], dtype=np.int64)
    dose = rptec_obs["dose_uM"].to_numpy(dtype=np.float32)
    time_h = rptec_obs["time_h"].to_numpy(dtype=np.float32)
    unimol_r = torch.from_numpy(mol_rptec["emb_512"].astype(np.float32)).to(device)
    ecfp4_r = torch.from_numpy(mol_rptec["ecfp4"].astype(np.float32)).to(device)
    rdkit_r = torch.from_numpy(mol_rptec["rdkit_z"].astype(np.float32)).to(device)

    s2_te_list, s1v3_te_list, heads_wc, heads_gen = [], [], [], []
    nl_in_12k = None
    for seed in SEEDS:
        ck1 = torch.load(CKPT_DIR / f"stage1_fulllincs_seed{seed}.pt", map_location="cpu", weights_only=False)
        cb = torch.load(CKPT_DIR / f"stageB_gse92743_b1b2_seed{seed}.pt", map_location="cpu", weights_only=False)
        ck2 = torch.load(CKPT_DIR / f"stage2_v2_seed{seed}.pt", map_location="cpu", weights_only=False)
        aligned = mod_s2.build_aligned_rptec_inputs(x0_978, mask_978, ck1, cb, gtex_kid_mean, gtex_enc, rev_cal, p0_cache, device)

        core2 = RenalPerturbNetCore(
            StageAConfig(**ck2["cfg"]), cell_centroids=ck2["cell_centroids"],
            coexpr_basis=ck2["state_dict"]["core.coexpr_basis"].numpy(),
            grn_prior=ck2["state_dict"]["core.grn_prior"].numpy(),
        ).to(device)
        m2 = RenalTransferModelV2(core2, adapter_rank=int(ck2["adapter_rank"]), adapter_dropout=0.15, freeze_tier0=True).to(device)
        m2.load_state_dict(ck2["state_dict"], strict=True); m2.eval()
        out2 = []
        with torch.no_grad():
            for s in range(0, len(te_idx), 256):
                rr = te_idx[s : s + 256]
                p = m2(
                    unimol_r[torch.from_numpy(ik_idx[rr]).to(device)],
                    ecfp4_r[torch.from_numpy(smi_idx[rr]).to(device)],
                    rdkit_r[torch.from_numpy(smi_idx[rr]).to(device)],
                    torch.from_numpy(dose[rr]).to(device), torch.from_numpy(time_h[rr]).to(device),
                    torch.from_numpy(aligned["x0_norm"][rr]).to(device),
                    torch.from_numpy(aligned["p0"][rr]).to(device),
                    h_gtex=torch.from_numpy(aligned["h_gtex"][rr]).to(device),
                )["dx_hat"].cpu().numpy()
                out2.append(p)
        s2_te_list.append(np.concatenate(out2, axis=0))

        ck1_v3 = torch.load(CKPT_DIR / f"stage1_v3_joint2350_seed{seed}.pt", map_location="cpu", weights_only=False)
        s1_a = DirectPerturb2350V3(
            n_contexts=ck1_v3["n_contexts"], out_dim=ck1_v3["out_dim"],
            hidden_dim=ck1_v3["hidden_dim"], dec_hidden=ck1_v3["dec_hidden"], ctx_dim=ck1_v3["ctx_dim"],
        ).to(device)
        s1_a.load_state_dict(ck1_v3["state_dict"], strict=True); s1_a.eval()
        out3 = []
        with torch.no_grad():
            for s in range(0, len(te_idx), 256):
                rr = te_idx[s : s + 256]
                p3, _, _ = s1_a(
                    unimol_r[torch.from_numpy(ik_idx[rr]).to(device)],
                    ecfp4_r[torch.from_numpy(smi_idx[rr]).to(device)],
                    rdkit_r[torch.from_numpy(smi_idx[rr]).to(device)],
                    ctx_id=torch.zeros(len(rr), dtype=torch.long, device=device),
                )
                out3.append(p3.cpu().numpy())
        s1v3_te_list.append(np.concatenate(out3, axis=0))

        ck_v4 = torch.load(CKPT_DIR / f"delta_causal_v42_seed{seed}.pt", map_location="cpu", weights_only=False)
        if nl_in_12k is None:
            nl_in_12k = np.asarray(ck_v4["nl_in_12k_mask"], dtype=bool)
        hw = DeltaCausalTranslatorV4(**ck_v4["wc_cfg"]).to(device)
        hw.load_state_dict(ck_v4["head_wc_state"], strict=True); hw.eval()
        hg = DeltaCausalTranslatorV4(**ck_v4["gen_cfg"]).to(device)
        hg.load_state_dict(ck_v4["head_gen_state"], strict=True); hg.eval()
        heads_wc.append(hw); heads_gen.append(hg)

    p972 = np.mean(s2_te_list, axis=0)[:, mask_978].astype(np.float32)
    p_s1_ext = np.mean(s1v3_te_list, axis=0)[:, 972:].astype(np.float32)

    # Natural-scale 3-branch fusion: scale each non-LM branch to match Ridge's natural global RMS ratio to LM
    # (no per-gene variance inflation of noisy genes!)
    dx_t = torch.from_numpy(glob_rms_np(p972)).to(device)
    cid0 = torch.zeros(len(p972), dtype=torch.long, device=device)
    with torch.no_grad():
        dy_wc = np.mean([hw(dx_t, comp_id=cid0).cpu().numpy() for hw in heads_wc], axis=0)
        dy_gen = np.mean([hg(dx_t, comp_id=cid0).cpu().numpy() for hg in heads_gen], axis=0)

    # Global-RMS match each branch to Head_WC before 0.65/0.20/0.15 fusion, then rescale by LM RMS * natural ratio
    wc_rms = float(np.sqrt(np.mean(dy_wc[:, nl_in_12k].astype(np.float64) ** 2)))
    gen_rms = float(np.sqrt(np.mean(dy_gen.astype(np.float64) ** 2)))
    s1_rms = float(np.sqrt(np.mean(p_s1_ext.astype(np.float64) ** 2)))

    pnl_3b = dy_wc.copy()
    pnl_3b[:, nl_in_12k] = (
        0.65 * dy_wc[:, nl_in_12k]
        + 0.20 * (dy_gen * (wc_rms / max(gen_rms, 1e-6)))
        + 0.15 * (p_s1_ext * (wc_rms / max(s1_rms, 1e-6)))
    )
    # Match overall amplitude to LM delta scale (natural regression shrinkage ~0.35 * lm_rms)
    lm_rms = float(np.sqrt(np.mean(p972.astype(np.float64) ** 2)))
    nl_rms = float(np.sqrt(np.mean(pnl_3b.astype(np.float64) ** 2)))
    pnl_3b_nat = (pnl_3b * (0.35 * lm_rms / max(nl_rms, 1e-6))).astype(np.float32)

    te_dx972 = dx_978[te_idx][:, mask_978]
    te_dxnl = dx_nonlm[te_idx]
    yt_2585 = np.concatenate([te_dx972, te_dxnl[:, mask_nonlm]], axis=1)
    p2585 = np.concatenate([p972, pnl_3b_nat[:, mask_nonlm]], axis=1)

    df_e2e = pd.read_csv(EVAL_TABLES / "stage3_end2end_2070_non_ols_benchmark.csv")
    for sname, rsel in [("All_Test", np.ones(len(te_idx), dtype=bool)), ("Active_RC30", rc30_mask)]:
        yt_a, yp_a = yt_2585[rsel], p2585[rsel]
        yt_n, yp_n = te_dxnl[rsel][:, mask_nonlm], pnl_3b_nat[rsel][:, mask_nonlm]
        ra = float(np.nanmean(row_pearson(yt_a, yp_a)))
        cra = float(np.nanmean(col_centered_row_pearson(yt_a, yp_a)))
        ta, sa = topk_metrics(yt_a, yp_a, 100)
        rn = float(np.nanmean(row_pearson(yt_n, yp_n)))
        tn, sn = topk_metrics(yt_n, yp_n, 100)
        rm = (df_e2e["test_slice"] == sname) & (df_e2e["pipeline"] == "RenCure Full 3-Stage End-to-End")
        df_e2e.loc[rm, "all2070_sample_r"] = round(ra, 4)
        df_e2e.loc[rm, "all2070_centered_r"] = round(cra, 4)
        df_e2e.loc[rm, "all2070_top100_r"] = round(ta, 4)
        df_e2e.loc[rm, "all2070_sign_acc"] = round(sa, 4)
        df_e2e.loc[rm, "all2070_global_r2"] = round(global_r2(yt_a, yp_a), 4)
        df_e2e.loc[rm, "nonlm1098_sample_r"] = round(rn, 4)
        df_e2e.loc[rm, "nonlm1098_top100_r"] = round(tn, 4)
        df_e2e.loc[rm, "nonlm1098_sign_acc"] = round(sn, 4)
        print(f"  [Updated Full 3-Stage {sname:11s}] 2585_r={ra:.4f} (cent={cra:.4f}) | top100={ta:.4f} | sign={sa*100:.1f}% | nonlm_r={rn:.4f}", flush=True)

    df_e2e.to_csv(EVAL_TABLES / "stage3_end2end_2070_non_ols_benchmark.csv", index=False)


def log_stage3_curves(device: torch.device) -> None:
    print("=== Part 2: Logging real 5-seed Stage 3 (delta_causal_v42) learning curves ===", flush=True)
    t0 = time.time()
    m978 = np.load(RPTEC_DIR / "measured_mask_978.npy").astype(bool)
    ms = np.load(MULTISTATE_NPZ, allow_pickle=True)
    X_raw = ms["X_lm"][:, m978].astype(np.float32)
    Y_raw = ms["Y_nonlm"].astype(np.float32)
    comp = ms["compartment_id"].astype(np.int64)
    split = ms["split"].astype(str)
    is_healthy = ms["is_healthy"].astype(bool)
    snr_mask = ms["snr_mask"].astype(bool)

    cort_mask = np.isin(comp, CORT_COMPS)
    tr_idx = np.where((split == "train") & cort_mask)[0]
    va_idx = np.where((split == "val") & cort_mask)[0]

    # Healthy-reference centering matching 22b_train_delta_causal_v42.py
    X_hr = np.zeros_like(X_raw)
    Y_hr = np.zeros_like(Y_raw)
    for c in range(9):
        mc = (comp == c)
        tr_hc = (split == "train") & mc & is_healthy
        ref_m = tr_hc if tr_hc.sum() >= 2 else ((split == "train") & mc)
        if ref_m.sum() > 0:
            X_hr[mc] = X_raw[mc] - X_raw[ref_m].mean(axis=0, keepdims=True)
            Y_hr[mc] = Y_raw[mc] - Y_raw[ref_m].mean(axis=0, keepdims=True)

    x_sd = np.maximum(X_hr[tr_idx].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    y_sd = np.maximum(Y_hr[tr_idx].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    X_hr_z = np.clip(X_hr / x_sd, -8.0, 8.0).astype(np.float32)
    Y_hr_z = np.clip(Y_hr / y_sd, -8.0, 8.0).astype(np.float32)

    w_tr = np.zeros(len(tr_idx), dtype=np.float32)
    for c in CORT_COMPS:
        m = (comp[tr_idx] == c)
        if m.sum() > 0:
            w_tr[m] = 1.0 / (len(CORT_COMPS) * float(m.sum()))
    w_tr_norm = torch.from_numpy((w_tr / w_tr.mean()).astype(np.float32)).to(device)

    W_wc_ridge = Ridge(alpha=1500.0, fit_intercept=False).fit(X_hr_z[tr_idx], Y_hr_z[tr_idx], sample_weight=w_tr).coef_.astype(np.float32)

    X_wc_t = torch.from_numpy(X_hr_z).to(device)
    Y_wc_t = torch.from_numpy(Y_hr_z).to(device)
    comp_t = torch.from_numpy(comp).to(device)
    snr_mask_t = torch.from_numpy(snr_mask).to(device)

    gen = np.load(GENETIC_NPZ, allow_pickle=True)
    nl_in_12k = gen["nl_in_12k_mask"].astype(bool)
    X_gen_raw = gen["dx_lm978"][:, m978].astype(np.float32)
    Y_gen_raw = gen["dx_nl1717"][:, nl_in_12k].astype(np.float32)
    n_gen = len(X_gen_raw)

    ck0 = torch.load(CKPT_DIR / "delta_causal_v42_seed42.pt", map_location="cpu", weights_only=False)
    wc_cfg = ck0["wc_cfg"]
    gen_cfg = ck0["gen_cfg"]

    out_json = {"split_summary": {"n_cort_train": int(len(tr_idx)), "n_cort_val": int(len(va_idx)), "n_genetic": int(n_gen)}, "seeds": {}}

    for seed in SEEDS:
        mod_v42.set_seed(seed)
        rng = np.random.default_rng(seed)

        # Head_WC (run full 35 epochs for uniform 5-seed matrix, tracking best_epoch)
        head_wc = DeltaCausalTranslatorV4(**wc_cfg).to(device)
        with torch.no_grad():
            head_wc.lin_skip.weight.copy_(torch.from_numpy(W_wc_ridge).to(device))
            head_wc.res_scale.fill_(0.15)
        w_wc_anchor = head_wc.lin_skip.weight.detach().clone()
        opt_wc = torch.optim.AdamW([
            {"params": list(head_wc.lin_skip.parameters()), "lr": 1.5e-4, "weight_decay": 1e-2},
            {"params": [p for n, p in head_wc.named_parameters() if not n.startswith("lin_skip.")], "lr": 5e-4, "weight_decay": 3e-2},
        ])
        max_ep = 35
        sch_wc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_wc, T_max=50, eta_min=1e-5)

        # Head_Gen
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
        sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max_ep, eta_min=1e-5)

        best_wc, best_wc_ep = -1e9, 1
        hist = []
        for ep in range(1, max_ep + 1):
            # Step Head_WC
            head_wc.train()
            p_sc = rng.permutation(len(tr_idx))
            tr_losses = []
            for st in range(0, len(p_sc), 128):
                b_loc = p_sc[st : st + 128]
                bt = torch.from_numpy(tr_idx[b_loc]).to(device)
                bw = w_tr_norm[torch.from_numpy(b_loc).to(device)]
                cb = comp_t[bt]
                pred_wc, res_wc = head_wc.forward_with_res(X_wc_t[bt], comp_id=cb)
                tgt_wc = Y_wc_t[bt]
                sm_b = torch.where(snr_mask_t[cb], 1.0, 0.25)
                l_mse_wc = (((pred_wc - tgt_wc).pow(2) * sm_b).mean(dim=1) * bw).mean()
                l_row_wc, l_col_wc = mod_v42.compute_cos_losses(pred_wc, tgt_wc)
                loss_wc = l_mse_wc + 0.35 * l_row_wc + 0.25 * l_col_wc
                loss = loss_wc + 0.50 * mod_v42.rel_l2_sp(head_wc.lin_skip.weight, w_wc_anchor) + 0.10 * res_wc.pow(2).mean()
                opt_wc.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(head_wc.parameters(), 2.0); opt_wc.step()
                tr_losses.append(float(l_mse_wc.item()))
            sch_wc.step()

            # Step Head_Gen
            head_gen.train()
            p_g = rng.permutation(len(X_gtr_t))
            for st in range(0, len(p_g), 512):
                gi = torch.from_numpy(p_g[st : st + 512]).to(device)
                gc0 = torch.zeros(len(gi), dtype=torch.long, device=device)
                pred_g, res_g = head_gen.forward_with_res(X_gtr_t[gi], comp_id=gc0)
                tgt_g = Y_gtr_t[gi]
                l_row_g, l_col_g = mod_v42.compute_cos_losses(pred_g, tgt_g)
                loss = F.mse_loss(pred_g, tgt_g) + 0.35 * l_row_g + 0.25 * l_col_g + 0.30 * mod_v42.rel_l2_sp(head_gen.lin_skip.weight, w_gen_anchor) + 0.10 * res_g.pow(2).mean()
                opt_g.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(head_gen.parameters(), 2.0); opt_g.step()
            sch_g.step()

            head_wc.eval(); head_gen.eval()
            with torch.no_grad():
                tp_tr = head_wc(X_wc_t[tr_idx], comp_id=comp_t[tr_idx]).cpu().numpy()
                vp_wc = head_wc(X_wc_t[va_idx], comp_id=comp_t[va_idx]).cpu().numpy()
                va_mse = float(np.mean((vp_wc - Y_hr_z[va_idx]) ** 2))
                tr_r2 = global_r2(Y_hr_z[tr_idx], tp_tr)
                va_r2 = global_r2(Y_hr_z[va_idx], vp_wc)
                va_snr_r, va_glob_r, va_samp_r = mod_v42.wc_snr_gene_r(vp_wc, Y_hr_z[va_idx], comp[va_idx], snr_mask)

                vp_g = head_gen(X_gva_t, comp_id=torch.zeros(len(X_gva_t), dtype=torch.long, device=device)).cpu().numpy()
                g_val_r = float(np.nanmean(row_pearson(vp_g, Y_gva_np)))

            if va_snr_r > best_wc + 1e-5:
                best_wc, best_wc_ep = va_snr_r, ep
            hist.append({
                "epoch": ep,
                "train_loss": round(float(np.mean(tr_losses)), 5),
                "val_loss": round(va_mse, 5),
                "train_r2": round(tr_r2, 5),
                "val_r2": round(va_r2, 5),
                "val_snr_r": round(float(va_snr_r), 4),
                "val_glob_r": round(float(va_glob_r), 4),
                "val_gen_r": round(g_val_r, 4),
            })

        out_json["seeds"][str(seed)] = {"best_epoch": int(best_wc_ep), "history": hist}
        print(f"  [S3 Curves Seed {seed}] best_ep={best_wc_ep:2d} | ep35 snr_r={hist[-1]['val_snr_r']:.4f} | glob_r={hist[-1]['val_glob_r']:.4f} | gen_r={hist[-1]['val_gen_r']:.4f}", flush=True)

    (EVAL_TABLES / "stage3_holdout_training_history.json").write_text(json.dumps(out_json, indent=2))
    print(f"Saved updated stage3_holdout_training_history.json in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log_stage3_curves(dev)
