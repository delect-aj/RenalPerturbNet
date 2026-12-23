#!/usr/bin/env python3
"""Train and audit donor-disjoint ReversePlatformCalibrator (RNA-seq 978 -> L1000 978) across 5 seeds."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
PROC_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/gse92743_gtex_paired")
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model import ReversePlatformCalibrator, StageBPretrainCalibTranslator, eval_rna_metrics
from src.data.features import compute_ulm_tstats
from src.models.stage_a_trainer import set_seed


def probe_loss(pred: torch.Tensor, tgt: torch.Tensor, lm_mask: torch.Tensor) -> torch.Tensor:
    pm = pred[:, lm_mask]
    tm = tgt[:, lm_mask]
    mse = F.mse_loss(pm, tm)
    cos_s = (1.0 - F.cosine_similarity(pm, tm, dim=1)).mean()
    pc = pm - pm.mean(dim=0, keepdim=True)
    tc = tm - tm.mean(dim=0, keepdim=True)
    vg = (pc.norm(dim=0) > 1e-6) & (tc.norm(dim=0) > 1e-6)
    cos_g = (1.0 - F.cosine_similarity(pc[:, vg], tc[:, vg], dim=0)).mean()
    return mse + 0.20 * cos_s + 0.20 * cos_g


def within_tissue_eval(tissues: np.ndarray, yt: np.ndarray, yp: np.ndarray, min_count: int = 5) -> Dict[str, float]:
    yr, pr = [], []
    for t in np.unique(tissues):
        m = tissues == t
        if int(m.sum()) >= min_count:
            yr.append(yt[m] - yt[m].mean(axis=0, keepdims=True))
            pr.append(yp[m] - yp[m].mean(axis=0, keepdims=True))
    return eval_rna_metrics(np.concatenate(yr, axis=0), np.concatenate(pr, axis=0))


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    d_p = np.load(PROC_DIR / "gse92743_gtex_aligned.npz")
    X_l1_raw = d_p["X_l1000_978"].astype(np.float32)
    Y_v8_978 = d_p["Y_gtex_v8_2113"][:, :978].astype(np.float32)
    lm_valid = d_p["lm_valid_mask"].astype(bool)
    donors = d_p["donor_ids"]
    tissues = d_p["tissues"]

    all_idx = np.arange(len(X_l1_raw))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    trva_idx, test_idx = next(gss1.split(all_idx, groups=donors))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=42)
    tr_rel, va_rel = next(gss2.split(trva_idx, groups=donors[trva_idx]))
    train_idx = trva_idx[tr_rel]
    val_idx = trva_idx[va_rel]

    ckpt_b42 = torch.load(
        RENCURE_ROOT / "outputs/checkpoints/stageB_gse92743_b1b2_seed42.pt",
        map_location=device,
        weights_only=False,
    )
    rna_mean = ckpt_b42["rna_mean"].astype(np.float32)
    rna_std = np.maximum(ckpt_b42["rna_std"].astype(np.float32), 1e-6)
    l1_mean = ckpt_b42["l1_mean"].astype(np.float32)
    l1_std = np.maximum(ckpt_b42["l1_std"].astype(np.float32), 1e-6)
    assert np.array_equal(lm_valid, ckpt_b42["lm_valid"])

    X_rna_z = np.clip((Y_v8_978 - rna_mean) / rna_std, -10.0, 10.0).astype(np.float32)
    X_rna_z[:, ~lm_valid] = 0.0
    X_l1_z = np.clip((X_l1_raw - l1_mean) / l1_std, -10.0, 10.0).astype(np.float32)
    X_l1_z[:, ~lm_valid] = 0.0

    lm_t = torch.from_numpy(lm_valid).to(device)
    lm_mask_f = torch.from_numpy(lm_valid.astype(np.float32)).to(device).unsqueeze(0)

    Xtr_r = torch.from_numpy(X_rna_z[train_idx]).to(device)
    Ytr_l = torch.from_numpy(X_l1_z[train_idx]).to(device)
    Xva_r = torch.from_numpy(X_rna_z[val_idx]).to(device)
    Yva_l = torch.from_numpy(X_l1_z[val_idx]).to(device)
    Xte_r = torch.from_numpy(X_rna_z[test_idx]).to(device)

    seeds = [42, 43, 44, 45, 46]
    state_dicts = {}
    te_preds_z = []
    fwd_preds_z = []
    cycle_preds_z = []

    for s in seeds:
        set_seed(s)
        rev = ReversePlatformCalibrator(dim=978, hidden_dim=512, dropout=0.15).to(device)
        opt = torch.optim.AdamW(rev.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60, eta_min=1e-5)
        rng = np.random.default_rng(s)

        best_vl, best_st = 1e9, None
        for _ in range(60):
            rev.train()
            perm = rng.permutation(len(Xtr_r))
            for i in range(0, len(Xtr_r), 256):
                idx = torch.from_numpy(perm[i : i + 256]).to(device)
                pred = rev(Xtr_r[idx]) * lm_mask_f
                loss = probe_loss(pred, Ytr_l[idx], lm_t)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rev.parameters(), 2.0)
                opt.step()
            sched.step()
            rev.eval()
            with torch.no_grad():
                vp = rev(Xva_r) * lm_mask_f
                vl = float(probe_loss(vp, Yva_l, lm_t).item())
            if vl < best_vl:
                best_vl = vl
                best_st = copy.deepcopy(rev.state_dict())

        rev.load_state_dict(best_st)
        rev.eval()
        state_dicts[str(s)] = {k: v.cpu() for k, v in best_st.items()}

        ckpt_bs = torch.load(
            RENCURE_ROOT / f"outputs/checkpoints/stageB_gse92743_b1b2_seed{s}.pt",
            map_location=device,
            weights_only=False,
        )
        sb = StageBPretrainCalibTranslator(lm_valid).to(device)
        sb.load_state_dict(ckpt_bs["state_dict"], strict=True)
        sb.eval()

        with torch.no_grad():
            rev_z = (rev(Xte_r) * lm_mask_f).cpu().numpy()
            fwd_z = (sb.calibrator(torch.from_numpy(X_l1_z[test_idx]).to(device)) * lm_mask_f).cpu().numpy()
            cyc_z = (sb.calibrator(torch.from_numpy(rev_z).to(device)) * lm_mask_f).cpu().numpy()
        te_preds_z.append(rev_z)
        fwd_preds_z.append(fwd_z)
        cycle_preds_z.append(cyc_z)

    ens_rev_z = np.mean(te_preds_z, axis=0)
    ens_fwd_z = np.mean(fwd_preds_z, axis=0)
    ens_cyc_z = np.mean(cycle_preds_z, axis=0)

    ens_rev_raw = ens_rev_z * l1_std + l1_mean
    ens_fwd_rna = ens_fwd_z * rna_std + rna_mean
    ens_cyc_rna = ens_cyc_z * rna_std + rna_mean

    te_tissues = tissues[test_idx]
    rev_overall = eval_rna_metrics(X_l1_raw[test_idx][:, lm_valid], ens_rev_raw[:, lm_valid])
    rev_wt = within_tissue_eval(te_tissues, X_l1_raw[test_idx][:, lm_valid], ens_rev_raw[:, lm_valid])
    fwd_overall = eval_rna_metrics(Y_v8_978[test_idx][:, lm_valid], ens_fwd_rna[:, lm_valid])
    fwd_wt = within_tissue_eval(te_tissues, Y_v8_978[test_idx][:, lm_valid], ens_fwd_rna[:, lm_valid])
    cyc_overall = eval_rna_metrics(Y_v8_978[test_idx][:, lm_valid], ens_cyc_rna[:, lm_valid])
    cyc_wt = within_tissue_eval(te_tissues, Y_v8_978[test_idx][:, lm_valid], ens_cyc_rna[:, lm_valid])

    p0_npz = np.load(RENCURE_ROOT / "cache/p0_shared978_cache.npz", allow_pickle=True)
    W_all = np.concatenate([p0_npz["W_progeny"], p0_npz["W_collectri"]], axis=1).astype(np.float32)
    p0_true = compute_ulm_tstats(X_l1_raw[test_idx], W_all)
    rev_raw_full = np.where(lm_valid[None, :], ens_rev_raw, X_l1_raw[test_idx].mean(axis=0, keepdims=True))
    p0_pred = compute_ulm_tstats(rev_raw_full, W_all)
    p0_sample_r = float(np.mean([np.corrcoef(p0_true[i], p0_pred[i])[0, 1] for i in range(len(p0_true))]))

    audit = {
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "n_valid_probes": int(lm_valid.sum()),
        "reverse_rna_to_l1000_overall": rev_overall,
        "reverse_rna_to_l1000_within_tissue": rev_wt,
        "forward_l1000_to_rna_overall": fwd_overall,
        "forward_l1000_to_rna_within_tissue": fwd_wt,
        "cycle_rna_l1000_rna_overall": cyc_overall,
        "cycle_rna_l1000_rna_within_tissue": cyc_wt,
        "p0_pathway_sample_pearson_r": round(p0_sample_r, 4),
    }

    ckpt_out = RENCURE_ROOT / "outputs/checkpoints/reverse_platform_calibrator.pt"
    torch.save({
        "state_dict": state_dicts["42"],
        "state_dicts_by_seed": state_dicts,
        "rna_mean": rna_mean,
        "rna_std": rna_std,
        "l1_mean": l1_mean,
        "l1_std": l1_std,
        "lm_valid": lm_valid,
        "audit": audit,
    }, ckpt_out)
    print(f"[04_rev_calib] Saved -> {ckpt_out}")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
