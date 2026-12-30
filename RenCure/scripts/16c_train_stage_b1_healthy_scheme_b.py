#!/usr/bin/env python3
"""Scheme B Step 4a: Train Stage B1 (CompartmentCoreGeneTranslatorV2) on compact healthy kidney atlas
(KPMP ∪ Wilson + HUO) with per-sample observation mask Y_obs_mask.

Saves per-gene held-out donor within-compartment Pearson r (wc_r_per_gene) in each checkpoint
for Stage 3 predictability confidence gating (zero disease/drug leakage).
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/public/home/dongb/RenalPerturbNet")
RENCURE_ROOT = ROOT / "RenCure"
sys.path.insert(0, str(RENCURE_ROOT))
from scripts.model import CompartmentCoreGeneTranslatorV2

DATA_NPZ = ROOT / "data/processed/healthy_kidney_scheme_b/healthy_kidney_pretrain_scheme_b.npz"
CKPT_DIR = RENCURE_ROOT / "outputs/checkpoints"
TABLE_DIR = RENCURE_ROOT / "outputs/tables"
SEEDS = [42, 43, 44, 45, 46]


def set_seed(s: int) -> None:
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def masked_sample_cos_loss(pred: torch.Tensor, tgt: torch.Tensor, obs_m: torch.Tensor) -> torch.Tensor:
    pm = pred * obs_m
    tm = tgt * obs_m
    num = (pm * tm).sum(dim=1)
    den = (pm.norm(dim=1) * tm.norm(dim=1)).clamp_min(1e-8)
    return (1.0 - num / den).mean()


def masked_snr_within_compartment_cos_loss(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    obs_m: torch.Tensor,
    comp_id: torch.Tensor,
    snr_mask: torch.Tensor,
) -> torch.Tensor:
    losses = []
    n_comp = snr_mask.shape[0]
    for c in range(n_comp):
        idx = (comp_id == c).nonzero(as_tuple=True)[0]
        if idx.numel() < 4:
            continue
        # Only genes observed in all samples of this compartment batch & high-SNR
        m_obs_all = (obs_m[idx].min(dim=0).values > 0.5)
        m_g = (snr_mask[c] > 0.5) & m_obs_all
        if not bool(m_g.any()):
            continue
        pc = pred[idx][:, m_g]
        tc = tgt[idx][:, m_g]
        pc = pc - pc.mean(dim=0, keepdim=True)
        tc = tc - tc.mean(dim=0, keepdim=True)
        valid = (pc.norm(dim=0) > 1e-5) & (tc.norm(dim=0) > 1e-5)
        if not bool(valid.any()):
            continue
        cos_g = F.cosine_similarity(pc[:, valid], tc[:, valid], dim=0)
        losses.append((1.0 - cos_g).mean())
    if not losses:
        m_obs_all = (obs_m.min(dim=0).values > 0.5)
        pc = pred[:, m_obs_all]
        tc = tgt[:, m_obs_all]
        pc = pc - pc.mean(dim=0, keepdim=True)
        tc = tc - tc.mean(dim=0, keepdim=True)
        valid = (pc.norm(dim=0) > 1e-5) & (tc.norm(dim=0) > 1e-5)
        return (1.0 - F.cosine_similarity(pc[:, valid], tc[:, valid], dim=0)).mean()
    return torch.stack(losses).mean()


@torch.no_grad()
def eval_split(
    model: CompartmentCoreGeneTranslatorV2,
    X_z: np.ndarray,
    Y_z: np.ndarray,
    Y_obs: np.ndarray,
    comp: np.ndarray,
    proc: np.ndarray,
    snr_mask: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray]:
    model.eval()
    xt = torch.from_numpy(X_z).to(device)
    ct = torch.from_numpy(comp).long().to(device)
    pt = torch.from_numpy(proc).long().to(device)
    pred = model(xt, ct, pt).cpu().numpy()

    obs_b = Y_obs > 0.5
    D = Y_z.shape[1]

    # Sample Pearson r over observed genes
    sr = []
    for i in range(len(X_z)):
        m = obs_b[i]
        p = pred[i, m] - pred[i, m].mean()
        t = Y_z[i, m] - Y_z[i, m].mean()
        sr.append(float(np.dot(p, t) / max(np.linalg.norm(p) * np.linalg.norm(t), 1e-12)))

    # Global per-gene Pearson r over observed samples
    gr_vec = np.zeros(D, dtype=np.float32)
    gr_ok = np.zeros(D, dtype=bool)
    for j in range(D):
        m = obs_b[:, j]
        if m.sum() < 4:
            continue
        p = pred[m, j] - pred[m, j].mean()
        t = Y_z[m, j] - Y_z[m, j].mean()
        den = np.linalg.norm(p) * np.linalg.norm(t)
        if den > 1e-8:
            gr_vec[j] = float(np.dot(p, t) / den)
            gr_ok[j] = True

    # Per-gene within-compartment Pearson r (averaged across compartments with >=4 observed samples)
    wc_sum = np.zeros(D, dtype=np.float64)
    wc_cnt = np.zeros(D, dtype=np.int32)
    wc_snr_means = []
    for c in range(snr_mask.shape[0]):
        idx = np.where(comp == c)[0]
        if len(idx) < 4:
            continue
        c_rs = []
        for j in range(D):
            ob = idx[obs_b[idx, j]]
            if len(ob) < 4:
                continue
            p = pred[ob, j] - pred[ob, j].mean()
            t = Y_z[ob, j] - Y_z[ob, j].mean()
            den = np.linalg.norm(p) * np.linalg.norm(t)
            if den > 1e-8:
                r = float(np.dot(p, t) / den)
                wc_sum[j] += r
                wc_cnt[j] += 1
                if snr_mask[c, j] > 0.5:
                    c_rs.append(r)
        if c_rs:
            wc_snr_means.append(float(np.mean(c_rs)))

    wc_r_per_gene = np.where(wc_cnt > 0, wc_sum / np.maximum(wc_cnt, 1), gr_vec).astype(np.float32)
    mse = float(np.sum(((pred - Y_z) ** 2) * Y_obs) / max(Y_obs.sum(), 1.0))

    metrics = {
        "sample_r": float(np.mean(sr)),
        "gene_r_global": float(gr_vec[gr_ok].mean()) if gr_ok.any() else 0.0,
        "gene_r_wc_snr": float(np.mean(wc_snr_means)) if wc_snr_means else float(gr_vec[gr_ok].mean()),
        "mse": mse,
    }
    return metrics, wc_r_per_gene


def sample_donor_balanced_batches(
    tr_idx: np.ndarray,
    donors: np.ndarray,
    comps: np.ndarray,
    weights: np.ndarray,
    batch_size: int,
    n_batches: int,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    p = weights[tr_idx].astype(np.float64)
    p = p / p.sum()
    batches = []
    for _ in range(n_batches):
        cand = rng.choice(tr_idx, size=min(len(tr_idx), batch_size * 3), replace=False, p=p)
        seen = set()
        b = []
        for idx in cand:
            key = (str(donors[idx]), int(comps[idx]))
            if key in seen:
                continue
            seen.add(key)
            b.append(int(idx))
            if len(b) >= batch_size:
                break
        if len(b) >= 16:
            batches.append(np.array(b, dtype=np.int64))
    return batches


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== RenCure Scheme B Step 4a: Stage B1 Healthy Kidney Pretraining on {device} ===", flush=True)

    d = np.load(DATA_NPZ, allow_pickle=True)
    X_lm = d["X_lm"].astype(np.float32)
    Y_nl = d["Y_nonlm"].astype(np.float32)
    Y_obs = d["Y_obs_mask"].astype(np.float32)
    lm_in_sc = d["lm_in_sc"].astype(np.float32)
    donors = d["donor_id"]
    comps = d["compartment_id"].astype(np.int64)
    procs = d["procurement_id"].astype(np.int64)
    splits = d["split"].astype(str)
    snr_mask = d["snr_mask"].astype(np.float32)
    dweights = d["donor_sample_weight"].astype(np.float32)
    comp_names = d["compartments"].tolist()
    proc_names = d["procurements"].tolist()

    tr_idx = np.where(splits == "train")[0]
    va_idx = np.where(splits == "val")[0]
    te_idx = np.where(splits == "test")[0]
    ho_idx = np.concatenate([va_idx, te_idx])

    assert not (set(donors[tr_idx]) & set(donors[va_idx]))
    assert not (set(donors[tr_idx]) & set(donors[te_idx]))

    # Linear log2(CPM+1) gene-wise z-score strictly on observed train donors
    lm_mean = X_lm[tr_idx].mean(axis=0).astype(np.float32)
    lm_std = np.maximum(X_lm[tr_idx].std(axis=0), 0.10).astype(np.float32)

    D_nl = Y_nl.shape[1]
    nl_mean = np.zeros(D_nl, dtype=np.float32)
    nl_std = np.ones(D_nl, dtype=np.float32)
    for j in range(D_nl):
        ob = tr_idx[Y_obs[tr_idx, j] > 0.5]
        if len(ob) >= 2:
            nl_mean[j] = Y_nl[ob, j].mean()
            nl_std[j] = max(float(Y_nl[ob, j].std()), 0.10)

    X_z = np.clip((X_lm - lm_mean) / lm_std, -8.0, 8.0) * lm_in_sc[None, :]
    Y_z = np.clip((Y_nl - nl_mean) / nl_std, -8.0, 8.0) * Y_obs

    n_comp = len(comp_names) + 1
    n_proc = len(proc_names) + 1
    snr_t = torch.from_numpy(snr_mask).to(device)
    lm_mask_t = torch.from_numpy(lm_in_sc).to(device)

    summary = []
    for seed in SEEDS:
        ts = time.time()
        set_seed(seed)
        rng = np.random.default_rng(seed)

        model = CompartmentCoreGeneTranslatorV2(
            in_dim=978,
            out_dim=D_nl,
            hidden_dim=1024,
            n_compartments=n_comp,
            n_procurements=n_proc,
            cond_dim=32,
            dropout=0.15,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
        max_epochs = 160
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)

        best_score = -1e9
        best_ep = 0
        best_state = copy.deepcopy(model.state_dict())
        no_imp = 0
        patience = 25

        for ep in range(1, max_epochs + 1):
            model.train()
            batches = sample_donor_balanced_batches(tr_idx, donors, comps, dweights, batch_size=96, n_batches=10, rng=rng)
            for b in batches:
                xb = torch.from_numpy(X_z[b]).to(device)
                yb = torch.from_numpy(Y_z[b]).to(device)
                ob = torch.from_numpy(Y_obs[b]).to(device)
                cb = torch.from_numpy(comps[b]).long().to(device)
                pb = torch.from_numpy(procs[b]).long().to(device)

                drop_m = (torch.rand_like(xb) > 0.15).float()
                xb_aug = (xb + 0.05 * torch.randn_like(xb)) * drop_m * lm_mask_t.unsqueeze(0)
                cb_in = torch.where(torch.rand_like(cb.float()) < 0.15, torch.full_like(cb, n_comp - 1), cb)
                pb_in = torch.where(torch.rand_like(pb.float()) < 0.15, torch.full_like(pb, n_proc - 1), pb)

                pred = model(xb_aug, cb_in, pb_in)
                mse = (((pred - yb) ** 2) * ob).sum() / ob.sum().clamp_min(1.0)
                cos_s = masked_sample_cos_loss(pred, yb, ob)
                cos_g_wc = masked_snr_within_compartment_cos_loss(pred, yb, ob, cb, snr_t)
                loss = mse + 0.20 * cos_s + 0.80 * cos_g_wc

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep % 2 == 0 or ep == max_epochs:
                vm, _ = eval_split(model, X_z[va_idx], Y_z[va_idx], Y_obs[va_idx], comps[va_idx], procs[va_idx], snr_mask, device)
                score = 0.60 * vm["gene_r_wc_snr"] + 0.25 * vm["gene_r_global"] + 0.15 * vm["sample_r"]
                if score > best_score:
                    best_score = score
                    best_ep = ep
                    best_state = copy.deepcopy(model.state_dict())
                    no_imp = 0
                else:
                    no_imp += 2
                if no_imp >= patience:
                    break

        model.load_state_dict(best_state)
        tm, _ = eval_split(model, X_z[te_idx], Y_z[te_idx], Y_obs[te_idx], comps[te_idx], procs[te_idx], snr_mask, device)
        _, wc_r_per_gene = eval_split(model, X_z[ho_idx], Y_z[ho_idx], Y_obs[ho_idx], comps[ho_idx], procs[ho_idx], snr_mask, device)

        ckpt_path = CKPT_DIR / f"stage_b1_healthy_kidney_scheme_b_seed{seed}.pt"
        torch.save(
            {
                "state_dict": best_state,
                "in_dim": 978,
                "out_dim": D_nl,
                "hidden_dim": 1024,
                "n_compartments": n_comp,
                "n_procurements": n_proc,
                "cond_dim": 32,
                "dropout": 0.15,
                "lm_mean": lm_mean,
                "lm_std": lm_std,
                "nl_mean": nl_mean,
                "nl_std": nl_std,
                "lm_genes": d["lm_genes"].astype(str).tolist(),
                "nonlm_genes": d["nonlm_genes"].astype(str).tolist(),
                "wc_r_per_gene": wc_r_per_gene,
                "test_metrics": tm,
                "best_epoch": best_ep,
                "seed": seed,
            },
            ckpt_path,
        )
        print(
            f"  [seed={seed}] ep={best_ep:3d} ({time.time()-ts:.1f}s) | "
            f"test wc_snr_r={tm['gene_r_wc_snr']:.4f}, glob_r={tm['gene_r_global']:.4f}, "
            f"samp_r={tm['sample_r']:.4f} | wc_r<0.15: {int((wc_r_per_gene < 0.15).sum())}/{D_nl}",
            flush=True,
        )
        summary.append({"seed": seed, "best_epoch": best_ep, **tm})

    (TABLE_DIR / "stage_b1_healthy_scheme_b_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Done in {time.time()-t0:.1f}s -> saved stage_b1_healthy_kidney_scheme_b_seed42..46.pt", flush=True)


if __name__ == "__main__":
    main()
