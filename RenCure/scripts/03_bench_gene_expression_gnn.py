#!/usr/bin/env python3
"""
Benchmark GeneExpressionGNN (Kim et al., Briefings in Bioinformatics 2025) on the exact same
Donor-Disjoint Real GTEx v8 RNA-seq Test Set (n=421) and Within-Tissue Deviations (n=372).
Tests both:
  1. GeneExpressionGNN_Scratch (paper setup: trained from scratch on 1,998 paired L1000->GTEx v8 tubes)
  2. GeneExpressionGNN_B1B2    (15,896 full GTEx v8 pretraining + PlatformCalibrator same-tube calibration)
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
PROC_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/gse92743_gtex_paired")
PAIRED_NPZ = PROC_DIR / "gse92743_gtex_aligned.npz"
FULL_GTEX_NPZ = PROC_DIR / "gtex_v8_full_2113.npz"
sys.path.insert(0, str(RENCURE_ROOT))

from src.models.stage_a_trainer import set_seed

from scripts.model import PlatformCalibrator, eval_rna_metrics

spec2b = importlib.util.spec_from_file_location("m02b", str(RENCURE_ROOT / "scripts/02b_train_stage_b_pretrain_calib.py"))
m02b = importlib.util.module_from_spec(spec2b)
spec2b.loader.exec_module(m02b)
within_tissue_metrics = m02b.within_tissue_metrics


def build_cos50_graph(Y_train_2112: np.ndarray, lm_valid: np.ndarray, device: torch.device) -> torch.Tensor:
    """Official cos50_Lfull_Nposneg graph built strictly from training RNA-seq (0 val/test leakage)."""
    # Y_train_2112: (N_samples, 2112), first 978 landmarks, remaining 1134 targets
    G = torch.from_numpy(Y_train_2112.T).to(device, dtype=torch.float32)  # (2112, N_samples)
    G_norm = F.normalize(G, dim=1)
    sim = G_norm @ G_norm.T  # (2112, 2112)

    nnodes = 2112
    adj = torch.zeros((nnodes, nnodes), dtype=torch.float32, device=device)
    lm_idx = torch.where(torch.from_numpy(lm_valid).to(device))[0]
    non_lm_idx = torch.arange(978, nnodes, device=device)

    # Directed bipartite: valid landmarks -> all target nodes
    adj[978:, lm_idx] = 1.0
    # Lfull: full valid landmark-landmark connections
    adj[lm_idx[:, None], lm_idx[None, :]] = 1.0

    # Nposneg (top-50 positive + top-50 negative cosine similarity among target nodes)
    sub_sim = sim[978:, 978:]
    k = min(50, sub_sim.shape[0])
    pos_idx = torch.topk(sub_sim, k=k, dim=1).indices
    neg_idx = torch.topk(-sub_sim, k=k, dim=1).indices
    non_adj = torch.zeros_like(sub_sim)
    row_ar = torch.arange(sub_sim.shape[0], device=device).unsqueeze(1)
    non_adj[row_ar, pos_idx] = 1.0
    non_adj[row_ar, neg_idx] = 1.0
    adj[978:, 978:] = non_adj
    adj.fill_diagonal_(1.0)
    return adj


class BatchedEdgeWeightGNN(nn.Module):
    """Batched PyTorch implementation of HyunjinHwn/GeneExpressionGNN EdgeWeightGNN (4 masked layers, nhid=64)."""

    def __init__(self, adj: torch.Tensor, nhid: int = 64) -> None:
        super().__init__()
        nnodes = adj.shape[0]
        self.register_buffer("mask", adj)
        self.nnodes = nnodes
        self.nhid = nhid

        # Equivalent to Linear(nnodes + 1, nhid) applied to [I_nnodes, x_node]
        self.id_emb = nn.Parameter(torch.empty(nnodes, nhid))
        self.x_proj = nn.Parameter(torch.empty(1, 1, nhid))
        self.emb_bias = nn.Parameter(torch.zeros(1, 1, nhid))
        nn.init.xavier_uniform_(self.id_emb)
        nn.init.xavier_uniform_(self.x_proj)

        avg_deg = max(1.0, float(adj.sum(dim=1).mean().item()))
        stdv = 1.0 / math.sqrt(avg_deg)

        self.weights = nn.ParameterList([nn.Parameter(torch.empty(nnodes, nnodes)) for _ in range(4)])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(1, nnodes, nhid)) for _ in range(4)])
        for w in self.weights:
            w.data.uniform_(-stdv, stdv)

        self.regressor = nn.Linear(nhid, 1)

    def forward(self, x_lm_978: torch.Tensor) -> torch.Tensor:
        B = x_lm_978.shape[0]
        x_nodes = x_lm_978.new_zeros((B, self.nnodes))
        x_nodes[:, :978] = x_lm_978
        h = self.id_emb.unsqueeze(0) + x_nodes.unsqueeze(-1) * self.x_proj + self.emb_bias

        for w, b in zip(self.weights, self.biases):
            eff_w = w * self.mask
            h = torch.relu(torch.einsum("nm,bmd->bnd", eff_w, h) + b)

        out = self.regressor(h).squeeze(-1)
        return out[:, 978:]


class GNNWithCalibrator(nn.Module):
    def __init__(self, adj: torch.Tensor, lm_valid: np.ndarray, nhid: int = 64) -> None:
        super().__init__()
        self.calibrator = PlatformCalibrator(dim=978, hidden_dim=512, dropout=0.15)
        self.gnn = BatchedEdgeWeightGNN(adj, nhid=nhid)
        self.register_buffer("lm_mask", torch.from_numpy(lm_valid.astype(np.float32)).unsqueeze(0))

    def forward(self, x_l1000_z: torch.Tensor):
        x_cal = self.calibrator(x_l1000_z) * self.lm_mask
        return self.gnn(x_cal), x_cal


@torch.no_grad()
def eval_gnn(model, X_z: np.ndarray, Y: np.ndarray, device: torch.device, batch_size: int = 64, is_cal: bool = False):
    model.eval()
    n = len(X_z)
    preds = np.empty_like(Y, dtype=np.float32)
    ls = 0.0
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = torch.from_numpy(X_z[s:e]).to(device)
        yb = torch.from_numpy(Y[s:e]).to(device)
        out = model(xb)[0] if is_cal else model(xb)
        ls += float(F.l1_loss(out, yb).item()) * (e - s)
        preds[s:e] = out.cpu().numpy()
    return float(ls / n), preds


def main() -> None:
    set_seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda:0")
    print(f"[03_bench_gnn] Device: {torch.cuda.get_device_name(device)}", flush=True)

    d_p = np.load(PAIRED_NPZ)
    d_f = np.load(FULL_GTEX_NPZ)
    X_l1_raw = d_p["X_l1000_978"].astype(np.float32)
    Y_v8_paired = d_p["Y_gtex_v8_2113"].astype(np.float32)
    lm_valid = d_p["lm_valid_mask"].astype(bool)
    v8_valid = d_p["v8_valid_mask"].astype(bool)
    donors = d_p["donor_ids"]
    tissues = d_p["tissues"]
    spaces = d_p["gene_spaces"]

    # Valid columns in 2113 space: 978 landmarks + 1134 non-landmarks = 2112 nodes
    valid_2112_idx = np.where(v8_valid)[0]
    tgt_idx = valid_2112_idx[978:]
    tgt_spaces = spaces[tgt_idx]
    sub_bi = np.where(tgt_spaces == "best inferred")[0]
    sub_inf = np.where(tgt_spaces == "inferred")[0]
    sub_825 = np.where((tgt_spaces == "best inferred") | (tgt_spaces == "inferred"))[0]
    sub_unm = np.where(tgt_spaces == "unmeasured")[0]

    all_idx = np.arange(len(X_l1_raw))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    trva_idx, test_idx = next(gss1.split(all_idx, groups=donors))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=42)
    tr_rel, va_rel = next(gss2.split(trva_idx, groups=donors[trva_idx]))
    train_idx = trva_idx[tr_rel]
    val_idx = trva_idx[va_rel]

    l1_mean = X_l1_raw[train_idx].mean(axis=0, keepdims=True)
    l1_std = np.maximum(X_l1_raw[train_idx].std(axis=0, keepdims=True), 1e-6)
    X_l1_z = np.clip((X_l1_raw - l1_mean) / l1_std, -10.0, 10.0).astype(np.float32)
    X_l1_z[:, ~lm_valid] = 0.0

    X_tr, Y_tr = X_l1_z[train_idx], Y_v8_paired[train_idx][:, tgt_idx]
    X_va, Y_va = X_l1_z[val_idx], Y_v8_paired[val_idx][:, tgt_idx]
    X_te, Y_te = X_l1_z[test_idx], Y_v8_paired[test_idx][:, tgt_idx]
    te_tissues = tissues[test_idx]

    def eval_block(pred_mat: np.ndarray) -> Dict:
        return {
            "bi717": eval_rna_metrics(Y_te[:, sub_bi], pred_mat[:, sub_bi]),
            "inf108": eval_rna_metrics(Y_te[:, sub_inf], pred_mat[:, sub_inf]),
            "sup825": eval_rna_metrics(Y_te[:, sub_825], pred_mat[:, sub_825]),
            "unmeasured309": eval_rna_metrics(Y_te[:, sub_unm], pred_mat[:, sub_unm]),
            "all1134": eval_rna_metrics(Y_te, pred_mat),
            "within_tissue": {
                "bi717": within_tissue_metrics(te_tissues, Y_te[:, sub_bi], pred_mat[:, sub_bi]),
                "inf108": within_tissue_metrics(te_tissues, Y_te[:, sub_inf], pred_mat[:, sub_inf]),
                "unmeasured309": within_tissue_metrics(te_tissues, Y_te[:, sub_unm], pred_mat[:, sub_unm]),
                "all1134": within_tissue_metrics(te_tissues, Y_te, pred_mat),
            },
        }

    # --- 1. GeneExpressionGNN_Scratch (official setup on 1,998 paired samples) ---
    adj_scratch = build_cos50_graph(Y_v8_paired[train_idx][:, valid_2112_idx], lm_valid, device)
    print(f"Built cos50_Lfull_Nposneg graph (scratch): edges={int(adj_scratch.sum().item())} / {2112*2112}")
    gnn_s = BatchedEdgeWeightGNN(adj_scratch, nhid=64).to(device)
    opt_s = torch.optim.Adam(gnn_s.parameters(), lr=1e-3, weight_decay=1e-6)
    sch_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=80, eta_min=1e-5)

    best_vl_s, best_ep_s, best_st_s, no_imp = 1e9, -1, None, 0
    for ep in range(1, 81):
        gnn_s.train()
        perm = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), 64):
            rows = perm[s : s + 64]
            opt_s.zero_grad(set_to_none=True)
            out = gnn_s(torch.from_numpy(X_tr[rows]).to(device))
            loss = F.l1_loss(out, torch.from_numpy(Y_tr[rows]).to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gnn_s.parameters(), 1.0)
            opt_s.step()
        sch_s.step()
        vl, vp = eval_gnn(gnn_s, X_va, Y_va, device, batch_size=64, is_cal=False)
        if vl < best_vl_s:
            best_vl_s, best_ep_s = vl, ep
            best_st_s = copy.deepcopy({k: v.cpu() for k, v in gnn_s.state_dict().items()})
            no_imp = 0
        else:
            no_imp += 1
        if ep in (1, 10, 20, 40, 60, 80) or no_imp >= 20:
            vm = eval_rna_metrics(Y_va, vp)
            print(f"  [GNN_Scratch ep={ep:02d}] va_l1={vl:.4f} va_r2={vm['overall_r2']:.4f} va_gene_r={vm['gene_pearson_mean']:.4f}", flush=True)
            if no_imp >= 20 and ep >= 25:
                break

    gnn_s.load_state_dict({k: v.to(device) for k, v in best_st_s.items()})
    _, te_pred_s = eval_gnn(gnn_s, X_te, Y_te, device, batch_size=64, is_cal=False)
    del gnn_s
    torch.cuda.empty_cache()

    # --- 2. GeneExpressionGNN_B1B2 (15,896 full GTEx pretrain + L1000 PlatformCalibrator) ---
    pre_mask = d_f["pretrain_mask"].astype(bool)
    Y_pre_2112 = d_f["Y_v8_full_2113"][pre_mask][:, valid_2112_idx].astype(np.float32)
    X_b1_raw = Y_pre_2112[:, :978]
    Y_b1_tr = Y_pre_2112[:, 978:]
    rna_mean = X_b1_raw.mean(axis=0, keepdims=True)
    rna_std = np.maximum(X_b1_raw.std(axis=0, keepdims=True), 1e-6)

    def norm_rna(arr):
        z = np.clip((arr - rna_mean) / rna_std, -10.0, 10.0).astype(np.float32)
        z[:, ~lm_valid] = 0.0
        return z

    X_b1_z = norm_rna(X_b1_raw)
    X_b1_va_z = norm_rna(Y_v8_paired[val_idx, :978])
    Y_rna978_tr_z = norm_rna(Y_v8_paired[train_idx, :978])

    adj_b1 = build_cos50_graph(Y_pre_2112, lm_valid, device)
    model_b = GNNWithCalibrator(adj_b1, lm_valid, nhid=64).to(device)

    opt_b1 = torch.optim.AdamW(model_b.gnn.parameters(), lr=1e-3, weight_decay=1e-4)
    sch_b1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b1, T_max=30, eta_min=1e-5)
    best_b1_vl, best_b1_st = 1e9, None
    for ep in range(1, 31):
        model_b.gnn.train()
        perm = rng.permutation(len(X_b1_z))
        for s in range(0, len(X_b1_z), 128):
            rows = perm[s : s + 128]
            opt_b1.zero_grad(set_to_none=True)
            out = model_b.gnn(torch.from_numpy(X_b1_z[rows]).to(device))
            loss = F.l1_loss(out, torch.from_numpy(Y_b1_tr[rows]).to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_b.gnn.parameters(), 1.0)
            opt_b1.step()
        sch_b1.step()
        vl1, _ = eval_gnn(model_b.gnn, X_b1_va_z, Y_va, device, batch_size=64, is_cal=False)
        if vl1 < best_b1_vl:
            best_b1_vl = vl1
            best_b1_st = copy.deepcopy(model_b.gnn.state_dict())

    model_b.gnn.load_state_dict(best_b1_st)
    b1_m = eval_rna_metrics(Y_va, eval_gnn(model_b.gnn, X_b1_va_z, Y_va, device, 64, False)[1])
    print(f"  [GNN_B1 pretrain done] rna_val_r2={b1_m['overall_r2']:.4f} rna_val_gene_r={b1_m['gene_pearson_mean']:.4f}", flush=True)

    opt_b2 = torch.optim.AdamW(
        [
            {"params": model_b.calibrator.parameters(), "lr": 1.5e-3, "weight_decay": 5e-3},
            {"params": model_b.gnn.parameters(), "lr": 3e-4, "weight_decay": 1e-4},
        ]
    )
    sch_b2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b2, T_max=40, eta_min=1e-5)
    lm_t = torch.from_numpy(lm_valid).to(device)
    best_b2_vl, best_b2_ep, best_b2_st = 1e9, -1, None
    for ep in range(1, 41):
        model_b.train()
        perm = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), 64):
            rows = perm[s : s + 64]
            opt_b2.zero_grad(set_to_none=True)
            out, x_cal = model_b(torch.from_numpy(X_tr[rows]).to(device))
            loss = F.l1_loss(out, torch.from_numpy(Y_tr[rows]).to(device)) + 0.4 * F.mse_loss(
                x_cal[:, lm_t], torch.from_numpy(Y_rna978_tr_z[rows]).to(device)[:, lm_t]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_b.parameters(), 1.0)
            opt_b2.step()
        sch_b2.step()
        vl2, vp2 = eval_gnn(model_b, X_va, Y_va, device, batch_size=64, is_cal=True)
        if vl2 < best_b2_vl:
            best_b2_vl, best_b2_ep = vl2, ep
            best_b2_st = copy.deepcopy({k: v.cpu() for k, v in model_b.state_dict().items()})
        if ep in (1, 10, 20, 30, 40):
            vm2 = eval_rna_metrics(Y_va, vp2)
            print(f"  [GNN_B2 ep={ep:02d}] va_l1={vl2:.4f} va_r2={vm2['overall_r2']:.4f} va_gene_r={vm2['gene_pearson_mean']:.4f}", flush=True)

    model_b.load_state_dict({k: v.to(device) for k, v in best_b2_st.items()})
    _, te_pred_b = eval_gnn(model_b, X_te, Y_te, device, batch_size=64, is_cal=True)

    res = {
        "GeneExpressionGNN_Scratch": {
            "best_epoch": best_ep_s,
            "best_val_l1": round(best_vl_s, 5),
            "test": eval_block(te_pred_s),
        },
        "GeneExpressionGNN_B1B2": {
            "best_epoch": best_b2_ep,
            "best_val_l1": round(best_b2_vl, 5),
            "test": eval_block(te_pred_b),
        },
    }
    out_path = RENCURE_ROOT / "outputs/tables/stage_b_gnn_benchmark.json"
    out_path.write_text(json.dumps(res, indent=2))
    print("\n=== GENEEXPRESSIONGNN BENCHMARK SUMMARY ===")
    for k, v in res.items():
        t = v["test"]
        wt = t["within_tissue"]
        print(f"[{k}] Overall: all1134_r2={t['all1134']['overall_r2']}, bi717_r={t['bi717']['gene_pearson_mean']}, inf108_r={t['inf108']['gene_pearson_mean']}, unm309_r={t['unmeasured309']['gene_pearson_mean']}")
        print(f"[{k}] Within-Tissue: all1134_r={wt['all1134']['gene_pearson_mean']}, bi717_r={wt['bi717']['gene_pearson_mean']}, inf108_r={wt['inf108']['gene_pearson_mean']}, unm309_r={wt['unmeasured309']['gene_pearson_mean']}")


if __name__ == "__main__":
    main()
