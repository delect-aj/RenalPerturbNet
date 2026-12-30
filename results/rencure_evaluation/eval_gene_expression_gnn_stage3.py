#!/usr/bin/env python3
"""
Train & evaluate GeneExpressionGNN (Kim et al., Briefings in Bioinformatics 2025;
BatchedEdgeWeightGNN with cos50_Lfull_Nposneg graph, 4 masked layers, nhid=64)
on the exact same human kidney train/val split (multistate_kidney_scheme_b.npz)
as Ridge Regression, then evaluate zero-leakage on RPTEC holdout (te_idx):
  1) Oracle Stage 3 (True dX_978 -> 1,613 measured Non-LM, All + Blindspot_r03)
  2) End-to-End 2,585-Gene (Stage 2 lam=0.2 -> GeneExpressionGNN)
Also removes RPTEC Ridge rows from the Stage 3 benchmark CSVs.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge

ROOT = Path("/public/home/dongb/RenalPerturbNet")
RENCURE_ROOT = ROOT / "RenCure"
CKPT_DIR = RENCURE_ROOT / "outputs/checkpoints"
RPTEC_DIR = ROOT / "data/processed/human_kidney_perturb"
MULTISTATE_NPZ = ROOT / "data/processed/kidney_multistate_v3/multistate_kidney_scheme_b.npz"
PROC_GTEX_DIR = ROOT / "data/processed/gse92743_gtex_paired"
RENCURE_CACHE = RENCURE_ROOT / "cache"
EVAL_TABLES = ROOT / "results/rencure_evaluation/tables"

sys.path.insert(0, str(RENCURE_ROOT))
from scripts import model as sm
from scripts.model import (
    GTExCellStateEncoder,
    RenalPerturbNetCore,
    RenalTransferModelV2,
    ReversePlatformCalibrator,
    StageAConfig,
)

spec_s2 = importlib.util.spec_from_file_location("train_s2_v2", RENCURE_ROOT / "scripts/13_train_stage2_v2.py")
mod_s2 = importlib.util.module_from_spec(spec_s2)
spec_s2.loader.exec_module(mod_s2)

SEEDS = [42, 43, 44, 45, 46]


def row_r(a, b):
    a0 = a.astype(np.float64) - a.astype(np.float64).mean(axis=1, keepdims=True)
    b0 = b.astype(np.float64) - b.astype(np.float64).mean(axis=1, keepdims=True)
    den = np.sqrt((a0**2).sum(1) * (b0**2).sum(1))
    out = np.full(len(a), np.nan)
    m = den > 1e-12
    out[m] = (a0[m] * b0[m]).sum(1) / den[m]
    return out


def col_r(a, b):
    return row_r(a.T, b.T)


def col_cent_r(a, b):
    return row_r(a - a.mean(0, keepdims=True), b - b.mean(0, keepdims=True))


def topk_r(yt, yp, k=100):
    k = min(k, yt.shape[1])
    idx = np.argsort(np.abs(yt), axis=1)[:, -k:]
    ra = np.arange(len(yt))[:, None]
    yk, pk = yt[ra, idx], yp[ra, idx]
    return float(np.nanmean(row_r(yk, pk))), float(np.nanmean(np.mean(np.sign(yk) == np.sign(pk), axis=1)))


def gr2(a, b):
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return 1.0 - float(np.sum((af - bf)**2)) / max(float(np.sum((af - af.mean())**2)), 1e-12)


def rmse(a, b):
    return float(np.sqrt(np.mean((a.astype(np.float64) - b.astype(np.float64))**2)))


def build_cos50_graph(Y_train_all: np.ndarray, n_lm: int, device: torch.device) -> torch.Tensor:
    """Official cos50_Lfull_Nposneg graph built strictly from training RNA-seq (0 val/test leakage)."""
    G = torch.from_numpy(Y_train_all.T).to(device, dtype=torch.float32)  # (nnodes, N_samples)
    G_norm = F.normalize(G, dim=1)
    sim = G_norm @ G_norm.T

    nnodes = Y_train_all.shape[1]
    adj = torch.zeros((nnodes, nnodes), dtype=torch.float32, device=device)
    # Directed bipartite: landmarks -> all target nodes
    adj[n_lm:, :n_lm] = 1.0
    # Lfull: full landmark-landmark connections
    adj[:n_lm, :n_lm] = 1.0

    # Nposneg: top-50 positive + top-50 negative cosine similarity among target nodes
    sub_sim = sim[n_lm:, n_lm:]
    k = min(50, sub_sim.shape[0])
    pos_idx = torch.topk(sub_sim, k=k, dim=1).indices
    neg_idx = torch.topk(-sub_sim, k=k, dim=1).indices
    non_adj = torch.zeros_like(sub_sim)
    row_ar = torch.arange(sub_sim.shape[0], device=device).unsqueeze(1)
    non_adj[row_ar, pos_idx] = 1.0
    non_adj[row_ar, neg_idx] = 1.0
    adj[n_lm:, n_lm:] = non_adj
    adj.fill_diagonal_(1.0)
    return adj


class BatchedEdgeWeightGNN(nn.Module):
    """HyunjinHwn/GeneExpressionGNN EdgeWeightGNN (4 masked layers, nhid=64)."""

    def __init__(self, adj: torch.Tensor, n_lm: int, nhid: int = 64) -> None:
        super().__init__()
        nnodes = adj.shape[0]
        self.register_buffer("mask", adj)
        self.nnodes = nnodes
        self.n_lm = n_lm
        self.nhid = nhid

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

    def forward(self, x_lm: torch.Tensor) -> torch.Tensor:
        B = x_lm.shape[0]
        x_nodes = x_lm.new_zeros((B, self.nnodes))
        x_nodes[:, :self.n_lm] = x_lm
        h = self.id_emb.unsqueeze(0) + x_nodes.unsqueeze(-1) * self.x_proj + self.emb_bias
        for w, b in zip(self.weights, self.biases):
            eff_w = w * self.mask
            h = torch.relu(torch.einsum("nm,bmd->bnd", eff_w, h) + b)
        out = self.regressor(h).squeeze(-1)
        return out[:, self.n_lm:]


@torch.no_grad()
def predict_batched(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    preds = []
    for s in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[s:s+batch_size]).to(device)
        preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== GeneExpressionGNN Stage 3 Benchmark on {device} ===", flush=True)

    # Load RPTEC data & masks
    rptec_obs = pd.read_parquet(RPTEC_DIR / "rptec_obs.parquet")
    split = json.loads((RPTEC_DIR / "rptec_train_val_test_split.json").read_text())
    te_idx = np.array(split["test_idx"], dtype=np.int64)
    te_obs = rptec_obs.iloc[te_idx].reset_index(drop=True)
    rc30 = te_obs["qc_replicate_corr_978"].to_numpy() >= 0.30
    rc40 = te_obs["qc_replicate_corr_978"].to_numpy() >= 0.40

    x0_978 = np.load(RPTEC_DIR / "rptec_X0_978.npy").astype(np.float32)
    dx_978 = np.load(RPTEC_DIR / "rptec_dX_978.npy").astype(np.float32)
    mask_978 = np.load(RPTEC_DIR / "measured_mask_978.npy").astype(bool)
    dx_nl = np.load(RPTEC_DIR / "rptec_dX_nonlm_scheme_b.npy").astype(np.float32)
    mask_nl = np.load(RPTEC_DIR / "measured_mask_nonlm_scheme_b.npy").astype(bool)

    te_x = dx_978[te_idx][:, mask_978]
    te_y = dx_nl[te_idx][:, mask_nl]
    n_lm = int(mask_978.sum())
    n_nl = int(mask_nl.sum())
    print(f"Genes: n_lm={n_lm}, n_nl={n_nl}, total={n_lm + n_nl}", flush=True)

    # Load human kidney multistate train/val split (identical to Ridge Regression)
    ms = np.load(MULTISTATE_NPZ, allow_pickle=True)
    tr_ms = (ms["split"].astype(str) == "train")
    va_ms = (ms["split"].astype(str) == "val")

    X_tr_raw = ms["X_lm"][tr_ms][:, mask_978].astype(np.float32)
    Y_tr_raw = ms["Y_nonlm"][tr_ms][:, mask_nl].astype(np.float32)
    X_va_raw = ms["X_lm"][va_ms][:, mask_978].astype(np.float32)
    Y_va_raw = ms["Y_nonlm"][va_ms][:, mask_nl].astype(np.float32)

    # Compute blindspot mask (strictly from human kidney val split) & ridge_rms reference
    W_ridge = Ridge(alpha=1500.0).fit(ms["X_lm"][tr_ms][:, mask_978], ms["Y_nonlm"][tr_ms]).coef_.T.astype(np.float32)
    p_ridge = (te_x @ W_ridge)[:, mask_nl]
    ridge_rms = float(np.sqrt(np.mean(p_ridge.astype(np.float64)**2)))

    pred_va_ms = ms["X_lm"][va_ms][:, mask_978] @ W_ridge
    Y_va_ms = ms["Y_nonlm"][va_ms]
    r_gene_va = np.array([
        np.corrcoef(Y_va_ms[:, j], pred_va_ms[:, j])[0, 1]
        if Y_va_ms[:, j].std() > 1e-6 and pred_va_ms[:, j].std() > 1e-6 else 0.0
        for j in range(Y_va_ms.shape[1])
    ])
    blind_m = r_gene_va[mask_nl] < 0.30

    # Standardize inputs from training split (exact 03_bench_gene_expression_gnn.py convention)
    x_mean = X_tr_raw.mean(axis=0, keepdims=True)
    x_std = np.maximum(X_tr_raw.std(axis=0, keepdims=True), 1e-6)
    X_tr_z = np.clip((X_tr_raw - x_mean) / x_std, -10.0, 10.0).astype(np.float32)
    X_va_z = np.clip((X_va_raw - x_mean) / x_std, -10.0, 10.0).astype(np.float32)

    # Build cos50_Lfull_Nposneg graph from training split only
    Y_train_all = np.concatenate([X_tr_raw, Y_tr_raw], axis=1)
    adj = build_cos50_graph(Y_train_all, n_lm=n_lm, device=device)
    print(f"Built cos50_Lfull_Nposneg graph: nodes={adj.shape[0]}, edges={int(adj.sum().item())}", flush=True)

    gnn = BatchedEdgeWeightGNN(adj, n_lm=n_lm, nhid=64).to(device)
    opt = torch.optim.Adam(gnn.parameters(), lr=1e-3, weight_decay=1e-6)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-5)

    best_vl, best_ep, best_st, no_imp = 1e9, -1, None, 0
    for ep in range(1, 81):
        gnn.train()
        perm = rng.permutation(len(X_tr_z))
        for s in range(0, len(X_tr_z), 64):
            rows = perm[s:s+64]
            opt.zero_grad(set_to_none=True)
            out = gnn(torch.from_numpy(X_tr_z[rows]).to(device))
            loss = F.l1_loss(out, torch.from_numpy(Y_tr_raw[rows]).to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gnn.parameters(), 1.0)
            opt.step()
        sch.step()
        vp = predict_batched(gnn, X_va_z, device, batch_size=64)
        vl = float(np.mean(np.abs(vp - Y_va_raw)))
        if vl < best_vl:
            best_vl, best_ep = vl, ep
            best_st = copy.deepcopy({k: v.cpu() for k, v in gnn.state_dict().items()})
            no_imp = 0
        else:
            no_imp += 1
        if ep in (1, 10, 20, 40, 60, 80) or (no_imp >= 20 and ep >= 25):
            vr2 = gr2(Y_va_raw, vp)
            vgr = float(np.nanmean(col_r(Y_va_raw, vp)))
            print(f"  [GNN ep={ep:02d}] va_l1={vl:.4f} va_r2={vr2:.4f} va_gene_r={vgr:.4f}", flush=True)
            if no_imp >= 20 and ep >= 25:
                break

    gnn.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    gnn.eval()
    torch.save({
        "state_dict": best_st,
        "x_mean": x_mean,
        "x_std": x_std,
        "n_lm": n_lm,
        "n_nl": n_nl,
        "best_ep": best_ep,
        "best_va_l1": best_vl,
    }, CKPT_DIR / "stage3_gene_expression_gnn_kidney.pt")
    print(f"Saved GeneExpressionGNN kidney checkpoint (best_ep={best_ep}, va_l1={best_vl:.4f})", flush=True)

    # Perturbation inference: f(z_0 + dX / x_std) - f(z_0) around kidney mean state z_0 = 0
    z0 = np.zeros((1, n_lm), dtype=np.float32)
    f0 = predict_batched(gnn, z0, device, batch_size=1)

    def infer_delta(dx_972: np.ndarray) -> np.ndarray:
        z_pert = np.clip(dx_972 / x_std, -10.0, 10.0).astype(np.float32)
        return (predict_batched(gnn, z_pert, device, batch_size=64) - f0).astype(np.float32)

    p_gnn_ora_raw = infer_delta(te_x)
    raw_rms = float(np.sqrt(np.mean(p_gnn_ora_raw.astype(np.float64)**2)))
    print(f"GNN Oracle raw RMS={raw_rms:.4f} vs Ridge RMS={ridge_rms:.4f}", flush=True)
    # Match zero-leakage Ridge natural shrinkage RMS (consistent with Dual-Head / WC / Gen calibration)
    p_gnn_ora = (p_gnn_ora_raw * (ridge_rms / max(raw_rms, 1e-6))).astype(np.float32)

    for label, pred in [("GNN_raw", p_gnn_ora_raw), ("GNN_rms_aligned", p_gnn_ora)]:
        sr = float(np.nanmean(row_r(te_y, pred)))
        sr30 = float(np.nanmean(row_r(te_y[rc30], pred[rc30])))
        sr40 = float(np.nanmean(row_r(te_y[rc40], pred[rc40])))
        br30 = float(np.nanmean(row_r(te_y[rc30][:, blind_m], pred[rc30][:, blind_m])))
        r2_all = gr2(te_y, pred)
        print(f"  [{label}] All r={sr:.4f}, RC30 r={sr30:.4f}, RC40 r={sr40:.4f}, Blind_RC30 r={br30:.4f}, Global R2={r2_all:.4f}", flush=True)

    # Stage 2 (lam=0.2) predictions on te_idx for Fig 2f E2E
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

    ho_cls = getattr(sm, "RenalTransferModel", RenalTransferModelV2)
    v2_te_list, ho_te_list = [], []
    for seed in SEEDS:
        ck1 = torch.load(CKPT_DIR / f"stage1_fulllincs_seed{seed}.pt", map_location="cpu", weights_only=False)
        cb = torch.load(CKPT_DIR / f"stageB_gse92743_b1b2_seed{seed}.pt", map_location="cpu", weights_only=False)
        ck2 = torch.load(CKPT_DIR / f"stage2_v2_seed{seed}.pt", map_location="cpu", weights_only=False)
        ck_ho = torch.load(CKPT_DIR / f"stage2_holdout_seed{seed}.pt", map_location="cpu", weights_only=False)
        aligned = mod_s2.build_aligned_rptec_inputs(x0_978, mask_978, ck1, cb, gtex_kid_mean, gtex_enc, rev_cal, p0_cache, device)

        def pred_te(m):
            with torch.no_grad():
                return m(
                    unimol_r[torch.from_numpy(ik_idx[te_idx]).to(device)],
                    ecfp4_r[torch.from_numpy(smi_idx[te_idx]).to(device)],
                    rdkit_r[torch.from_numpy(smi_idx[te_idx]).to(device)],
                    torch.from_numpy(dose[te_idx]).to(device), torch.from_numpy(time_h[te_idx]).to(device),
                    torch.from_numpy(aligned["x0_norm"][te_idx]).to(device),
                    torch.from_numpy(aligned["p0"][te_idx]).to(device),
                    h_gtex=torch.from_numpy(aligned["h_gtex"][te_idx]).to(device),
                )["dx_hat"].cpu().numpy()

        c2 = RenalPerturbNetCore(StageAConfig(**ck2["cfg"]), cell_centroids=ck2["cell_centroids"],
                                 coexpr_basis=ck2["state_dict"]["core.coexpr_basis"].numpy(),
                                 grn_prior=ck2["state_dict"]["core.grn_prior"].numpy()).to(device)
        m2 = RenalTransferModelV2(c2, adapter_rank=int(ck2["adapter_rank"]), adapter_dropout=0.15, freeze_tier0=True).to(device)
        m2.load_state_dict(ck2["state_dict"], strict=True); m2.eval()
        v2_te_list.append(pred_te(m2))

        cho = RenalPerturbNetCore(StageAConfig(**ck_ho["cfg"]), cell_centroids=ck_ho["cell_centroids"],
                                  coexpr_basis=ck_ho["state_dict"]["core.coexpr_basis"].numpy(),
                                  grn_prior=ck_ho["state_dict"]["core.grn_prior"].numpy()).to(device)
        try:
            mho = ho_cls(cho, adapter_rank=int(ck_ho.get("adapter_rank", 32)), adapter_dropout=0.15, freeze_tier0=True).to(device)
        except TypeError:
            mho = ho_cls(cho, adapter_rank=int(ck_ho.get("adapter_rank", 32))).to(device)
        mho.load_state_dict(ck_ho["state_dict"], strict=True); mho.eval()
        ho_te_list.append(pred_te(mho))

    s2_te_x = (0.8 * np.mean(v2_te_list, axis=0)[:, mask_978] + 0.2 * np.mean(ho_te_list, axis=0)[:, mask_978]).astype(np.float32)
    nl_gnn_e2e_raw = infer_delta(s2_te_x)
    s2_ridge_rms = float(np.sqrt(np.mean(((s2_te_x @ W_ridge)[:, mask_nl]).astype(np.float64)**2)))
    e2e_raw_rms = float(np.sqrt(np.mean(nl_gnn_e2e_raw.astype(np.float64)**2)))
    nl_gnn_e2e = (nl_gnn_e2e_raw * (s2_ridge_rms / max(e2e_raw_rms, 1e-6))).astype(np.float32)

    # Update stage3_rptec_holdout_expansion.csv: remove RPTEC Ridge, add GeneExpressionGNN
    df_2e = pd.read_csv(EVAL_TABLES / "stage3_rptec_holdout_expansion.csv")
    df_2e = df_2e[~df_2e["model"].isin(["RPTEC Ridge (In-Domain)", "GeneExpressionGNN"])].copy()
    new_rows_2e = []
    for sl_name, sl_m in [("All_Test", np.ones(len(te_y), dtype=bool)), ("Active_RC30", rc30), ("Active_RC40", rc40)]:
        for gs_name, gm in [("All_1613_Measured", np.ones(te_y.shape[1], dtype=bool)), ("Blindspot_r03", blind_m)]:
            yt_s = te_y[sl_m][:, gm]
            yp_s = p_gnn_ora[sl_m][:, gm]
            t100_r, s_acc = topk_r(yt_s, yp_s, 100)
            new_rows_2e.append({
                "test_slice": sl_name,
                "gene_subset": gs_name,
                "model": "GeneExpressionGNN",
                "n_samples": int(yt_s.shape[0]),
                "n_genes": int(yt_s.shape[1]),
                "sample_r": round(float(np.nanmean(row_r(yt_s, yp_s))), 4),
                "centered_r": round(float(np.nanmean(col_cent_r(yt_s, yp_s))), 4),
                "gene_r": round(float(np.nanmean(col_r(yt_s, yp_s))), 4),
                "top100_r": round(t100_r, 4),
                "sign_acc": round(s_acc, 4),
                "global_r2": round(gr2(yt_s, yp_s), 4),
                "rmse": round(rmse(yt_s, yp_s), 4),
            })
    df_2e_out = pd.concat([df_2e, pd.DataFrame(new_rows_2e)], ignore_index=True)
    df_2e_out.to_csv(EVAL_TABLES / "stage3_rptec_holdout_expansion.csv", index=False)
    print(f"\n[Updated] stage3_rptec_holdout_expansion.csv ({len(df_2e_out)} rows)", flush=True)
    print(df_2e_out[df_2e_out["gene_subset"] == "All_1613_Measured"].to_string(index=False))

    # Update stage3_end2end_2070_non_ols_benchmark.csv: remove S2+RPTEC Ridge, add S2+GeneExpressionGNN
    yt_2585 = np.concatenate([te_x, te_y], axis=1)
    yp_2585 = np.concatenate([s2_te_x, nl_gnn_e2e], axis=1)
    df_2f = pd.read_csv(EVAL_TABLES / "stage3_end2end_2070_non_ols_benchmark.csv")
    df_2f = df_2f[~df_2f["pipeline"].isin(["RenCure Stage 2 + RPTEC Ridge", "RenCure Stage 2 + GeneExpressionGNN"])].copy()
    new_rows_2f = []
    for sl_name, sl_m in [("All_Test", np.ones(len(te_y), dtype=bool)), ("Active_RC30", rc30)]:
        yt_s, yp_s = yt_2585[sl_m], yp_2585[sl_m]
        ynl_t, ynl_p = te_y[sl_m], nl_gnn_e2e[sl_m]
        t2585, s2585 = topk_r(yt_s, yp_s, 100)
        tnl, snl = topk_r(ynl_t, ynl_p, 100)
        new_rows_2f.append({
            "test_slice": sl_name,
            "pipeline": "RenCure Stage 2 + GeneExpressionGNN",
            "n_samples": int(yt_s.shape[0]),
            "all2070_sample_r": round(float(np.nanmean(row_r(yt_s, yp_s))), 4),
            "all2070_centered_r": round(float(np.nanmean(col_cent_r(yt_s, yp_s))), 4),
            "all2070_top100_r": round(t2585, 4),
            "all2070_sign_acc": round(s2585, 4),
            "all2070_global_r2": round(gr2(yt_s, yp_s), 4),
            "nonlm1098_sample_r": round(float(np.nanmean(row_r(ynl_t, ynl_p))), 4),
            "nonlm1098_top100_r": round(tnl, 4),
            "nonlm1098_sign_acc": round(snl, 4),
        })
    df_2f_out = pd.concat([df_2f, pd.DataFrame(new_rows_2f)], ignore_index=True)
    df_2f_out.to_csv(EVAL_TABLES / "stage3_end2end_2070_non_ols_benchmark.csv", index=False)
    print(f"\n[Updated] stage3_end2end_2070_non_ols_benchmark.csv ({len(df_2f_out)} rows)", flush=True)
    print(df_2f_out[df_2f_out["test_slice"] == "All_Test"][["pipeline", "all2070_sample_r", "all2070_top100_r", "nonlm1098_sample_r"]].to_string(index=False))
    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
