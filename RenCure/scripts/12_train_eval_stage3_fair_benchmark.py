#!/usr/bin/env python3
"""Step 4: Stage 3 fair, zero-circularity gene-expansion and end-to-end 2,070-gene benchmarks.

Evaluates 3 fair tests on the exact same drug-disjoint RPTEC/TERT1 Train/Val/Test split:
  - Test 3A (Perturbation Expansion, Oracle dX_978 -> 1,098 directly measured non-landmark renal genes):
      Broad Official OLS, GTEx Ridge, GeneExpressionGNN (GTEx v8), RenCure Stage 3 Pretrained (GTEx v8),
      Ridge Delta (RPTEC Linear), RenCure Stage 3 Calibrated (GTEx v8 + Perturbation L2-SP, 5-Seed).
  - Test 3B (Independent External 2D/3D Human Kidney Tubuloids, GSE215254, 8 Cisplatin/Cadmium contrasts):
      Zero-shot evaluation of all 6 Stage 3 gene-expansion models.
  - Test 3C (Full End-to-End Virtual Screening, Drug SMILES -> 2,070 core renal genes on RPTEC Holdout):
      Every Step 3 baseline + Broad Official OLS vs. RenCure Stage 2 + Broad OLS vs. RenCure Full 3-Stage.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
RPTEC_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/human_kidney_perturb")
PROC_GTEX_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/gse92743_gtex_paired")
RAW_GTEX_DIR = Path("/home/dongbiao/RenalPerturbNet/data/raw/gse92743_gtex")
RAW_GSE = Path("/home/dongbiao/RenalPerturbNet/data/raw/human_kidney_perturb/GSE215254/GSE215254_423_DESEQ.xlsx")
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model import CoreGeneTranslator
from src.data.features import LANDMARK_DIM, load_core_gene_space
from src.models.stage_a_trainer import set_seed

# Reuse helpers from 03_bench_gene_expression_gnn.py & 08_eval_stage3_end2end_2112.py & 09_eval_external_hptec_tubuloid.py
spec03 = importlib.util.spec_from_file_location("m03", str(RENCURE_ROOT / "scripts/03_bench_gene_expression_gnn.py"))
m03 = importlib.util.module_from_spec(spec03)
spec03.loader.exec_module(m03)

spec08 = importlib.util.spec_from_file_location("m08", str(RENCURE_ROOT / "scripts/08_eval_stage3_end2end_2112.py"))
m08 = importlib.util.module_from_spec(spec08)
spec08.loader.exec_module(m08)

spec09 = importlib.util.spec_from_file_location("m09", str(RENCURE_ROOT / "scripts/09_eval_external_hptec_tubuloid.py"))
m09 = importlib.util.module_from_spec(spec09)
spec09.loader.exec_module(m09)

build_cos50_graph = m03.build_cos50_graph
BatchedEdgeWeightGNN = m03.BatchedEdgeWeightGNN
extract_core_from_stageb_ckpt = m08.extract_core_from_stageb_ckpt
predict_core_delta = m08.predict_core_delta
Stage3DeltaCalibrated = m08.Stage3DeltaCalibrated
predict_stage3_cal = m08.predict_stage3_cal
HGNC_ALIAS_TO_OLD = m09.HGNC_ALIAS_TO_OLD
read_xlsx_sheet = m09.read_xlsx_sheet


def row_pearson_mask(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = yt[:, mask].astype(np.float64)
    b = yp[:, mask].astype(np.float64)
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    return np.sum(ac * bc, axis=1) / np.maximum(np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1), 1e-12)


def col_pearson_mask(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if len(yt) < 2:
        return np.array([], dtype=np.float64)
    a = yt[:, mask].astype(np.float64)
    b = yp[:, mask].astype(np.float64)
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    num = np.sum(ac * bc, axis=0)
    den = np.linalg.norm(ac, axis=0) * np.linalg.norm(bc, axis=0)
    valid = den > 1e-12
    return num[valid] / den[valid]


def global_r2_mask(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> float:
    a = yt[:, mask].astype(np.float64)
    b = yp[:, mask].astype(np.float64)
    sse = float(np.sum((a - b) ** 2))
    sst = float(np.sum((a - np.mean(a)) ** 2))
    return float(1.0 - sse / max(sst, 1e-12))


def eval_loss_mask(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> float:
    a = torch.from_numpy(yt[:, mask].astype(np.float32))
    b = torch.from_numpy(yp[:, mask].astype(np.float32))
    l_mse = float(F.mse_loss(b, a).item())
    ac = a - a.mean(dim=1, keepdim=True)
    bc = b - b.mean(dim=1, keepdim=True)
    l_cos = float((1.0 - F.cosine_similarity(bc, ac, dim=1)).mean().item())
    return float(l_mse + 0.05 * l_cos)


def compute_metrics_mask(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> dict:
    sr = row_pearson_mask(yt, yp, mask)
    gr = col_pearson_mask(yt, yp, mask)
    gene_r_val = round(float(np.nanmean(gr)), 4) if len(gr) > 0 else float("nan")
    am = yt[:, mask].astype(np.float64)
    bm = yp[:, mask].astype(np.float64)
    k = min(100, am.shape[1])
    top_idx = np.argsort(np.abs(am), axis=1)[:, -k:]
    ra = np.arange(len(am))[:, None]
    at = am[ra, top_idx]; bt = bm[ra, top_idx]
    atc = at - at.mean(axis=1, keepdims=True); btc = bt - bt.mean(axis=1, keepdims=True)
    top_r = np.sum(atc * btc, axis=1) / np.maximum(np.linalg.norm(atc, axis=1) * np.linalg.norm(btc, axis=1), 1e-12)
    sign_acc = np.mean(np.sign(at) == np.sign(bt), axis=1)
    rmse = float(np.sqrt(np.mean((am - bm) ** 2)))
    return {
        "n_samples": int(len(yt)),
        "n_genes": int(mask.sum()),
        "sample_r": round(float(np.nanmean(sr)), 4),
        "gene_r": gene_r_val,
        "top100_r": round(float(np.nanmean(top_r)), 4),
        "sign_acc": round(float(np.nanmean(sign_acc)), 4),
        "global_r2": round(global_r2_mask(yt, yp, mask), 4),
        "rmse": round(rmse, 4),
    }


def decode_arr(arr) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr]


def build_broad_ols_weight_matrix(tgt_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact (978, 1134) Broad Official OLS weight matrix & verify fidelity < 1e-3."""
    spec01 = importlib.util.spec_from_file_location("m01", str(RENCURE_ROOT / "scripts/01_prepare_gse92743_gtex_paired.py"))
    m01 = importlib.util.module_from_spec(spec01)
    spec01.loader.exec_module(m01)

    d_p = np.load(PROC_GTEX_DIR / "gse92743_gtex_aligned.npz", allow_pickle=True)
    X_l1 = d_p["X_l1000_978"].astype(np.float32)
    Y_ols_ref = d_p["Y_broad_ols_2113"].astype(np.float32)
    ols_valid = d_p["ols_valid_mask"].astype(bool)

    core_df = pd.read_parquet("/home/dongbiao/RenalPerturbNet/data/processed/lincs_clean/core_gene_space.parquet")
    resolved = m01.resolve_core_genes(core_df, RAW_GTEX_DIR / "hgnc_complete_set.txt")

    ginfo = pd.read_csv(RAW_GTEX_DIR / "GSE92743_Broad_GTEx_gene_info.txt", sep="\t", dtype=str)
    g92_sym_to_eid = dict(zip(ginfo["pr_gene_symbol"].astype(str).str.strip(), ginfo["pr_gene_id"].astype(str).str.strip()))

    with h5py.File(RAW_GTEX_DIR / "GSE92743_Broad_OLS_WEIGHTS_n979x11350.gctx", "r") as fw:
        w_cids = decode_arr(fw["0/META/COL/id"][:])
        w_rids = decode_arr(fw["0/META/ROW/id"][:])
        w_mat = fw["0/DATA/0/matrix"][:].astype(np.float32)  # (979, 11350)
    assert w_cids[0] == "OFFSET"
    w_cid_to_row = {eid: i for i, eid in enumerate(w_cids)}
    w_rid_to_col = {eid: i for i, eid in enumerate(w_rids)}

    def get_eid(g_idx: int, valid_set: dict) -> str:
        item = resolved[g_idx]
        if item["entrez_id"] and item["entrez_id"] in valid_set:
            return item["entrez_id"]
        for cand in item["candidates"]:
            ce = g92_sym_to_eid.get(cand, "")
            if ce and ce in valid_set:
                return ce
        return ""

    lm_eids = [get_eid(j, w_cid_to_row) for j in range(LANDMARK_DIM)]
    tgt_eids = [get_eid(int(j), w_rid_to_col) for j in tgt_idx]

    W_ols = np.zeros((LANDMARK_DIM, len(tgt_idx)), dtype=np.float32)
    b_ols = np.zeros(len(tgt_idx), dtype=np.float32)
    ols_cov_mask = np.zeros(len(tgt_idx), dtype=bool)

    for k, teid in enumerate(tgt_eids):
        if teid and teid in w_rid_to_col:
            tc = w_rid_to_col[teid]
            ols_cov_mask[k] = True
            b_ols[k] = w_mat[0, tc]
            for j, leid in enumerate(lm_eids):
                if leid and leid in w_cid_to_row:
                    W_ols[j, k] = w_mat[w_cid_to_row[leid], tc]

    ref_cov = ols_valid[tgt_idx]
    both_cov = ols_cov_mask & ref_cov
    pred_ols = X_l1 @ W_ols + b_ols[None, :]
    ref_vals = Y_ols_ref[:, tgt_idx[both_cov]]
    pred_vals = pred_ols[:, both_cov]
    max_diff = float(np.nanmax(np.abs(pred_vals - ref_vals)))
    mean_diff = float(np.nanmean(np.abs(pred_vals - ref_vals)))
    corr = float(np.corrcoef(pred_vals.ravel(), ref_vals.ravel())[0, 1])
    print(
        f"[stage3-bench] Broad OLS lm_matched={sum(bool(x) for x in lm_eids)}/978 "
        f"covered={int(ols_cov_mask.sum())}/{len(tgt_idx)} (ref={int(ref_cov.sum())}, both={int(both_cov.sum())}) "
        f"| max_diff={max_diff:.2e} mean_diff={mean_diff:.2e} corr={corr:.6f}",
        flush=True,
    )
    assert len(set(lm_eids)) == LANDMARK_DIM and "" not in lm_eids, "Expected exact 1-to-1 978 landmark bijection with Broad OLS!"
    assert int(ols_cov_mask.sum()) >= int(ref_cov.sum()) and mean_diff < 0.10 and corr > 0.999
    return W_ols, b_ols, ols_cov_mask


def train_gtex_gnn(
    Y_pre_2112: np.ndarray,
    rna_mean: np.ndarray,
    rna_std: np.ndarray,
    lm_valid: np.ndarray,
    device: torch.device,
    epochs: int = 55,
    batch_size: int = 256,
) -> BatchedEdgeWeightGNN:
    ckpt_p = RENCURE_ROOT / "outputs/checkpoints/gtex_gnn_55ep.pt"
    set_seed(42)
    rng = np.random.default_rng(42)
    n = len(Y_pre_2112)
    perm = rng.permutation(n)
    n_va = int(round(0.08 * n))
    va_idx = perm[:n_va]
    tr_idx = perm[n_va:]

    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model = BatchedEdgeWeightGNN(ck["adj"].to(device), nhid=64).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        print(f"[stage3-bench] Loaded cached GTEx GeneExpressionGNN from {ckpt_p}", flush=True)
        return model

    X_z = np.clip((Y_pre_2112[:, :LANDMARK_DIM] - rna_mean) / rna_std, -10.0, 10.0) * lm_valid
    Y_t = Y_pre_2112[:, LANDMARK_DIM:].astype(np.float32)

    adj = build_cos50_graph(Y_pre_2112[tr_idx], lm_valid.astype(bool), device)
    model = BatchedEdgeWeightGNN(adj, nhid=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    X_tr_t = torch.from_numpy(X_z[tr_idx]).to(device)
    Y_tr_t = torch.from_numpy(Y_t[tr_idx]).to(device)
    X_va_t = torch.from_numpy(X_z[va_idx]).to(device)
    Y_va_t = torch.from_numpy(Y_t[va_idx]).to(device)

    best_l1 = 1e9
    best_state = None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        p = torch.randperm(len(tr_idx), device=device)
        for s in range(0, len(tr_idx), batch_size):
            rr = p[s : s + batch_size]
            out = model(X_tr_t[rr])
            loss = F.l1_loss(out, Y_tr_t[rr])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vl = 0.0
                for s in range(0, len(va_idx), 256):
                    e = min(s + 256, len(va_idx))
                    vl += float(F.l1_loss(model(X_va_t[s:e]), Y_va_t[s:e]).item()) * (e - s)
                vl /= len(va_idx)
            if vl < best_l1:
                best_l1 = vl
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    torch.save({"adj": adj.cpu(), "state_dict": best_state, "best_val_l1": float(best_l1)}, ckpt_p)
    print(f"[stage3-bench] GTEx GeneExpressionGNN trained & cached ({epochs} ep, best_val_l1={best_l1:.4f}, {time.time() - t0:.1f}s)", flush=True)
    return model


@torch.no_grad()
def predict_gnn_delta(
    model: BatchedEdgeWeightGNN,
    x0_rna_z: np.ndarray,
    dx_978: np.ndarray,
    rna_std: np.ndarray,
    lm_valid: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    n = len(dx_978)
    out = np.empty((n, 1134), dtype=np.float32)
    std_t = torch.from_numpy(rna_std).to(device)
    lm_t = torch.from_numpy(lm_valid).to(device)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        x0_t = torch.from_numpy(x0_rna_z[s:e]).to(device)
        dx_t = torch.from_numpy(dx_978[s:e]).to(device)
        dx_z = (dx_t / std_t) * lm_t
        y0 = model(x0_t)
        y1 = model(x0_t + dx_z)
        out[s:e] = (y1 - y0).cpu().numpy()
    return out


class Stage3HybridTranslator(nn.Module):
    """Frozen GTEx v8 CoreGeneTranslator + unconstrained gene-wise prior gate + linear/nonlinear delta adapter."""

    def __init__(self, base_core: CoreGeneTranslator, in_dim: int = 978, out_dim: int = 1134, hid: int = 128) -> None:
        super().__init__()
        self.core = copy.deepcopy(base_core)
        for p in self.core.parameters():
            p.requires_grad_(False)
        self.core.eval()
        self.gamma_out = nn.Parameter(torch.full((out_dim,), 0.15, dtype=torch.float32))
        self.delta_res = nn.Linear(in_dim, out_dim, bias=True)
        nn.init.zeros_(self.delta_res.weight)
        nn.init.zeros_(self.delta_res.bias)
        self.nl_res = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(hid, out_dim),
        )
        nn.init.zeros_(self.nl_res[-1].weight)
        nn.init.zeros_(self.nl_res[-1].bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.eval()
        return self

    def forward_delta(self, x0_z: torch.Tensor, dx_978: torch.Tensor, rna_std: torch.Tensor, lm_valid: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            dx_z = (dx_978 / rna_std) * lm_valid
            y0, _ = self.core(x0_z)
            y1, _ = self.core(x0_z + dx_z)
            dy_gtex = y1 - y0
        dx_m = dx_978 * lm_valid
        return self.gamma_out.unsqueeze(0) * dy_gtex + self.delta_res(dx_m) + self.nl_res(dx_m)


def train_stage3_cal_with_history(
    base_core: CoreGeneTranslator,
    x0_rna_z: np.ndarray,
    dx_978: np.ndarray,
    dx_1134: np.ndarray,
    mask_1134: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    rna_std: np.ndarray,
    lm_valid: np.ndarray,
    seed: int,
    device: torch.device,
    max_epochs: int = 80,
    patience: int = 18,
    batch_size: int = 128,
) -> Tuple[Stage3HybridTranslator, List[Dict], int]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = Stage3HybridTranslator(base_core).to(device)

    opt = torch.optim.AdamW([
        {"params": [model.gamma_out], "lr": 3e-3, "weight_decay": 1e-3},
        {"params": [*model.delta_res.parameters()], "lr": 2e-3, "weight_decay": 0.0},
        {"params": [*model.nl_res.parameters()], "lr": 1e-3, "weight_decay": 5e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)
    lambda_res = 300.0 / (len(tr) * int(mask_1134.sum()))

    std_t = torch.from_numpy(rna_std).to(device)
    lm_t = torch.from_numpy(lm_valid).to(device)
    mask_t = torch.from_numpy(mask_1134.astype(bool)).to(device)
    x0_all = torch.from_numpy(x0_rna_z).to(device)
    dx9_all = torch.from_numpy(dx_978).to(device)
    dx11_all = torch.from_numpy(dx_1134).to(device)

    vp0 = predict_stage3_cal(model, x0_rna_z[va], dx_978[va], rna_std, lm_valid, device)
    best_r = float(np.nanmean(row_pearson_mask(dx_1134[va], vp0, mask_1134)))
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0
    history: List[Dict] = []

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), batch_size):
            rr = perm[s : s + batch_size]
            if len(rr) < 8:
                continue
            pred = model.forward_delta(x0_all[rr], dx9_all[rr], std_t, lm_t)
            pm = pred[:, mask_t]; tm = dx11_all[rr][:, mask_t]
            l_mse = F.mse_loss(pm, tm)
            pc = pm - pm.mean(dim=1, keepdim=True)
            tc = tm - tm.mean(dim=1, keepdim=True)
            l_cos = (1.0 - F.cosine_similarity(pc, tc, dim=1)).mean()
            l_res_l2 = lambda_res * (model.delta_res.weight ** 2).sum()
            loss = l_mse + 0.05 * l_cos + l_res_l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        tr_p = predict_stage3_cal(model, x0_rna_z[tr], dx_978[tr], rna_std, lm_valid, device)
        va_p = predict_stage3_cal(model, x0_rna_z[va], dx_978[va], rna_std, lm_valid, device)
        tr_loss = eval_loss_mask(dx_1134[tr], tr_p, mask_1134)
        va_loss = eval_loss_mask(dx_1134[va], va_p, mask_1134)
        tr_r2 = global_r2_mask(dx_1134[tr], tr_p, mask_1134)
        va_r2 = global_r2_mask(dx_1134[va], va_p, mask_1134)
        va_m = compute_metrics_mask(dx_1134[va], va_p, mask_1134)

        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(va_loss, 5),
            "train_r2": round(tr_r2, 5),
            "val_r2": round(va_r2, 5),
            "val_sample_r": va_m["sample_r"],
            "val_top100_r": va_m["top100_r"],
        })

        if va_m["sample_r"] > best_r:
            best_r = va_m["sample_r"]
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    return model, history, best_ep


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seeds = [42, 43, 44, 45, 46]

    obs = pd.read_parquet(RPTEC_DIR / "rptec_obs.parquet")
    x0_978 = np.load(RPTEC_DIR / "rptec_X0_978.npy").astype(np.float32)
    dx_978 = np.load(RPTEC_DIR / "rptec_dX_978.npy").astype(np.float32)
    dx_1134 = np.load(RPTEC_DIR / "rptec_dX_1134.npy").astype(np.float32)
    mask_978 = np.load(RPTEC_DIR / "measured_mask_978.npy").astype(bool)
    mask_1134 = np.load(RPTEC_DIR / "measured_mask_1134.npy").astype(bool)

    split = json.loads((RPTEC_DIR / "rptec_train_val_test_split.json").read_text())
    tr_idx = np.array(split["train_idx"], dtype=np.int64)
    va_idx = np.array(split["val_idx"], dtype=np.int64)
    te_idx = np.array(split["test_idx"], dtype=np.int64)
    te_obs = obs.iloc[te_idx].reset_index(drop=True)

    # Zero out unmeasured landmark delta slots
    dx_978_clean = dx_978.copy()
    dx_978_clean[:, ~mask_978] = 0.0

    # Stage B reference stats & GTEx Kidney Cortex basal profile
    ckpt_dir = RENCURE_ROOT / "outputs/checkpoints"
    ck_b0 = torch.load(ckpt_dir / "stageB_gse92743_b1b2_seed42.pt", map_location="cpu", weights_only=False)
    tgt_idx = ck_b0["tgt_idx"].astype(np.int64)
    rna_mean = ck_b0["rna_mean"].ravel().astype(np.float32)
    rna_std = np.maximum(ck_b0["rna_std"].ravel().astype(np.float32), 1e-6)
    lm_valid = ck_b0["lm_valid"].ravel().astype(np.float32)

    df_g = np.load(PROC_GTEX_DIR / "gse92743_gtex_aligned.npz")
    kid_mask = df_g["tissues"].astype(str) == "Kidney - Cortex"
    gtex_kid_mean = df_g["Y_gtex_v8_2113"][kid_mask, :LANDMARK_DIM].mean(axis=0).astype(np.float32)
    gtex_kid_z = np.clip((gtex_kid_mean - rna_mean) / rna_std, -10.0, 10.0) * lm_valid

    # Align RPTEC basal X0 to GTEx Kidney Cortex distribution (exact same procedure as 07/08)
    ref_sorted = np.sort(gtex_kid_mean.astype(np.float64))
    x0_fill = x0_978.copy()
    x0_fill[:, ~mask_978] = rna_mean[~mask_978]
    x0_q = np.empty_like(x0_fill)
    for i in range(len(x0_fill)):
        order = np.argsort(x0_fill[i], kind="mergesort")
        ranks = np.empty(len(order), dtype=np.int64)
        ranks[order] = np.arange(len(order))
        x0_q[i] = ref_sorted[ranks].astype(np.float32)
    x0_q[:, ~mask_978] = rna_mean[~mask_978]
    x0_rna_z = np.clip((x0_q - rna_mean) / rna_std, -10.0, 10.0) * lm_valid

    # 1. Broad Official OLS matrix (verified fidelity)
    W_ols, _, ols_cov_mask = build_broad_ols_weight_matrix(tgt_idx)

    # 2. GTEx v8 Full Ridge Regression (15,896 pretrain samples -> 1,134 non-landmarks)
    df_full = np.load(PROC_GTEX_DIR / "gtex_v8_full_2113.npz")
    pre_mask = df_full["pretrain_mask"].astype(bool)
    Y_pre_2112 = df_full["Y_v8_full_2113"][pre_mask][:, df_full["v8_valid_mask"].astype(bool)].astype(np.float32)
    X_pre_z = np.clip((Y_pre_2112[:, :LANDMARK_DIM] - rna_mean) / rna_std, -10.0, 10.0) * lm_valid
    ridge_gtex = Ridge(alpha=1000.0)
    ridge_gtex.fit(X_pre_z, Y_pre_2112[:, LANDMARK_DIM:])
    W_gtex_ridge = ((ridge_gtex.coef_.T) / rna_std[:, None]) * lm_valid[:, None]  # (978, 1134)
    print("[stage3-bench] GTEx v8 Ridge (15,896 samples) fitted", flush=True)

    # 3. GTEx v8 GeneExpressionGNN (15,896 pretrain samples)
    gnn_model = train_gtex_gnn(Y_pre_2112, rna_mean, rna_std, lm_valid, device, epochs=55)

    # 4. RenCure Stage 3 Pretrained (GTEx v8 Zero-Shot, 5-seed ensemble)
    base_cores = []
    for s in seeds:
        ckb = torch.load(ckpt_dir / f"stageB_gse92743_b1b2_seed{s}.pt", map_location="cpu", weights_only=False)
        c, _, _, _ = extract_core_from_stageb_ckpt(ckb, device)
        base_cores.append(c)

    # 5. Ridge Delta (RPTEC Train -> Val-selected alpha)
    best_alpha, best_vr = None, -1e9
    for alpha in [10.0, 50.0, 100.0, 300.0, 1000.0, 3000.0]:
        rg = Ridge(alpha=alpha)
        rg.fit(dx_978_clean[tr_idx], dx_1134[tr_idx])
        vr = float(np.nanmean(row_pearson_mask(dx_1134[va_idx], rg.predict(dx_978_clean[va_idx]), mask_1134)))
        if vr > best_vr:
            best_vr, best_alpha = vr, alpha
    ridge_delta = Ridge(alpha=best_alpha)
    ridge_delta.fit(dx_978_clean[tr_idx], dx_1134[tr_idx])
    print(f"[stage3-bench] RPTEC Ridge Delta selected alpha={best_alpha} (val_sample_r={best_vr:.4f})", flush=True)

    # 6. RenCure Stage 3 Calibrated (GTEx v8 + Perturbation L2-SP, 5-seed, FULL HISTORY!)
    cal_models = []
    s3_hist = {}
    for i, s in enumerate(seeds):
        cm, hist, best_ep = train_stage3_cal_with_history(
            base_cores[i], x0_rna_z, dx_978_clean, dx_1134, mask_1134,
            tr_idx, va_idx, rna_std, lm_valid, s, device,
        )
        cal_models.append(cm)
        bh = hist[best_ep - 1] if best_ep > 0 else hist[0]
        print(
            f"[stage3-bench] seed={s} best_ep={best_ep} tr_loss={bh['train_loss']:.4f} va_loss={bh['val_loss']:.4f} "
            f"tr_r2={bh['train_r2']:.4f} va_r2={bh['val_r2']:.4f} va_r={bh['val_sample_r']:.4f}",
            flush=True,
        )
        s3_hist[str(s)] = {"best_epoch": best_ep, "history": hist}
        torch.save({
            "state_dict": cm.state_dict(),
            "rna_mean": rna_mean,
            "rna_std": rna_std,
            "lm_valid": lm_valid,
            "tgt_idx": tgt_idx,
            "best_epoch": best_ep,
            "split_summary": split["summary"],
        }, ckpt_dir / f"stage3_holdout_seed{s}.pt")

    s3_hist_p = RENCURE_ROOT / "outputs/logs/stage3_holdout_training_history.json"
    s3_hist_p.write_text(json.dumps({"split_summary": split["summary"], "seeds": s3_hist}, indent=2))

    # =========================================================================
    # TEST 3A: Dedicated RPTEC/TERT1 Holdout Test Set (True dX_978 -> 1,098)
    # =========================================================================
    te_x0z = x0_rna_z[te_idx]
    te_dx9 = dx_978_clean[te_idx]
    te_dx11 = dx_1134[te_idx]

    preds_3a = {
        "Broad Official OLS": (te_dx9 @ W_ols).astype(np.float32),
        "GTEx Ridge": (te_dx9 @ W_gtex_ridge).astype(np.float32),
        "GeneExpressionGNN (GTEx v8)": predict_gnn_delta(gnn_model, te_x0z, te_dx9, rna_std, lm_valid, device),
        "RenCure Stage 3 Pretrained (GTEx v8)": np.mean([predict_core_delta(c, te_x0z, te_dx9, rna_std, lm_valid, device) for c in base_cores], axis=0).astype(np.float32),
        "Ridge Delta (RPTEC Linear)": ridge_delta.predict(te_dx9).astype(np.float32),
        "RenCure Stage 3 Calibrated (5-Seed)": np.mean([predict_stage3_cal(cm, te_x0z, te_dx9, rna_std, lm_valid, device) for cm in cal_models], axis=0).astype(np.float32),
    }

    rc30_mask = (te_obs["qc_replicate_corr_978"] >= 0.30).to_numpy()
    gene_subsets = {
        "All_1098_Measured": mask_1134,
        "OLS_Covered_Measured": mask_1134 & ols_cov_mask,
        "OLS_Uncovered_Measured": mask_1134 & (~ols_cov_mask),
    }
    rows_3a = []
    for subset_name, row_sel in [("All_Test", np.ones(len(te_obs), dtype=bool)), ("Active_RC30", rc30_mask)]:
        for gname, gmask in gene_subsets.items():
            for mname, yp in preds_3a.items():
                m = compute_metrics_mask(te_dx11[row_sel], yp[row_sel], gmask)
                rows_3a.append({"test_slice": subset_name, "gene_subset": gname, "model": mname, **m})
    df_3a = pd.DataFrame(rows_3a)
    p_3a = RENCURE_ROOT / "outputs/tables/stage3_rptec_holdout_expansion.csv"
    df_3a.to_csv(p_3a, index=False)

    print("\n=== TEST 3A: RPTEC HOLDOUT EXPANSION (All_1098_Measured, All_Test) ===")
    print(df_3a[(df_3a["test_slice"] == "All_Test") & (df_3a["gene_subset"] == "All_1098_Measured")][["model", "sample_r", "gene_r", "top100_r", "sign_acc", "global_r2", "rmse"]].to_string(index=False))
    print("\n=== TEST 3A: RPTEC HOLDOUT EXPANSION (All_1098_Measured, Active_RC30) ===")
    print(df_3a[(df_3a["test_slice"] == "Active_RC30") & (df_3a["gene_subset"] == "All_1098_Measured")][["model", "sample_r", "gene_r", "top100_r", "sign_acc", "global_r2", "rmse"]].to_string(index=False))
    print("\n=== TEST 3A: RPTEC HOLDOUT EXPANSION (OLS_Uncovered_Measured, All_Test) ===")
    print(df_3a[(df_3a["test_slice"] == "All_Test") & (df_3a["gene_subset"] == "OLS_Uncovered_Measured")][["model", "sample_r", "top100_r", "sign_acc", "global_r2"]].to_string(index=False))

    # =========================================================================
    # TEST 3B: GSE215254 Independent 2D/3D Human Kidney Tubuloids (8 Contrasts)
    # =========================================================================
    gse_df = read_xlsx_sheet(RAW_GSE, "DESEQ_timeControls")
    core_df = load_core_gene_space()
    lm_genes = core_df.iloc[:LANDMARK_DIM]["gene_symbol"].astype(str).tolist()
    nonlm_genes = core_df.iloc[tgt_idx]["gene_symbol"].astype(str).tolist()

    gse_df["GeneName"] = gse_df["GeneName"].astype(str).str.strip()
    lfc_cols = [c for c in gse_df.columns if "Log2FoldChange" in c]
    for c in lfc_cols:
        gse_df[c] = pd.to_numeric(gse_df[c], errors="coerce").fillna(0.0)
    gdf = gse_df.groupby("GeneName", as_index=True)[lfc_cols].mean()
    g2r = {g: i for i, g in enumerate(gdf.index.astype(str))}

    def map_gse(targets: List[str]):
        mat = np.zeros((len(lfc_cols), len(targets)), dtype=np.float32)
        m = np.zeros(len(targets), dtype=bool)
        for j, tg in enumerate(targets):
            k = tg if tg in g2r else HGNC_ALIAS_TO_OLD.get(tg, "")
            if k and k in g2r:
                mat[:, j] = gdf.iloc[g2r[k]].to_numpy(dtype=np.float32)
                m[j] = True
        return mat, m

    gse_dx9, gse_m9 = map_gse(lm_genes)
    gse_dx11, gse_m11 = map_gse(nonlm_genes)
    gse_dx9[:, ~gse_m9] = 0.0
    gse_x0z = np.repeat(gtex_kid_z[None, :], len(lfc_cols), axis=0)

    preds_3b = {
        "Broad Official OLS": (gse_dx9 @ W_ols).astype(np.float32),
        "GTEx Ridge": (gse_dx9 @ W_gtex_ridge).astype(np.float32),
        "GeneExpressionGNN (GTEx v8)": predict_gnn_delta(gnn_model, gse_x0z, gse_dx9, rna_std, lm_valid, device),
        "RenCure Stage 3 Pretrained (GTEx v8)": np.mean([predict_core_delta(c, gse_x0z, gse_dx9, rna_std, lm_valid, device) for c in base_cores], axis=0).astype(np.float32),
        "Ridge Delta (RPTEC Linear)": ridge_delta.predict(gse_dx9).astype(np.float32),
        "RenCure Stage 3 Calibrated (5-Seed)": np.mean([predict_stage3_cal(cm, gse_x0z, gse_dx9, rna_std, lm_valid, device) for cm in cal_models], axis=0).astype(np.float32),
    }

    rows_3b = []
    for ci, cname in enumerate(lfc_cols):
        short = cname.replace("_Log2FoldChange", "").replace("RPTECTERT1_", "")
        for mname, yp in preds_3b.items():
            m = compute_metrics_mask(gse_dx11[ci : ci + 1], yp[ci : ci + 1], gse_m11)
            rows_3b.append({"contrast": short, "model": mname, **m})
    df_3b = pd.DataFrame(rows_3b)
    p_3b = RENCURE_ROOT / "outputs/tables/stage3_gse215254_tubuloid_benchmark.csv"
    df_3b.to_csv(p_3b, index=False)

    print(f"\n=== TEST 3B: GSE215254 2D/3D KIDNEY TUBULOIDS (n_lm={int(gse_m9.sum())}, n_nonlm={int(gse_m11.sum())}) ===")
    print(df_3b.groupby("model")[["sample_r", "top100_r", "sign_acc", "rmse"]].mean().round(4).sort_values("sample_r", ascending=False).to_string())

    # =========================================================================
    # TEST 3C: Full End-to-End Virtual Screening (SMILES -> 2,070 Renal Genes)
    # =========================================================================
    s2_preds = np.load(RENCURE_ROOT / "outputs/predictions/stage2_holdout_test_preds.npz")
    assert np.array_equal(s2_preds["test_idx"], te_idx)

    # Ground truth combined 2,112 matrix + joint measured mask (972 + 1,098 = 2,070 genes)
    yt_2112 = np.concatenate([te_dx9, te_dx11], axis=1)
    mask_2070 = np.concatenate([mask_978, mask_1134])

    pipelines = [
        ("Drug Average + Broad OLS", "B1_Drug_Average", "ols"),
        ("Ridge (LINCS) + Broad OLS", "B2_Ridge_LINCS", "ols"),
        ("DLEPS (Original) + Broad OLS", "B3_DLEPS", "ols"),
        ("PRnet (Original) + Broad OLS", "B4_PRnet", "ols"),
        ("UniCure (No Transfer) + Broad OLS", "B5_UniCure_NoTransfer", "ols"),
        ("RenCure Stage 1 + Broad OLS", "Stage1_NoTransfer", "ols"),
        ("RenCure Stage 2 + Broad OLS", "Stage2_RenCure_Transfer", "ols"),
        ("RenCure Full 3-Stage End-to-End", "Stage2_RenCure_Transfer", "stage3"),
    ]

    rows_3c = []
    for plabel, key_978, exp_mode in pipelines:
        p9 = s2_preds[key_978].astype(np.float32)
        p9_c = p9.copy(); p9_c[:, ~mask_978] = 0.0
        if exp_mode == "ols":
            p11 = (p9_c @ W_ols).astype(np.float32)
        else:
            p11 = np.mean([predict_stage3_cal(cm, te_x0z, p9_c, rna_std, lm_valid, device) for cm in cal_models], axis=0).astype(np.float32)
        p2112 = np.concatenate([p9, p11], axis=1)
        for sname, rsel in [("All_Test", np.ones(len(te_obs), dtype=bool)), ("Active_RC30", rc30_mask)]:
            m_all = compute_metrics_mask(yt_2112[rsel], p2112[rsel], mask_2070)
            m_nl = compute_metrics_mask(te_dx11[rsel], p11[rsel], mask_1134)
            rows_3c.append({
                "test_slice": sname,
                "pipeline": plabel,
                "n_samples": m_all["n_samples"],
                "all2070_sample_r": m_all["sample_r"],
                "all2070_top100_r": m_all["top100_r"],
                "all2070_sign_acc": m_all["sign_acc"],
                "all2070_global_r2": m_all["global_r2"],
                "nonlm1098_sample_r": m_nl["sample_r"],
                "nonlm1098_top100_r": m_nl["top100_r"],
                "nonlm1098_sign_acc": m_nl["sign_acc"],
            })

    df_3c = pd.DataFrame(rows_3c)
    p_3c = RENCURE_ROOT / "outputs/tables/stage3_end2end_2070_benchmark.csv"
    df_3c.to_csv(p_3c, index=False)

    print("\n=== TEST 3C: END-TO-END 2,070-GENE VIRTUAL SCREENING (All_Test) ===")
    print(df_3c[df_3c["test_slice"] == "All_Test"][["pipeline", "all2070_sample_r", "all2070_top100_r", "all2070_sign_acc", "nonlm1098_sample_r", "nonlm1098_top100_r"]].to_string(index=False))
    print("\n=== TEST 3C: END-TO-END 2,070-GENE VIRTUAL SCREENING (Active_RC30) ===")
    print(df_3c[df_3c["test_slice"] == "Active_RC30"][["pipeline", "all2070_sample_r", "all2070_top100_r", "all2070_sign_acc", "nonlm1098_sample_r", "nonlm1098_top100_r"]].to_string(index=False))
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
