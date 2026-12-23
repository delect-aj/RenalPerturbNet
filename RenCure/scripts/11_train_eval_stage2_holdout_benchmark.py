#!/usr/bin/env python3
"""Step 3: Dedicated drug-disjoint RPTEC/TERT1 Train/Val/Test split + Stage 2 transfer learning
+ fair zero-transfer evaluation of ALL 5 original LINCS baselines (Drug Average, Ridge, DLEPS,
PRnet, UniCure) directly on the held-out real human kidney test set.

Per user requirement:
  - UniCure, PRnet, DLEPS, Ridge (LINCS), and Drug Average are evaluated WITHOUT transfer
    using their original pretrained non-kidney LINCS weights.
  - Stage 2 logs genuine epoch-by-epoch train_loss, val_loss, train_r2, val_r2 (global delta R^2).
  - Saves test predictions for all 8 models to stage2_holdout_test_preds.npz for Stage 3
    End-to-End 2,070-gene evaluation.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.model_selection import StratifiedShuffleSplit

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
RPTEC_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/human_kidney_perturb")
LINCS_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/lincs_clean")
BENCH_DIR = Path("/home/dongbiao/RenalPerturbNet/results/benchmark")
BENCH_CACHE = BENCH_DIR / "cache"
BENCH_TABLES = BENCH_DIR / "tables"
EXT_DIR = BENCH_DIR / "external"
SPLITS_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/lincs_clean/splits")

sys.path.insert(0, str(RENCURE_ROOT))
sys.path.insert(0, str(EXT_DIR / "PRnet"))
sys.path.insert(0, str(EXT_DIR / "UniCure"))
sys.path.insert(0, str(EXT_DIR / "DLEPS/code/DLEPS"))

from scripts.model import (
    RenalPerturbNetCore,
    RenalTransferModel,
    StageAConfig,
    differentiable_progeny_ulm,
)
from src.data.features import LANDMARK_DIM, RENCURE_CACHE_DIR
from src.models.stage_a_trainer import set_seed

def _load_py_mod(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod

prnet_mod = _load_py_mod("ext_prnet_pgm", EXT_DIR / "PRnet/models/PRnet.py")
PGM = prnet_mod.PGM
unicure_mod = _load_py_mod("ext_unicure_model", EXT_DIR / "UniCure/model.py")
UniCure = unicure_mod.UniCure
import zinc_grammar

# Load shared helpers from 07_train_stage2_rptec_transfer.py
spec07 = importlib.util.spec_from_file_location("m07", str(RENCURE_ROOT / "scripts/07_train_stage2_rptec_transfer.py"))
m07 = importlib.util.module_from_spec(spec07)
spec07.loader.exec_module(m07)

load_rptec_mol_store = m07.load_rptec_mol_store
prepare_aligned_inputs = m07.prepare_aligned_inputs
masked_transfer_loss = m07.masked_transfer_loss
predict_model = m07.predict_model

# Grammar-VAE worker globals for DLEPS z56 computation on novel RPTEC drugs
_PRODS = zinc_grammar.GCFG.productions()
_N_CHARS = len(_PRODS)
_PROD_MAP = {p: i for i, p in enumerate(_PRODS)}
_LONG_TOKENS = [a for a in list(zinc_grammar.GCFG._lexical_index.keys()) if len(a) > 1]
_REPS = ["$", "%", "^"]
_MAX_LEN = 277
_WORKER_PARSER = None


def _init_parser():
    global _WORKER_PARSER
    _WORKER_PARSER = nltk.ChartParser(zinc_grammar.GCFG)


def _tokenize_smi(smi: str) -> list[str]:
    for a, r in zip(_LONG_TOKENS, _REPS):
        smi = smi.replace(a, r)
    return [_LONG_TOKENS[_REPS.index(ch)] if ch in _REPS else ch for ch in smi]


def _parse_smi(smi: str) -> tuple[bool, list[int]]:
    global _WORKER_PARSER
    if _WORKER_PARSER is None:
        _WORKER_PARSER = nltk.ChartParser(zinc_grammar.GCFG)
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            return False, []
        can = Chem.MolToSmiles(mol)
        tree = next(_WORKER_PARSER.parse(_tokenize_smi(can)))
        idxs = [_PROD_MAP[p] for p in tree.productions()]
        return True, idxs[:_MAX_LEN]
    except Exception:
        return False, []


def _encode_onehot(parsed: list[tuple[bool, list[int]]]) -> np.ndarray:
    arr = np.zeros((len(parsed), _MAX_LEN, _N_CHARS), dtype=np.float32)
    for i, (ok, idxs) in enumerate(parsed):
        if not ok or len(idxs) == 0:
            arr[i, :, -1] = 1.0
            continue
        n = min(len(idxs), _MAX_LEN)
        arr[i, np.arange(n), idxs[:n]] = 1.0
        if n < _MAX_LEN:
            arr[i, n:, -1] = 1.0
    return arr


class DLEPSMLP(nn.Module):
    def __init__(self, in_dim: int = 56, out_dim: int = 978, drop: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(1024, 1024),
            nn.Tanh(),
            nn.Dropout(drop),
            nn.Linear(1024, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def compute_global_r2_masked(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> float:
    a = yt[:, mask].astype(np.float64)
    b = yp[:, mask].astype(np.float64)
    sse = float(np.sum((a - b) ** 2))
    sst = float(np.sum((a - np.mean(a)) ** 2))
    return float(1.0 - sse / max(sst, 1e-12))


def compute_row_r_masked(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = yt[:, mask].astype(np.float64)
    b = yp[:, mask].astype(np.float64)
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    return np.sum(ac * bc, axis=1) / np.maximum(np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1), 1e-12)


def compute_simple_eval_loss(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> float:
    a = torch.from_numpy(yt[:, mask].astype(np.float32))
    b = torch.from_numpy(yp[:, mask].astype(np.float32))
    l_reg = float(F.smooth_l1_loss(b, a, beta=0.3).item())
    ac = a - a.mean(dim=1, keepdim=True)
    bc = b - b.mean(dim=1, keepdim=True)
    l_cos = float((1.0 - F.cosine_similarity(bc, ac, dim=1)).mean().item())
    return float(l_reg + 1.0 * l_cos)


def compute_full_metrics(
    yt: np.ndarray,
    yp: np.ndarray,
    mask: np.ndarray,
    W_progeny: np.ndarray,
    rows: np.ndarray,
    seed: int = 2026,
) -> dict:
    yt_s = yt[rows]
    yp_s = yp[rows]
    if len(yt_s) == 0:
        return {"n": 0, "all972_r": np.nan, "ci_low": np.nan, "ci_high": np.nan, "top100_r": np.nan, "progeny14_r": np.nan, "sign_acc": np.nan, "global_r2": np.nan, "rmse": np.nan}

    r_all = compute_row_r_masked(yt_s, yp_s, mask)
    am = yt_s[:, mask].astype(np.float64)
    bm = yp_s[:, mask].astype(np.float64)
    k = min(100, am.shape[1])
    top_idx = np.argsort(np.abs(am), axis=1)[:, -k:]
    ra = np.arange(len(am))[:, None]
    at = am[ra, top_idx]; bt = bm[ra, top_idx]
    atc = at - at.mean(axis=1, keepdims=True); btc = bt - bt.mean(axis=1, keepdims=True)
    r_top = np.sum(atc * btc, axis=1) / np.maximum(np.linalg.norm(atc, axis=1) * np.linalg.norm(btc, axis=1), 1e-12)
    sign_acc = np.mean(np.sign(at) == np.sign(bt), axis=1)

    yt_f = yt_s.copy(); yt_f[:, ~mask] = 0.0
    yp_f = yp_s.copy(); yp_f[:, ~mask] = 0.0
    with torch.no_grad():
        wt = torch.from_numpy(W_progeny.astype(np.float32))
        pt = differentiable_progeny_ulm(torch.from_numpy(yt_f.astype(np.float32)), wt).numpy().astype(np.float64)
        pp = differentiable_progeny_ulm(torch.from_numpy(yp_f.astype(np.float32)), wt).numpy().astype(np.float64)
    ptc = pt - pt.mean(axis=1, keepdims=True); ppc = pp - pp.mean(axis=1, keepdims=True)
    r_prog = np.sum(ptc * ppc, axis=1) / np.maximum(np.linalg.norm(ptc, axis=1) * np.linalg.norm(ppc, axis=1), 1e-12)

    rng = np.random.default_rng(seed)
    boots = [float(np.nanmean(r_all[rng.integers(0, len(r_all), len(r_all))])) for _ in range(1000)]
    return {
        "n": int(len(yt_s)),
        "all972_r": round(float(np.nanmean(r_all)), 4),
        "ci_low": round(float(np.percentile(boots, 2.5)), 4),
        "ci_high": round(float(np.percentile(boots, 97.5)), 4),
        "top100_r": round(float(np.nanmean(r_top)), 4),
        "progeny14_r": round(float(np.nanmean(r_prog)), 4),
        "sign_acc": round(float(np.nanmean(sign_acc)), 4),
        "global_r2": round(compute_global_r2_masked(yt_s, yp_s, mask), 4),
        "rmse": round(float(np.sqrt(np.mean((am - bm) ** 2))), 4),
    }


def build_drug_disjoint_split(obs: pd.DataFrame, seed: int = 2026) -> dict:
    drugs = obs.groupby("inchikey_14", sort=True).agg(
        in_lincs=("in_lincs_flag", "first"),
        max_rc=("qc_replicate_corr_978", "max"),
        n_cond=("condition_id", "count"),
    ).reset_index()
    drugs["is_active"] = (drugs["max_rc"] >= 0.30).astype(int)
    drugs["strat"] = drugs["in_lincs"].astype(int).astype(str) + "_" + drugs["is_active"].astype(str)

    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=31, random_state=seed)
    trv_pos, te_pos = next(sss_test.split(drugs, drugs["strat"]))
    trv_drugs = drugs.iloc[trv_pos].reset_index(drop=True)
    test_drugs = sorted(drugs.iloc[te_pos]["inchikey_14"].astype(str).tolist())

    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=15, random_state=seed + 1)
    tr_pos, va_pos = next(sss_val.split(trv_drugs, trv_drugs["strat"]))
    train_drugs = sorted(trv_drugs.iloc[tr_pos]["inchikey_14"].astype(str).tolist())
    val_drugs = sorted(trv_drugs.iloc[va_pos]["inchikey_14"].astype(str).tolist())

    assert len(set(train_drugs) & set(val_drugs)) == 0
    assert len(set(train_drugs) & set(test_drugs)) == 0
    assert len(set(val_drugs) & set(test_drugs)) == 0
    assert len(test_drugs) == 31

    ik_arr = obs["inchikey_14"].astype(str)
    tr_idx = np.where(ik_arr.isin(train_drugs))[0]
    va_idx = np.where(ik_arr.isin(val_drugs))[0]
    te_idx = np.where(ik_arr.isin(test_drugs))[0]

    assert len(tr_idx) + len(va_idx) + len(te_idx) == len(obs)
    te_obs = obs.iloc[te_idx]
    assert int((te_obs["in_lincs_flag"] == False).sum()) > 0
    assert int((te_obs["in_lincs_flag"] == True).sum()) > 0
    assert int((te_obs["qc_replicate_corr_978"] >= 0.30).sum()) >= 15
    assert int((te_obs["qc_replicate_corr_978"] >= 0.40).sum()) >= 5

    split = {
        "split_seed": seed,
        "train_drugs": train_drugs,
        "val_drugs": val_drugs,
        "test_drugs": test_drugs,
        "train_idx": tr_idx.tolist(),
        "val_idx": va_idx.tolist(),
        "test_idx": te_idx.tolist(),
        "summary": {
            "n_train_drugs": len(train_drugs),
            "n_val_drugs": len(val_drugs),
            "n_test_drugs": len(test_drugs),
            "n_train_conds": len(tr_idx),
            "n_val_conds": len(va_idx),
            "n_test_conds": len(te_idx),
            "n_test_in_lincs_drugs": int(te_obs.groupby("inchikey_14")["in_lincs_flag"].first().sum()),
            "n_test_novel_drugs": int((~te_obs.groupby("inchikey_14")["in_lincs_flag"].first()).sum()),
            "n_test_rc30": int((te_obs["qc_replicate_corr_978"] >= 0.30).sum()),
            "n_test_rc40": int((te_obs["qc_replicate_corr_978"] >= 0.40).sum()),
        },
    }
    return split


def get_or_build_rptec_dleps_z56(obs: pd.DataFrame, device: torch.device) -> tuple[dict[str, int], np.ndarray]:
    cache_p = RENCURE_CACHE_DIR / "rptec_dleps_z56.npz"
    if cache_p.exists():
        d = np.load(cache_p, allow_pickle=True)
        iks = [str(x) for x in d["inchikey_14"].tolist()]
        return {k: i for i, k in enumerate(iks)}, d["z_56"].astype(np.float32)

    z_lincs = np.load(BENCH_CACHE / "dleps_z56_by_ik14.npz", allow_pickle=True)
    lincs_map = {str(k): z_lincs["z_56"][i].astype(np.float32) for i, k in enumerate(z_lincs["inchikey_14"].tolist())}
    lincs_mean = z_lincs["z_56"].mean(axis=0).astype(np.float32)

    uniq = obs[["inchikey_14", "canonical_smiles"]].drop_duplicates("inchikey_14").reset_index(drop=True)
    iks = uniq["inchikey_14"].astype(str).tolist()
    smis = uniq["canonical_smiles"].astype(str).tolist()

    missing_pos = [i for i, k in enumerate(iks) if k not in lincs_map]
    z_out = np.zeros((len(iks), 56), dtype=np.float32)
    for i, k in enumerate(iks):
        if k in lincs_map:
            z_out[i] = lincs_map[k]

    if missing_pos:
        print(f"[stage2-bench] Computing DLEPS ZINC Grammar-VAE z56 for {len(missing_pos)} novel RPTEC drugs...", flush=True)
        miss_smis = [smis[i] for i in missing_pos]
        with mp.Pool(processes=8, initializer=_init_parser) as pool:
            parsed = list(pool.map(_parse_smi, miss_smis))
        ok_mask = np.array([ok for ok, _ in parsed], dtype=bool)
        print(f"[stage2-bench] Parsed {int(ok_mask.sum())}/{len(missing_pos)} novel SMILES", flush=True)

        with h5py.File(EXT_DIR / "DLEPS_30000.h5", "r") as f:
            mw = f["model_weights"]
            def get_wb(layer: str, sub: str):
                w = torch.from_numpy(mw[layer][sub]["kernel:0"][:]).to(device=device, dtype=torch.float32)
                b = torch.from_numpy(mw[layer][sub]["bias:0"][:]).to(device=device, dtype=torch.float32)
                return w, b
            c1w, c1b = get_wb("conv_1", "conv_1_2")
            c2w, c2b = get_wb("conv_2", "conv_2_2")
            c3w, c3b = get_wb("conv_3", "conv_3_2")
            d1w, d1b = get_wb("dense_1", "dense_1_2")
            zmw, zmb = get_wb("z_mean", "z_mean_2")

        with torch.no_grad():
            x = torch.from_numpy(_encode_onehot(parsed)).to(device=device, dtype=torch.float32).permute(0, 2, 1)
            x = F.relu(F.conv1d(x, c1w.permute(2, 1, 0), c1b))
            x = F.relu(F.conv1d(x, c2w.permute(2, 1, 0), c2b))
            x = F.relu(F.conv1d(x, c3w.permute(2, 1, 0), c3b))
            x = x.permute(0, 2, 1).contiguous().view(x.size(0), -1)
            x = F.relu(x @ d1w + d1b)
            z_miss = (x @ zmw + zmb).cpu().numpy().astype(np.float32)

        for local_j, orig_i in enumerate(missing_pos):
            z_out[orig_i] = z_miss[local_j] if ok_mask[local_j] else lincs_mean

    np.savez_compressed(cache_p, inchikey_14=np.array(iks, dtype=object), z_56=z_out)
    print(f"[stage2-bench] Cached {cache_p} ({z_out.shape})", flush=True)
    return {k: i for i, k in enumerate(iks)}, z_out


def train_stage2_with_history(
    base_core: RenalPerturbNetCore,
    tr_rows: np.ndarray,
    va_rows: np.ndarray,
    aligned: Dict[str, np.ndarray],
    dx_true: np.ndarray,
    mask_np: np.ndarray,
    ik_idx: np.ndarray,
    smi_idx: np.ndarray,
    dose: np.ndarray,
    time_h: np.ndarray,
    mol_store: dict,
    seed: int,
    device: torch.device,
    is_transfer: bool = True,
    max_epochs: int = 60,
    patience: int = 12,
    batch_size: int = 128,
) -> Tuple[RenalTransferModel, List[Dict], int]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    mask_t = torch.from_numpy(mask_np.astype(bool)).to(device)

    model = RenalTransferModel(base_core, adapter_rank=32, adapter_dropout=0.15).to(device)
    bb_named, ad_named = model.split_named_params()

    if is_transfer:
        bb_anchor = {n: p.detach().clone() for n, p in bb_named}
        ad_anchor = {n: p.detach().clone() for n, p in ad_named}
        optimizer = torch.optim.AdamW([
            {"params": [p for _, p in bb_named], "lr": 3e-5, "weight_decay": 1e-2},
            {"params": [p for _, p in ad_named], "lr": 3e-4, "weight_decay": 1e-2},
        ])
        w_l2sp_bb, w_l2sp_ad = 0.05, 0.01
    else:
        bb_anchor, ad_anchor = None, None
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-2)
        w_l2sp_bb, w_l2sp_ad = 0.0, 0.0

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    dx_t_all = torch.from_numpy(dx_true.astype(np.float32)).to(device)

    vp0 = predict_model(model, va_rows, aligned, ik_idx, smi_idx, dose, time_h, mol_store, device)
    best_r = float(np.nanmean(compute_row_r_masked(dx_true[va_rows], vp0, mask_np)))
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0
    history: List[Dict] = []

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(tr_rows)
        for s in range(0, len(perm), batch_size):
            rr = perm[s : s + batch_size]
            if len(rr) < 8:
                continue
            ik_t = torch.from_numpy(ik_idx[rr]).to(device)
            smi_t = torch.from_numpy(smi_idx[rr]).to(device)
            out = model(
                mol_store["unimol"][ik_t],
                mol_store["ecfp4"][smi_t].float(),
                mol_store["rdkit"][smi_t],
                torch.from_numpy(dose[rr]).to(device),
                torch.from_numpy(time_h[rr]).to(device),
                torch.from_numpy(aligned["x0_norm"][rr]).to(device),
                torch.from_numpy(aligned["p0"][rr]).to(device),
                h_gtex=torch.from_numpy(aligned["h_gtex"][rr]).to(device),
            )
            ld = masked_transfer_loss(out["dx_hat"], dx_t_all[rr], mask_t, mol_store["W_progeny_t"])
            loss = ld["total"]
            if is_transfer:
                l2_bb = sum(((p - bb_anchor[n]) ** 2).sum() for n, p in bb_named)
                l2_ad = sum(((p - ad_anchor[n]) ** 2).sum() for n, p in ad_named)
                loss = loss + w_l2sp_bb * l2_bb * 1e-4 + w_l2sp_ad * l2_ad * 1e-4
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        # Consistent eval-mode train & val loss and global delta R^2
        tr_p = predict_model(model, tr_rows, aligned, ik_idx, smi_idx, dose, time_h, mol_store, device)
        va_p = predict_model(model, va_rows, aligned, ik_idx, smi_idx, dose, time_h, mol_store, device)
        tr_loss = compute_simple_eval_loss(dx_true[tr_rows], tr_p, mask_np)
        va_loss = compute_simple_eval_loss(dx_true[va_rows], va_p, mask_np)
        tr_r2 = compute_global_r2_masked(dx_true[tr_rows], tr_p, mask_np)
        va_r2 = compute_global_r2_masked(dx_true[va_rows], va_p, mask_np)
        va_r = float(np.nanmean(compute_row_r_masked(dx_true[va_rows], va_p, mask_np)))

        am = dx_true[va_rows][:, mask_np].astype(np.float64)
        bm = va_p[:, mask_np].astype(np.float64)
        top_idx = np.argsort(np.abs(am), axis=1)[:, -100:]
        ra = np.arange(len(am))[:, None]
        at = am[ra, top_idx]; bt = bm[ra, top_idx]
        atc = at - at.mean(axis=1, keepdims=True); btc = bt - bt.mean(axis=1, keepdims=True)
        va_top = float(np.nanmean(np.sum(atc * btc, axis=1) / np.maximum(np.linalg.norm(atc, axis=1) * np.linalg.norm(btc, axis=1), 1e-12)))

        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(va_loss, 5),
            "train_r2": round(tr_r2, 5),
            "val_r2": round(va_r2, 5),
            "val_all972_r": round(va_r, 4),
            "val_top100_r": round(va_top, 4),
        })

        if va_r > best_r:
            best_r = va_r
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    return model, history, best_ep


def eval_zero_transfer_baselines(
    obs: pd.DataFrame,
    te_idx: np.ndarray,
    x0_l1_raw_hat: np.ndarray,
    mol_store: dict,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Run all 5 original LINCS non-kidney baselines WITHOUT any transfer on RPTEC test set."""
    te_obs = obs.iloc[te_idx].reset_index(drop=True)
    te_x0 = x0_l1_raw_hat[te_idx].astype(np.float32)

    nk_obs = pd.read_parquet(LINCS_DIR / "lincs_nonkidney_obs.parquet", columns=["inchikey_14", "canonical_smiles", "dose_uM", "time_h"])
    nk_x0 = np.load(LINCS_DIR / "lincs_nonkidney_X0_l3_978.npy", mmap_mode="r")
    nk_dx = np.load(LINCS_DIR / "lincs_nonkidney_deltaX_978.npy", mmap_mode="r")
    # Locate exact nonkidney_split_indices.npz used by Step 3 benchmarks
    sp_candidates = [
        BENCH_DIR / "splits/nonkidney_split_indices.npz",
        Path("/home/dongbiao/RenalPerturbNet/data/splits/nonkidney_split_indices.npz"),
        SPLITS_DIR / "nonkidney_split_indices.npz",
    ]
    sp_path = next((p for p in sp_candidates if p.exists()), None)
    assert sp_path is not None, f"Cannot find nonkidney_split_indices.npz in {sp_candidates}"
    train_idx = np.load(sp_path)["train_idx"]

    preds: Dict[str, np.ndarray] = {}

    # 1. B1: Drug Average (LINCS nonkidney_train lookup, global mean for unseen drugs)
    tr_iks = nk_obs.iloc[train_idx]["inchikey_14"].astype(str).to_numpy()
    uniq_iks, inv = np.unique(tr_iks, return_inverse=True)
    sum_mat = np.zeros((len(uniq_iks), 978), dtype=np.float64)
    counts = np.zeros(len(uniq_iks), dtype=np.int64)
    gsum = np.zeros(978, dtype=np.float64)
    for s in range(0, len(train_idx), 20000):
        e = min(s + 20000, len(train_idx))
        blk = np.asarray(nk_dx[train_idx[s:e], :978], dtype=np.float64)
        np.add.at(sum_mat, inv[s:e], blk)
        np.add.at(counts, inv[s:e], 1)
        gsum += blk.sum(axis=0)
    ik_to_mean = {ik: (sum_mat[i] / counts[i]).astype(np.float32) for i, ik in enumerate(uniq_iks)}
    gmean = (gsum / len(train_idx)).astype(np.float32)
    preds["B1_Drug_Average"] = np.stack([ik_to_mean.get(str(k), gmean) for k in te_obs["inchikey_14"]], axis=0)
    print(f"[stage2-bench] B1_Drug_Average done ({int(te_obs['inchikey_14'].isin(ik_to_mean).sum())}/{len(te_obs)} test rows matched LINCS)", flush=True)

    # 2. B2: Ridge Regression (LINCS nonkidney_train, exact closed form with saved alpha)
    fp_cache = np.load(BENCH_CACHE / "fingerprints_cache.npz", allow_pickle=True)
    lincs_smis = [str(s) for s in fp_cache["smiles"].tolist()]
    lincs_smi_to_idx = {s: i for i, s in enumerate(lincs_smis)}
    lincs_ecfp = fp_cache["ecfp4"]
    lincs_fcfp = fp_cache["fcfp4"]

    def get_ld(df: pd.DataFrame) -> np.ndarray:
        return np.log10(np.maximum(df["dose_uM"].to_numpy(dtype=np.float64), 1e-6))

    nk_ld = get_ld(nk_obs)
    d_mean = float(nk_ld[train_idx].mean())
    d_std = float(max(nk_ld[train_idx].std(), 1e-6))
    x0_mean = np.zeros(978, dtype=np.float64)
    x0_sq = np.zeros(978, dtype=np.float64)
    for s in range(0, len(train_idx), 20000):
        blk = np.asarray(nk_x0[train_idx[s:s + 20000], :978], dtype=np.float64)
        x0_mean += blk.sum(axis=0)
        x0_sq += (blk ** 2).sum(axis=0)
    x0_mean /= len(train_idx)
    x0_std = np.maximum(np.sqrt(np.maximum(x0_sq / len(train_idx) - x0_mean ** 2, 1e-8)), 1e-4)

    F_DIM = 2048 + 978 + 2
    G = torch.zeros((F_DIM, F_DIM), dtype=torch.float64, device=device)
    B = torch.zeros((F_DIM, 978), dtype=torch.float64, device=device)
    sum_F = torch.zeros(F_DIM, dtype=torch.float64, device=device)
    sum_Y = torch.zeros(978, dtype=torch.float64, device=device)
    for s in range(0, len(train_idx), 20000):
        rows = train_idx[s:s + 20000]
        fi = np.array([lincs_smi_to_idx[str(sm)] for sm in nk_obs.iloc[rows]["canonical_smiles"]], dtype=np.int64)
        fp = lincs_ecfp[fi].astype(np.float64)
        x0z = (np.asarray(nk_x0[rows, :978], dtype=np.float64) - x0_mean[None, :]) / x0_std[None, :]
        dz = ((nk_ld[rows] - d_mean) / d_std)[:, None]
        is24 = (nk_obs.iloc[rows]["time_h"].to_numpy(dtype=np.float64) >= 12.0).astype(np.float64)[:, None]
        Ft = torch.from_numpy(np.hstack([fp, x0z, dz, is24])).to(device)
        Yt = torch.from_numpy(np.asarray(nk_dx[rows, :978], dtype=np.float64)).to(device)
        G.addmm_(Ft.T, Ft); B.addmm_(Ft.T, Yt)
        sum_F.add_(Ft.sum(dim=0)); sum_Y.add_(Yt.sum(dim=0))
    n_tr = len(train_idx)
    mF = sum_F / n_tr; mY = sum_Y / n_tr
    b2_alpha = float(json.loads((BENCH_TABLES / "b2_metrics.json").read_text())["best_alpha"])
    W_b2 = torch.linalg.solve((G - n_tr * torch.outer(mF, mF)) + b2_alpha * torch.eye(F_DIM, dtype=torch.float64, device=device), B - n_tr * torch.outer(mF, mY)).cpu().numpy()
    mF_np, mY_np = mF.cpu().numpy(), mY.cpu().numpy()
    del G, B

    # Use rptec_mol_features ECFP4 for test drugs (verify exact bit match on overlapping SMILES)
    te_ecfp_idx = np.array([mol_store["smi_to_idx"][str(sm)] for sm in te_obs["canonical_smiles"]], dtype=np.int64)
    te_ecfp = mol_store["ecfp4_np"][te_ecfp_idx].astype(np.float64)
    overlap_checks = []
    for sm in te_obs["canonical_smiles"].drop_duplicates():
        s = str(sm)
        if s in lincs_smi_to_idx:
            a = mol_store["ecfp4_np"][mol_store["smi_to_idx"][s]].astype(np.uint8)
            b = lincs_ecfp[lincs_smi_to_idx[s]].astype(np.uint8)
            overlap_checks.append(bool(np.array_equal(a, b)))
    ecfp_match = float(np.mean(overlap_checks)) if overlap_checks else 1.0
    print(f"[stage2-bench] ECFP4 bit-match vs LINCS cache: {ecfp_match:.4f} ({len(overlap_checks)} overlapping test drugs)", flush=True)
    # Note: if minor RDKit version bit mismatch exists on any overlapping drug, reuse LINCS ECFP4 directly for overlapping SMILES
    for i, sm in enumerate(te_obs["canonical_smiles"]):
        s = str(sm)
        if s in lincs_smi_to_idx:
            te_ecfp[i] = lincs_ecfp[lincs_smi_to_idx[s]].astype(np.float64)

    te_x0z = (te_x0.astype(np.float64) - x0_mean[None, :]) / x0_std[None, :]
    te_dz = ((get_ld(te_obs) - d_mean) / d_std)[:, None]
    te_is24 = (te_obs["time_h"].to_numpy(dtype=np.float64) >= 12.0).astype(np.float64)[:, None]
    F_te = np.hstack([te_ecfp, te_x0z, te_dz, te_is24])
    preds["B2_Ridge_LINCS"] = ((F_te - mF_np[None, :]) @ W_b2 + mY_np[None, :]).astype(np.float32)
    print(f"[stage2-bench] B2_Ridge_LINCS (alpha={b2_alpha}) done", flush=True)

    # 3. B3: DLEPS (Original LINCS, zero transfer)
    z_ik_to_idx, z56_np = get_or_build_rptec_dleps_z56(obs, device)
    z56_t = torch.from_numpy(z56_np).to(device)
    m_b3 = DLEPSMLP(in_dim=56, out_dim=978, drop=0.25).to(device)
    m_b3.load_state_dict(torch.load(BENCH_CACHE / "best_dleps_nonkidney.pt", map_location=device, weights_only=True))
    m_b3.eval()
    with torch.no_grad():
        zi = torch.tensor([z_ik_to_idx[str(k)] for k in te_obs["inchikey_14"]], dtype=torch.long, device=device)
        preds["B3_DLEPS"] = m_b3(z56_t[zi]).cpu().numpy().astype(np.float32)
    print("[stage2-bench] B3_DLEPS (Original LINCS) done", flush=True)

    # 4. B4: PRnet (Original LINCS, zero transfer) — verify FCFP4 bit-match first!
    fcfp_list = []
    fcfp_overlap = []
    for sm in te_obs["canonical_smiles"]:
        s = str(sm)
        if s in lincs_smi_to_idx:
            vec = lincs_fcfp[lincs_smi_to_idx[s]].astype(np.float32)
            # Verify RDKit bit match once
            mol = Chem.MolFromSmiles(s)
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024, useFeatures=True)
            rd_vec = np.array(bv, dtype=np.float32)
            fcfp_overlap.append(float(np.mean(vec == rd_vec)))
            fcfp_list.append(vec)
        else:
            mol = Chem.MolFromSmiles(s)
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024, useFeatures=True)
            fcfp_list.append(np.array(bv, dtype=np.float32))
    fcfp_match = float(np.mean(fcfp_overlap)) if fcfp_overlap else 1.0
    print(f"[stage2-bench] PRnet FCFP4 exact bit-match vs LINCS cache: {fcfp_match:.6f}", flush=True)
    assert fcfp_match > 0.999, f"PRnet FCFP4 mismatch: {fcfp_match}"
    te_fcfp_t = torch.from_numpy(np.stack(fcfp_list, axis=0)).to(device)

    m_b4 = PGM(x_dim=978, c_dim=64, n_dim=10, hidden_layer_sizes=[128], z_dimension=64, adaptor_layer_sizes=[128], comb_adapt_dim=1024, dr_rate=0.05).to(device)
    m_b4.load_state_dict(torch.load(EXT_DIR / "PRnet/best_prnet_lincs_clean.pt", map_location=device, weights_only=True))
    m_b4.eval()
    with torch.no_grad():
        ctrl = torch.from_numpy(np.maximum(te_x0, 0.0)).to(device)
        dl = torch.from_numpy(np.log10(np.maximum(te_obs["dose_uM"].to_numpy(dtype=np.float32), 0.0) + 1.0)[:, None]).to(device)
        rec = m_b4(ctrl, te_fcfp_t * dl, torch.zeros((len(te_obs), 10), device=device, dtype=torch.float32))
        preds["B4_PRnet"] = (rec[:, :978] - ctrl).cpu().numpy().astype(np.float32)
    print("[stage2-bench] B4_PRnet (Original LINCS) done", flush=True)

    # 5. B5: UniCure (Original LINCS, ZERO transfer — HPTEC UCE cell embedding as closest human proximal tubule)
    uce_npz = np.load(BENCH_CACHE / "uce_cell_emb_159.npz", allow_pickle=True)
    uce_cids = [str(c) for c in uce_npz["cell_ids"].tolist()]
    hptec_uce_idx = uce_cids.index("HPTEC")
    uce_k5 = torch.from_numpy(uce_npz["emb_k5_1280"][:, hptec_uce_idx, :].astype(np.float32)).to(device)  # (5, 1280)

    m_b5 = UniCure(output_size=978, dropout_rate=0.1).to(device)
    m_b5.load_state_dict(torch.load(EXT_DIR / "UniCure_stage/best_unicure_nonkidney.pt", map_location=device, weights_only=True))
    m_b5.eval()
    with torch.no_grad():
        ik_t = torch.tensor([mol_store["ik_to_idx"][str(k)] for k in te_obs["inchikey_14"]], dtype=torch.long, device=device)
        um = mol_store["unimol"][ik_t]
        ld = torch.log10(torch.clamp(torch.tensor(te_obs["dose_uM"].to_numpy(dtype=np.float32), device=device), min=0.0) + 1.0).unsqueeze(1).repeat(1, 16)
        drug_528 = torch.cat([um, ld], dim=1)
        acc = torch.zeros((len(te_obs), 978), dtype=torch.float32, device=device)
        for k in range(uce_k5.shape[0]):
            cb = uce_k5[k : k + 1].expand(len(te_obs), -1)
            acc += m_b5("pertrub_forward", cb, drug_528)
        preds["B5_UniCure_NoTransfer"] = (acc / float(uce_k5.shape[0])).cpu().numpy().astype(np.float32)
    print("[stage2-bench] B5_UniCure_NoTransfer (Original LINCS, HPTEC UCE) done", flush=True)

    for mk, arr in preds.items():
        assert arr.shape == (len(te_obs), 978) and np.all(np.isfinite(arr)), f"Bad pred for {mk}"
    return preds


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seeds = [42, 43, 44, 45, 46]

    obs = pd.read_parquet(RPTEC_DIR / "rptec_obs.parquet")
    x0_978 = np.load(RPTEC_DIR / "rptec_X0_978.npy").astype(np.float32)
    dx_978 = np.load(RPTEC_DIR / "rptec_dX_978.npy").astype(np.float32)
    mask_978 = np.load(RPTEC_DIR / "measured_mask_978.npy").astype(bool)

    split = build_drug_disjoint_split(obs, seed=2026)
    split_p = RPTEC_DIR / "rptec_train_val_test_split.json"
    split_p.write_text(json.dumps(split, indent=2))
    print("[stage2-bench] Split summary:", json.dumps(split["summary"], indent=2), flush=True)

    tr_idx = np.array(split["train_idx"], dtype=np.int64)
    va_idx = np.array(split["val_idx"], dtype=np.int64)
    te_idx = np.array(split["test_idx"], dtype=np.int64)

    mol_store = load_rptec_mol_store(device)
    ik_idx = np.array([mol_store["ik_to_idx"][str(k)] for k in obs["inchikey_14"]], dtype=np.int64)
    smi_idx = np.array([mol_store["smi_to_idx"][str(s)] for s in obs["canonical_smiles"]], dtype=np.int64)
    dose = obs["dose_uM"].to_numpy(dtype=np.float32)
    time_h = obs["time_h"].to_numpy(dtype=np.float32)

    ckpt_dir = RENCURE_ROOT / "outputs/checkpoints"
    ck_ref = torch.load(ckpt_dir / "stage1_fulllincs_seed42.pt", map_location="cpu", weights_only=False)
    aligned = prepare_aligned_inputs(x0_978, mask_978, ck_ref, device)
    print("[stage2-bench] Alignment:", json.dumps(aligned["align_info"]), flush=True)

    # 1. Stage 1 Full-LINCS (No Transfer, 5-seed ensemble)
    s1_te_list = []
    for s in seeds:
        ck1 = torch.load(ckpt_dir / f"stage1_fulllincs_seed{s}.pt", map_location="cpu", weights_only=False)
        m1 = RenalPerturbNetCore(StageAConfig(**ck1["cfg"]), cell_centroids=ck1["cell_centroids"]).to(device)
        m1.load_state_dict(ck1["state_dict"])
        al_s = prepare_aligned_inputs(x0_978, mask_978, ck1, device)
        s1_te_list.append(predict_model(m1, te_idx, al_s, ik_idx, smi_idx, dose, time_h, mol_store, device))
    pred_s1 = np.mean(np.stack(s1_te_list, axis=0), axis=0).astype(np.float32)

    # 2. RenCure Stage 2 (From-Scratch Ablation, 5-seed — exact same upgraded architecture buffers)
    cb_buf = ck_ref["state_dict"]["coexpr_basis"].cpu().numpy()
    gp_buf = ck_ref["state_dict"]["grn_prior"].cpu().numpy()
    scratch_te_list = []
    for s in seeds:
        set_seed(s)
        cfg = StageAConfig(**ck_ref["cfg"])
        base_r = RenalPerturbNetCore(cfg, cell_centroids=ck_ref["cell_centroids"], coexpr_basis=cb_buf, grn_prior=gp_buf).to(device)
        m_sc, _, _ = train_stage2_with_history(
            base_r, tr_idx, va_idx, aligned, dx_978, mask_978,
            ik_idx, smi_idx, dose, time_h, mol_store, s, device, is_transfer=False,
        )
        scratch_te_list.append(predict_model(m_sc, te_idx, aligned, ik_idx, smi_idx, dose, time_h, mol_store, device))
    pred_scratch = np.mean(np.stack(scratch_te_list, axis=0), axis=0).astype(np.float32)
    print("[stage2-bench] From-Scratch 5-seed ablation done", flush=True)

    # 3. RenCure Stage 2 (Transferred from Stage 1 Full-LINCS, 5-seed — WITH FULL LOSS & R2 HISTORY!)
    tr_te_list = []
    stage2_hist = {}
    for s in seeds:
        ck1 = torch.load(ckpt_dir / f"stage1_fulllincs_seed{s}.pt", map_location="cpu", weights_only=False)
        al_s = prepare_aligned_inputs(x0_978, mask_978, ck1, device)
        base_c = RenalPerturbNetCore(StageAConfig(**ck1["cfg"]), cell_centroids=ck1["cell_centroids"]).to(device)
        base_c.load_state_dict(ck1["state_dict"])
        m_tr, hist, best_ep = train_stage2_with_history(
            base_c, tr_idx, va_idx, al_s, dx_978, mask_978,
            ik_idx, smi_idx, dose, time_h, mol_store, s, device, is_transfer=True,
        )
        p_te = predict_model(m_tr, te_idx, al_s, ik_idx, smi_idx, dose, time_h, mol_store, device)
        tr_te_list.append(p_te)
        bh = hist[best_ep - 1] if best_ep > 0 else hist[0]
        print(
            f"[stage2-bench] seed={s} best_ep={best_ep} tr_loss={bh['train_loss']:.4f} va_loss={bh['val_loss']:.4f} "
            f"tr_r2={bh['train_r2']:.4f} va_r2={bh['val_r2']:.4f} va_r={bh['val_all972_r']:.4f}",
            flush=True,
        )
        stage2_hist[str(s)] = {"best_epoch": best_ep, "history": hist}
        torch.save({
            "cfg": ck1["cfg"],
            "state_dict": m_tr.state_dict(),
            "cell_centroids": ck1["cell_centroids"],
            "x0_mean": ck1["x0_mean"],
            "x0_std": ck1["x0_std"],
            "best_epoch": best_ep,
            "split_summary": split["summary"],
        }, ckpt_dir / f"stage2_holdout_seed{s}.pt")

    pred_stage2 = np.mean(np.stack(tr_te_list, axis=0), axis=0).astype(np.float32)

    # Save Stage 2 training history
    hist_p = RENCURE_ROOT / "outputs/logs/stage2_holdout_training_history.json"
    hist_p.write_text(json.dumps({"split_summary": split["summary"], "seeds": stage2_hist}, indent=2))

    # 4. Evaluate all 5 original LINCS baselines WITHOUT transfer on exact same test set
    all_preds = eval_zero_transfer_baselines(obs, te_idx, aligned["x0_l1_raw_hat"], mol_store, device)
    all_preds["Stage1_NoTransfer"] = pred_s1
    all_preds["Stage2_FromScratch"] = pred_scratch
    all_preds["Stage2_RenCure_Transfer"] = pred_stage2

    # Save predictions for Stage 3 End-to-End 2,070 evaluation
    pred_out = RENCURE_ROOT / "outputs/predictions/stage2_holdout_test_preds.npz"
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_out, test_idx=te_idx, **all_preds)

    # Evaluate across 4 held-out test slices
    te_obs = obs.iloc[te_idx].reset_index(drop=True)
    yt_te = dx_978[te_idx]
    slices = {
        "All_Test": np.arange(len(te_obs)),
        "Active_RC30": np.where((te_obs["qc_replicate_corr_978"] >= 0.30).to_numpy())[0],
        "Active_RC40": np.where((te_obs["qc_replicate_corr_978"] >= 0.40).to_numpy())[0],
        "Novel_Drugs_Test": np.where((~te_obs["in_lincs_flag"].to_numpy(dtype=bool)))[0],
    }
    labels = {
        "B1_Drug_Average": "Drug Average (LINCS, No Transfer)",
        "B2_Ridge_LINCS": "Ridge Regression (LINCS, No Transfer)",
        "B3_DLEPS": "DLEPS (Original, No Transfer)",
        "B4_PRnet": "PRnet (Original, No Transfer)",
        "B5_UniCure_NoTransfer": "UniCure (Original, No Transfer)",
        "Stage1_NoTransfer": "RenCure Stage 1 (No Transfer)",
        "Stage2_FromScratch": "RenCure Stage 2 (From Scratch)",
        "Stage2_RenCure_Transfer": "RenCure Stage 2 (Transferred)",
    }

    rows = []
    for sname, srows in slices.items():
        for mk, ml in labels.items():
            m = compute_full_metrics(yt_te, all_preds[mk], mask_978, mol_store["W_progeny"], srows)
            rows.append({"test_slice": sname, "model_key": mk, "model_label": ml, **m})

    out_df = pd.DataFrame(rows)
    out_csv = RENCURE_ROOT / "outputs/tables/stage2_holdout_benchmark.csv"
    out_df.to_csv(out_csv, index=False)

    print("\n=== STAGE 2 HOLDOUT TEST BENCHMARK (All_Test) ===")
    print(out_df[out_df["test_slice"] == "All_Test"][["model_label", "n", "all972_r", "top100_r", "progeny14_r", "sign_acc", "global_r2"]].to_string(index=False))
    print("\n=== STAGE 2 HOLDOUT TEST BENCHMARK (Active_RC30) ===")
    print(out_df[out_df["test_slice"] == "Active_RC30"][["model_label", "n", "all972_r", "top100_r", "progeny14_r", "sign_acc", "global_r2"]].to_string(index=False))
    print("\n=== STAGE 2 HOLDOUT TEST BENCHMARK (Active_RC40) ===")
    print(out_df[out_df["test_slice"] == "Active_RC40"][["model_label", "n", "all972_r", "top100_r", "progeny14_r", "sign_acc", "global_r2"]].to_string(index=False))
    print("\n=== STAGE 2 HOLDOUT TEST BENCHMARK (Novel_Drugs_Test) ===")
    print(out_df[out_df["test_slice"] == "Novel_Drugs_Test"][["model_label", "n", "all972_r", "top100_r", "progeny14_r", "sign_acc", "global_r2"]].to_string(index=False))
    print(f"\nDone in {time.time() - t0:.1f}s -> {out_csv}")


if __name__ == "__main__":
    main()
