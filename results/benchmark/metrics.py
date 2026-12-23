#!/usr/bin/env python3
"""Unified evaluation metrics for pure-LINCS Step 3 benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/dongbiao/RenalPerturbNet")
DATA_DIR = REPO_ROOT / "data/processed/lincs_clean"
ALIGNED_DIR = DATA_DIR
SPLITS_DIR = REPO_ROOT / "data/splits"
BENCH_DIR = REPO_ROOT / "results/benchmark"

LANDMARK_DIM = 978
CORE_DIM = 2113
TOP_K_DEG = 100


def load_core_gene_space() -> pd.DataFrame:
    df = pd.read_parquet(DATA_DIR / "core_gene_space.parquet")
    assert len(df) == CORE_DIM, f"Expected {CORE_DIM} genes, got {len(df)}"
    assert df.iloc[:LANDMARK_DIM]["is_l1000_landmark"].all(), "Cols 0..977 must all be L1000 landmarks"
    assert (~df.iloc[LANDMARK_DIM:]["is_l1000_landmark"]).all(), "Cols 978..2112 must be non-landmark renal genes"
    return df


def load_progeny_matrix(core_df: Optional[pd.DataFrame] = None) -> Tuple[np.ndarray, List[str]]:
    if core_df is None:
        core_df = load_core_gene_space()
    landmark_genes = core_df.iloc[:LANDMARK_DIM]["gene_symbol"].tolist()
    gene_to_idx = {g: i for i, g in enumerate(landmark_genes)}

    prog_df = pd.read_parquet(DATA_DIR / "decoupler_progeny.parquet")
    pathways = sorted(prog_df["source"].unique().tolist())
    p_to_idx = {p: j for j, p in enumerate(pathways)}

    W = np.zeros((LANDMARK_DIM, len(pathways)), dtype=np.float64)
    for _, row in prog_df.iterrows():
        gi = gene_to_idx.get(row["target"])
        pj = p_to_idx.get(row["source"])
        if gi is not None and pj is not None:
            W[gi, pj] = float(row["weight"])
    return W, pathways


def compute_progeny_ulm(delta_x_978: np.ndarray, W_progeny: np.ndarray) -> np.ndarray:
    X = np.asarray(delta_x_978, dtype=np.float64)
    W = np.asarray(W_progeny, dtype=np.float64)
    G = X.shape[1]
    assert G == W.shape[0], f"Shape mismatch: X has {G} genes, W has {W.shape[0]}"

    out = np.full((X.shape[0], W.shape[1]), np.nan, dtype=np.float64)
    valid = np.all(np.isfinite(X), axis=1) & (np.std(X, axis=1) > 1e-12)
    if not np.any(valid):
        return out

    Xv = X[valid]
    Xc = Xv - Xv.mean(axis=1, keepdims=True)
    X_norm = np.linalg.norm(Xc, axis=1, keepdims=True)

    Wc = W - W.mean(axis=0, keepdims=True)
    W_norm = np.linalg.norm(Wc, axis=0, keepdims=True)

    denom = X_norm @ np.maximum(W_norm, 1e-12)
    r = (Xc @ Wc) / np.maximum(denom, 1e-12)
    r = np.clip(r, -0.999999, 0.999999)
    t_stats = r * np.sqrt((G - 2.0) / np.maximum(1.0 - r ** 2, 1e-12))
    out[valid] = t_stats
    return out


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("nan")
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    na = np.linalg.norm(ac)
    nb = np.linalg.norm(bc)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(ac, bc) / (na * nb))


def evaluate_predictions(
    y_true_978: np.ndarray,
    y_pred_978: np.ndarray,
    W_progeny: Optional[np.ndarray] = None,
    meta_df: Optional[pd.DataFrame] = None,
    top_k: int = TOP_K_DEG,
) -> pd.DataFrame:
    yt = np.asarray(y_true_978, dtype=np.float64)
    yp = np.asarray(y_pred_978, dtype=np.float64)
    assert yt.shape == yp.shape and yt.shape[1] == LANDMARK_DIM, f"Shape mismatch: {yt.shape} vs {yp.shape}"

    if W_progeny is None:
        W_progeny, _ = load_progeny_matrix()

    dp_true = compute_progeny_ulm(yt, W_progeny)
    dp_pred = compute_progeny_ulm(yp, W_progeny)

    rows = []
    for i in range(yt.shape[0]):
        yt_i = yt[i]
        yp_i = yp[i]
        valid = bool(np.all(np.isfinite(yp_i)) and np.all(np.isfinite(yt_i)) and np.std(yp_i) > 1e-12)
        if not valid:
            rows.append({
                "valid": False,
                "pearson_all978": np.nan,
                "pearson_top100_deg": np.nan,
                "sign_acc_top100": np.nan,
                "pearson_progeny14": np.nan,
            })
            continue

        p_all = _safe_pearson(yt_i, yp_i)
        top_idx = np.argsort(np.abs(yt_i))[-top_k:]
        yt_top = yt_i[top_idx]
        yp_top = yp_i[top_idx]
        p_top = _safe_pearson(yt_top, yp_top)
        sign_acc = float(np.mean(np.sign(yp_top) == np.sign(yt_top)))
        p_prog = _safe_pearson(dp_true[i], dp_pred[i])
        rows.append({
            "valid": True,
            "pearson_all978": p_all,
            "pearson_top100_deg": p_top,
            "sign_acc_top100": sign_acc,
            "pearson_progeny14": p_prog,
        })

    res = pd.DataFrame(rows)
    if meta_df is not None:
        meta_reset = meta_df.reset_index(drop=True)
        for col in meta_reset.columns:
            if col not in res.columns:
                res[col] = meta_reset[col]
    return res


def summarize_metrics_df(df: pd.DataFrame, group_cols: Optional[List[str]] = None) -> pd.DataFrame:
    metric_cols = ["pearson_all978", "pearson_top100_deg", "sign_acc_top100", "pearson_progeny14"]
    if not group_cols:
        sub = df
        rec = {"group": "overall", "n_total": int(len(sub)), "n_valid": int(sub["valid"].sum())}
        for m in metric_cols:
            vals = sub[m].dropna()
            rec[f"{m}_mean"] = float(vals.mean()) if len(vals) else float("nan")
            rec[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
            rec[f"{m}_median"] = float(vals.median()) if len(vals) else float("nan")
        return pd.DataFrame([rec])

    records = []
    for keys, sub in df.groupby(group_cols, dropna=False, sort=False):
        rec = {}
        if len(group_cols) == 1:
            rec[group_cols[0]] = keys
        else:
            for k, v in zip(group_cols, keys):
                rec[k] = v
        rec["n_total"] = int(len(sub))
        rec["n_valid"] = int(sub["valid"].sum())
        for m in metric_cols:
            vals = sub[m].dropna()
            rec[f"{m}_mean"] = float(vals.mean()) if len(vals) else float("nan")
            rec[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
            rec[f"{m}_median"] = float(vals.median()) if len(vals) else float("nan")
        records.append(rec)
    return pd.DataFrame(records)


def compute_cell_specificity(preds_by_cell: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Compute mean cross-cell Pearson-r across compounds for (HPTEC, HA1E, A549)."""
    cells = list(preds_by_cell.keys())
    pair_stats: Dict[str, float] = {}
    pair_means = []
    for i in range(len(cells)):
        for j in range(i + 1, len(cells)):
            ca, cb = cells[i], cells[j]
            A, B = np.asarray(preds_by_cell[ca], dtype=np.float64), np.asarray(preds_by_cell[cb], dtype=np.float64)
            assert A.shape == B.shape
            rs = [v for v in (_safe_pearson(A[r], B[r]) for r in range(A.shape[0])) if np.isfinite(v)]
            key = f"r_{ca}_vs_{cb}"
            pair_stats[key] = float(np.mean(rs)) if rs else float("nan")
            pair_stats[f"n_{ca}_vs_{cb}"] = int(len(rs))
            if rs:
                pair_means.append(pair_stats[key])
    pair_stats["mean_cross_cell_r"] = float(np.mean(pair_means)) if pair_means else float("nan")
    return pair_stats


def compute_gene_coverage(model_gene_symbols: Iterable[str], core_df: Optional[pd.DataFrame] = None) -> Dict[str, object]:
    if core_df is None:
        core_df = load_core_gene_space()
    mset = {str(g).strip().upper() for g in model_gene_symbols}

    lm_df = core_df[core_df["is_l1000_landmark"]]
    kid_df = core_df[core_df["is_kpmp_marker"] | core_df["is_renal_panel"]]
    unm_df = core_df[~core_df["is_l1000_landmark"]]

    lm_cov = sum(1 for g in lm_df["gene_symbol"] if g.upper() in mset)
    kid_cov = sum(1 for g in kid_df["gene_symbol"] if g.upper() in mset)
    unm_cov = sum(1 for g in unm_df["gene_symbol"] if g.upper() in mset)

    return {
        "n_core_total": len(core_df),
        "n_landmark_total": len(lm_df),
        "n_landmark_covered": lm_cov,
        "pct_landmark_covered": round(100.0 * lm_cov / len(lm_df), 2),
        "n_kidney_genes_total": len(kid_df),
        "n_kidney_genes_covered": kid_cov,
        "pct_kidney_genes_covered": round(100.0 * kid_cov / len(kid_df), 2),
        "n_unmeasured_kidney_total": len(unm_df),
        "n_unmeasured_kidney_covered": unm_cov,
        "pct_unmeasured_kidney_covered": round(100.0 * unm_cov / len(unm_df), 2),
    }


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
