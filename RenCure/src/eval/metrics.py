"""Evaluation metrics matching upstream Step 3 benchmarks plus calibration & dose monotonicity."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.stats import pearsonr, spearmanr

from src.data.features import build_progeny_matrix, compute_ulm_tstats


def _safe_pearson_row(a: np.ndarray, b: np.ndarray) -> float:
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("nan")
    ac = a - a.mean()
    bc = b - b.mean()
    na = np.linalg.norm(ac)
    nb = np.linalg.norm(bc)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(ac, bc) / (na * nb))


def evaluate_978_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    W_progeny: Optional[np.ndarray] = None,
    top_k: int = 100,
) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    assert yt.shape == yp.shape
    if W_progeny is None:
        W_progeny, _ = build_progeny_matrix()

    dp_true = compute_ulm_tstats(yt, W_progeny)
    dp_pred = compute_ulm_tstats(yp, W_progeny)

    p_all, p_top, s_acc, p_prog = [], [], [], []
    for i in range(len(yt)):
        yt_i = yt[i]
        yp_i = yp[i]
        if not (np.all(np.isfinite(yp_i)) and np.std(yp_i) > 1e-12):
            p_all.append(np.nan)
            p_top.append(np.nan)
            s_acc.append(np.nan)
            p_prog.append(np.nan)
            continue
        p_all.append(_safe_pearson_row(yt_i, yp_i))
        top_idx = np.argsort(np.abs(yt_i))[-top_k:]
        yt_t = yt_i[top_idx]
        yp_t = yp_i[top_idx]
        p_top.append(_safe_pearson_row(yt_t, yp_t))
        s_acc.append(float(np.mean(np.sign(yp_t) == np.sign(yt_t))))
        p_prog.append(_safe_pearson_row(dp_true[i], dp_pred[i]))

    return {
        "n_total": int(len(yt)),
        "pearson_all978_mean": float(np.nanmean(p_all)),
        "pearson_all978_median": float(np.nanmedian(p_all)),
        "pearson_top100_deg_mean": float(np.nanmean(p_top)),
        "pearson_top100_deg_median": float(np.nanmedian(p_top)),
        "sign_acc_top100_mean": float(np.nanmean(s_acc)),
        "pearson_progeny14_mean": float(np.nanmean(p_prog)),
    }


def evaluate_gene_subset(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top_k: int = 50,
) -> Dict[str, float]:
    """Evaluate per-sample (all & top-k DEG) and per-gene Pearson-r on any gene subset."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    k = min(top_k, yt.shape[1])

    p_all, p_top, s_acc = [], [], []
    for i in range(len(yt)):
        p_all.append(_safe_pearson_row(yt[i], yp[i]))
        top_idx = np.argsort(np.abs(yt[i]))[-k:]
        p_top.append(_safe_pearson_row(yt[i, top_idx], yp[i, top_idx]))
        s_acc.append(float(np.mean(np.sign(yp[i, top_idx]) == np.sign(yt[i, top_idx]))))

    g_r = [_safe_pearson_row(yt[:, j], yp[:, j]) for j in range(yt.shape[1])]
    return {
        "n_samples": int(yt.shape[0]),
        "n_genes": int(yt.shape[1]),
        "sample_pearson_all_mean": float(np.nanmean(p_all)),
        "sample_pearson_topk_mean": float(np.nanmean(p_top)),
        "sample_sign_acc_topk_mean": float(np.nanmean(s_acc)),
        "gene_pearson_mean": float(np.nanmean(g_r)),
        "gene_pearson_median": float(np.nanmedian(g_r)),
    }


def compute_cross_cell_specificity(pred_hptec: np.ndarray, pred_ha1e: np.ndarray, pred_a549: np.ndarray) -> Dict[str, float]:
    r_hp_ha = [_safe_pearson_row(pred_hptec[i], pred_ha1e[i]) for i in range(len(pred_hptec))]
    r_hp_a5 = [_safe_pearson_row(pred_hptec[i], pred_a549[i]) for i in range(len(pred_hptec))]
    r_ha_a5 = [_safe_pearson_row(pred_ha1e[i], pred_a549[i]) for i in range(len(pred_ha1e))]
    return {
        "r_HPTEC_vs_HA1E": float(np.nanmean(r_hp_ha)),
        "r_HPTEC_vs_A549": float(np.nanmean(r_hp_a5)),
        "r_HA1E_vs_A549": float(np.nanmean(r_ha_a5)),
        "mean_cross_cell_r": float(np.nanmean([np.nanmean(r_hp_ha), np.nanmean(r_hp_a5), np.nanmean(r_ha_a5)])),
    }


def compute_uncertainty_calibration(
    y_true: np.ndarray,
    preds_by_seed: np.ndarray,
) -> Dict[str, float]:
    """preds_by_seed shape: (S, N, G)."""
    mean_pred = preds_by_seed.mean(axis=0)
    std_pred = preds_by_seed.std(axis=0)
    abs_err = np.abs(mean_pred - y_true)

    s_std = std_pred.mean(axis=1)
    s_err = abs_err.mean(axis=1)
    sample_spearman = float(spearmanr(s_std, s_err).statistic)
    sample_pearson = float(pearsonr(s_std, s_err).statistic)

    flat_std = std_pred.ravel()
    flat_err = abs_err.ravel()
    elem_pearson = float(pearsonr(flat_std, flat_err).statistic)

    qs = np.quantile(s_std, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    quintile_err = []
    for i in range(5):
        lo, hi = qs[i], qs[i + 1]
        m = (s_std >= lo) & (s_std <= hi if i == 4 else s_std < hi)
        quintile_err.append(float(s_err[m].mean()) if m.any() else float("nan"))

    return {
        "sample_std_err_spearman": sample_spearman,
        "sample_std_err_pearson": sample_pearson,
        "element_std_err_pearson": elem_pearson,
        "quintile_mae_q1_to_q5": quintile_err,
    }
