#!/usr/bin/env python3
"""
Step 3.7: Evaluate all 5 trained non-kidney LINCS benchmark models on ALL 355 HPTEC samples
(32 drugs across all doses and timepoints), without intersecting with other cell lines.

Computes Pearson r, squared Pearson r^2, coefficient of determination R^2 (on deltaX and X0+deltaX),
Top-100 DEG sign accuracy, and PROGENy-14 correlation, plus side-by-side reference values on
existing A549 / HA1E / HEK293 saved predictions.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import r2_score

BENCH_DIR = Path("/home/dongbiao/RenalPerturbNet/results/benchmark")
sys.path.insert(0, str(BENCH_DIR))
import metrics  # noqa: E402

EXT_DIR = BENCH_DIR / "external"
sys.path.insert(0, str(EXT_DIR / "PRnet"))
sys.path.insert(0, str(EXT_DIR / "UniCure"))
from models.PRnet import PGM  # noqa: E402
from model import UniCure  # noqa: E402

DATA_DIR = metrics.DATA_DIR
SPLITS_DIR = metrics.SPLITS_DIR
CACHE_DIR = BENCH_DIR / "cache"
PRED_DIR = BENCH_DIR / "predictions"
TABLES_DIR = BENCH_DIR / "tables"

MODEL_KEYS = ["B1_Drug_Mean", "B2_Ridge_Linear", "B3_DLEPS", "B4_PRnet", "B5_UniCure"]
MODEL_LABELS = {
    "B1_Drug_Mean": "Drug Average",
    "B2_Ridge_Linear": "Ridge Regression",
    "B3_DLEPS": "DLEPS",
    "B4_PRnet": "PRnet",
    "B5_UniCure": "UniCure",
}


class DLEPSMLP(nn.Module):
    """Exact cell-agnostic 5-layer expression decoder from DLEPS (56 -> 978)."""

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


def compute_extended_metrics(
    y_true_dx: np.ndarray,
    y_pred_dx: np.ndarray,
    x0_l3: np.ndarray,
    W_prog: np.ndarray,
    top_k: int = 100,
) -> pd.DataFrame:
    yt = np.asarray(y_true_dx, dtype=np.float64)
    yp = np.asarray(y_pred_dx, dtype=np.float64)
    x0 = np.asarray(x0_l3, dtype=np.float64)

    base_df = metrics.evaluate_predictions(yt, yp, W_prog, top_k=top_k)

    n = yt.shape[0]
    r2_dx_all = np.full(n, np.nan, dtype=np.float64)
    r2_dx_top = np.full(n, np.nan, dtype=np.float64)
    r2_x1_all = np.full(n, np.nan, dtype=np.float64)
    r2_x1_top = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        yt_i = yt[i]
        yp_i = yp[i]
        x0_i = x0[i]
        if not (np.all(np.isfinite(yt_i)) and np.all(np.isfinite(yp_i)) and np.all(np.isfinite(x0_i))):
            continue
        top_idx = np.argsort(np.abs(yt_i))[-top_k:]
        x1_t = x0_i + yt_i
        x1_p = x0_i + yp_i

        r2_dx_all[i] = r2_score(yt_i, yp_i)
        r2_dx_top[i] = r2_score(yt_i[top_idx], yp_i[top_idx])
        r2_x1_all[i] = r2_score(x1_t, x1_p)
        r2_x1_top[i] = r2_score(x1_t[top_idx], x1_p[top_idx])

    base_df["pearson_r2_top100"] = base_df["pearson_top100_deg"] ** 2
    base_df["pearson_r2_all978"] = base_df["pearson_all978"] ** 2
    base_df["r2_delta_top100"] = r2_dx_top
    base_df["r2_delta_all978"] = r2_dx_all
    base_df["r2_expr_top100"] = r2_x1_top
    base_df["r2_expr_all978"] = r2_x1_all
    return base_df


def summarize_subset(df: pd.DataFrame, model_key: str, cohort: str) -> dict:
    metric_cols = [
        "pearson_top100_deg",
        "pearson_all978",
        "pearson_r2_top100",
        "pearson_r2_all978",
        "r2_delta_top100",
        "r2_delta_all978",
        "r2_expr_top100",
        "r2_expr_all978",
        "sign_acc_top100",
        "pearson_progeny14",
    ]
    rec = {
        "model": model_key,
        "model_label": MODEL_LABELS[model_key],
        "cohort": cohort,
        "n_samples": int(len(df)),
        "n_valid": int(df["valid"].sum()),
    }
    for m in metric_cols:
        vals = df[m].dropna()
        rec[f"{m}_mean"] = float(vals.mean()) if len(vals) else float("nan")
        rec[f"{m}_median"] = float(vals.median()) if len(vals) else float("nan")
    return rec


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[07] Evaluating all 5 models on ALL 355 HPTEC samples using {device}", flush=True)

    # Load HPTEC samples
    kid_obs = pd.read_parquet(DATA_DIR / "lincs_kidney_obs.parquet").reset_index(drop=True)
    kid_x0 = np.load(DATA_DIR / "lincs_kidney_X0_l3_978.npy", mmap_mode="r")
    kid_dx = np.load(DATA_DIR / "lincs_kidney_deltaX_978.npy", mmap_mode="r")

    hptec_mask = (kid_obs["cell_id"].astype(str) == "HPTEC").to_numpy()
    hptec_idx = np.where(hptec_mask)[0]
    hptec_obs = kid_obs.iloc[hptec_idx].reset_index(drop=True)
    hptec_x0 = np.asarray(kid_x0[hptec_idx, :978], dtype=np.float32)
    hptec_dx = np.asarray(kid_dx[hptec_idx, :978], dtype=np.float32)
    assert len(hptec_obs) > 0, f"Expected non-empty HPTEC rows, got {len(hptec_obs)}"

    # Load non-kidney training data (for B1, B2, and seen-drug mask)
    nk_obs = pd.read_parquet(
        DATA_DIR / "lincs_nonkidney_obs.parquet",
        columns=["cell_id", "inchikey_14", "canonical_smiles", "dose_uM", "time_h"],
    )
    splits = np.load(SPLITS_DIR / "nonkidney_split_indices.npz")
    train_idx = splits["train_idx"]
    nk_x0 = np.load(DATA_DIR / "lincs_nonkidney_X0_l3_978.npy", mmap_mode="r")
    nk_dx = np.load(DATA_DIR / "lincs_nonkidney_deltaX_978.npy", mmap_mode="r")

    train_iks = set(nk_obs.iloc[train_idx]["inchikey_14"].astype(str))
    seen_mask = hptec_obs["inchikey_14"].astype(str).isin(train_iks).to_numpy()
    unseen_mask = ~seen_mask
    cond_10_24_mask = (
        np.isclose(hptec_obs["dose_uM"].to_numpy(dtype=np.float64), 10.0, atol=0.5)
        & (hptec_obs["time_h"].to_numpy(dtype=np.float64) == 24.0)
    )
    print(
        f"[07] HPTEC subsets: all={len(hptec_obs)}, seen_drugs={int(seen_mask.sum())} "
        f"({hptec_obs.loc[seen_mask, 'inchikey_14'].nunique()} drugs), "
        f"unseen_drugs={int(unseen_mask.sum())} ({hptec_obs.loc[unseen_mask, 'inchikey_14'].nunique()} drugs), "
        f"10uM_24h={int(cond_10_24_mask.sum())}",
        flush=True,
    )

    # Load reference cancer_test (A549) for exact fidelity verification against saved predictions
    can_meta = pd.read_parquet(SPLITS_DIR / "cancer_test.parquet")
    can_data = np.load(SPLITS_DIR / "cancer_data.npz")
    imm_meta = pd.read_parquet(SPLITS_DIR / "kidney_immort_test.parquet")
    imm_data = np.load(SPLITS_DIR / "kidney_immort_data.npz")
    pri_meta = pd.read_parquet(SPLITS_DIR / "kidney_primary_test.parquet")
    pri_data = np.load(SPLITS_DIR / "kidney_primary_data.npz")

    # Shared caches
    fp_cache = np.load(CACHE_DIR / "fingerprints_cache.npz", allow_pickle=True)
    ecfp_mat = fp_cache["ecfp4"]
    fcfp4_t = torch.from_numpy(fp_cache["fcfp4"]).to(device=device, dtype=torch.float32)
    smi_to_idx = {str(s): i for i, s in enumerate(fp_cache["smiles"].tolist())}

    z_npz = np.load(CACHE_DIR / "dleps_z56_by_ik14.npz", allow_pickle=True)
    z_ik_to_idx = {str(x): i for i, x in enumerate(z_npz["inchikey_14"].tolist())}
    z56_t = torch.from_numpy(z_npz["z_56"]).to(device=device, dtype=torch.float32)

    um_npz = np.load(CACHE_DIR / "unimol_512_by_ik14.npz", allow_pickle=True)
    um_ik_to_idx = {str(x): i for i, x in enumerate(um_npz["inchikey_14"].tolist())}
    unimol_t = torch.from_numpy(um_npz["emb_512"]).to(device=device, dtype=torch.float32)

    uce_npz = np.load(CACHE_DIR / "uce_cell_emb_159.npz", allow_pickle=True)
    uce_cell_to_idx = {str(c): i for i, c in enumerate(uce_npz["cell_ids"].tolist())}
    uce_k5_t = torch.from_numpy(uce_npz["emb_k5_1280"]).to(device=device, dtype=torch.float32)

    W_prog, _ = metrics.load_progeny_matrix()

    hptec_preds: dict[str, np.ndarray] = {}
    ref_files = {
        "B1_Drug_Mean": "b1_drug_mean.npz",
        "B2_Ridge_Linear": "b2_ridge_linear.npz",
        "B3_DLEPS": "b3_dleps.npz",
        "B4_PRnet": "b4_prnet.npz",
        "B5_UniCure": "b5_unicure.npz",
    }

    # --- B1: Drug Mean ---
    train_ik_arr = nk_obs.iloc[train_idx]["inchikey_14"].astype(str).to_numpy()
    uniq_iks, inv_idx = np.unique(train_ik_arr, return_inverse=True)
    sum_mat = np.zeros((len(uniq_iks), 978), dtype=np.float64)
    counts = np.zeros((len(uniq_iks),), dtype=np.int64)
    global_sum = np.zeros((978,), dtype=np.float64)
    for s in range(0, len(train_idx), 20000):
        e = min(s + 20000, len(train_idx))
        blk = np.asarray(nk_dx[train_idx[s:e], :978], dtype=np.float64)
        np.add.at(sum_mat, inv_idx[s:e], blk)
        np.add.at(counts, inv_idx[s:e], 1)
        global_sum += blk.sum(axis=0)
    drug_means = (sum_mat / counts[:, None]).astype(np.float32)
    global_mean = (global_sum / len(train_idx)).astype(np.float32)
    ik_to_mean = {ik: drug_means[i] for i, ik in enumerate(uniq_iks)}

    def pred_b1(ik_series):
        return np.stack([ik_to_mean.get(str(ik), global_mean) for ik in ik_series], axis=0).astype(np.float32)

    b1_can = pred_b1(can_meta["inchikey_14"])
    b1_saved = np.load(PRED_DIR / ref_files["B1_Drug_Mean"])["cancer_pred"]
    b1_diff = float(np.max(np.abs(b1_can - b1_saved)))
    assert b1_diff < 1e-3, f"B1 fidelity mismatch: {b1_diff}"
    hptec_preds["B1_Drug_Mean"] = pred_b1(hptec_obs["inchikey_14"])
    print(f"[07] B1_Drug_Mean fidelity max_abs_diff={b1_diff:.2e}", flush=True)

    # --- B2: Ridge Linear ---
    def get_ld_b2(df: pd.DataFrame) -> np.ndarray:
        return np.log10(np.maximum(df["dose_uM"].to_numpy(dtype=np.float64), 1e-6))

    nk_ld = get_ld_b2(nk_obs)
    dose_mean = float(nk_ld[train_idx].mean())
    dose_std = float(max(nk_ld[train_idx].std(), 1e-6))
    x0_mean = np.zeros(978, dtype=np.float64)
    x0_sq = np.zeros(978, dtype=np.float64)
    for s in range(0, len(train_idx), 20000):
        blk = np.asarray(nk_x0[train_idx[s:s + 20000], :978], dtype=np.float64)
        x0_mean += blk.sum(axis=0)
        x0_sq += (blk ** 2).sum(axis=0)
    x0_mean /= len(train_idx)
    x0_std = np.maximum(np.sqrt(np.maximum(x0_sq / len(train_idx) - x0_mean ** 2, 1e-8)), 1e-4)

    def build_b2_feat(smiles_series, x0_978, ld_arr, time_arr) -> np.ndarray:
        fp_idx = np.array([smi_to_idx[str(s)] for s in smiles_series], dtype=np.int64)
        fp = ecfp_mat[fp_idx].astype(np.float64)
        x0_z = (np.asarray(x0_978, dtype=np.float64) - x0_mean[None, :]) / x0_std[None, :]
        d_z = ((ld_arr - dose_mean) / dose_std)[:, None]
        is_24 = (np.asarray(time_arr, dtype=np.float64) >= 12.0).astype(np.float64)[:, None]
        return np.hstack([fp, x0_z, d_z, is_24])

    F_DIM = 2048 + 978 + 2
    G = torch.zeros((F_DIM, F_DIM), dtype=torch.float64, device=device)
    B = torch.zeros((F_DIM, 978), dtype=torch.float64, device=device)
    sum_F = torch.zeros((F_DIM,), dtype=torch.float64, device=device)
    sum_Y = torch.zeros((978,), dtype=torch.float64, device=device)
    for s in range(0, len(train_idx), 20000):
        rows = train_idx[s:s + 20000]
        F_np = build_b2_feat(nk_obs.iloc[rows]["canonical_smiles"], nk_x0[rows], nk_ld[rows], nk_obs.iloc[rows]["time_h"])
        Y_np = np.asarray(nk_dx[rows, :978], dtype=np.float64)
        Ft = torch.from_numpy(F_np).to(device)
        Yt = torch.from_numpy(Y_np).to(device)
        G.addmm_(Ft.T, Ft)
        B.addmm_(Ft.T, Yt)
        sum_F.add_(Ft.sum(dim=0))
        sum_Y.add_(Yt.sum(dim=0))
    n_tr = len(train_idx)
    mean_F = sum_F / n_tr
    mean_Y = sum_Y / n_tr
    Gc = G - n_tr * torch.outer(mean_F, mean_F)
    Bc = B - n_tr * torch.outer(mean_F, mean_Y)
    b2_alpha = float(json.load(open(TABLES_DIR / "b2_metrics.json"))["best_alpha"])
    eye = torch.eye(F_DIM, dtype=torch.float64, device=device)
    W_b2 = torch.linalg.solve(Gc + b2_alpha * eye, Bc).cpu().numpy()
    mean_F_np, mean_Y_np = mean_F.cpu().numpy(), mean_Y.cpu().numpy()
    del G, B, Gc, Bc, eye

    def pred_b2(df, x0_mat):
        F_np = build_b2_feat(df["canonical_smiles"], x0_mat, get_ld_b2(df), df["time_h"])
        return ((F_np - mean_F_np[None, :]) @ W_b2 + mean_Y_np[None, :]).astype(np.float32)

    b2_can = pred_b2(can_meta, can_data["X0_l3_978"])
    b2_saved = np.load(PRED_DIR / ref_files["B2_Ridge_Linear"])["cancer_pred"]
    b2_diff = float(np.max(np.abs(b2_can - b2_saved)))
    assert b2_diff < 1e-3, f"B2 fidelity mismatch: {b2_diff}"
    hptec_preds["B2_Ridge_Linear"] = pred_b2(hptec_obs, hptec_x0)
    print(f"[07] B2_Ridge_Linear (alpha={b2_alpha}) fidelity max_abs_diff={b2_diff:.2e}", flush=True)

    # --- B3: DLEPS ---
    m_b3 = DLEPSMLP(in_dim=56, out_dim=978, drop=0.25).to(device)
    m_b3.load_state_dict(torch.load(CACHE_DIR / "best_dleps_nonkidney.pt", map_location=device, weights_only=True))
    m_b3.eval()

    @torch.no_grad()
    def pred_b3(ik_series):
        d_idx = torch.tensor([z_ik_to_idx[str(ik)] for ik in ik_series], dtype=torch.long, device=device)
        return m_b3(z56_t[d_idx]).cpu().numpy().astype(np.float32)

    b3_can = pred_b3(can_meta["inchikey_14"])
    b3_saved = np.load(PRED_DIR / ref_files["B3_DLEPS"])["cancer_pred"]
    b3_diff = float(np.max(np.abs(b3_can - b3_saved)))
    assert b3_diff < 1e-3, f"B3 fidelity mismatch: {b3_diff}"
    hptec_preds["B3_DLEPS"] = pred_b3(hptec_obs["inchikey_14"])
    print(f"[07] B3_DLEPS fidelity max_abs_diff={b3_diff:.2e}", flush=True)

    # --- B4: PRnet ---
    m_b4 = PGM(
        x_dim=978,
        c_dim=64,
        n_dim=10,
        hidden_layer_sizes=[128],
        z_dimension=64,
        adaptor_layer_sizes=[128],
        comb_adapt_dim=1024,
        dr_rate=0.05,
    ).to(device)
    m_b4.load_state_dict(torch.load(EXT_DIR / "PRnet/best_prnet_lincs_clean.pt", map_location=device, weights_only=True))
    m_b4.eval()

    @torch.no_grad()
    def pred_b4(df, x0_mat):
        ctrl = torch.from_numpy(np.maximum(x0_mat, 0.0)).to(device=device, dtype=torch.float32)
        si = torch.tensor([smi_to_idx[str(s)] for s in df["canonical_smiles"]], dtype=torch.long, device=device)
        dl = torch.from_numpy(np.log10(np.maximum(df["dose_uM"].to_numpy(dtype=np.float32), 0.0) + 1.0)[:, None]).to(device=device)
        c = fcfp4_t[si] * dl
        noise = torch.zeros((len(df), 10), device=device, dtype=torch.float32)
        rec = m_b4(ctrl, c, noise)
        return (rec[:, :978] - ctrl).cpu().numpy().astype(np.float32)

    b4_can = pred_b4(can_meta, can_data["X0_l3_978"])
    b4_saved = np.load(PRED_DIR / ref_files["B4_PRnet"])["cancer_pred"]
    b4_diff = float(np.max(np.abs(b4_can - b4_saved)))
    assert b4_diff < 5e-2, f"B4 fidelity mismatch: {b4_diff}"
    hptec_preds["B4_PRnet"] = pred_b4(hptec_obs, hptec_x0)
    print(f"[07] B4_PRnet fidelity max_abs_diff={b4_diff:.2e}", flush=True)

    # --- B5: UniCure ---
    m_b5 = UniCure(output_size=978, dropout_rate=0.1).to(device)
    m_b5.load_state_dict(torch.load(EXT_DIR / "UniCure_stage/best_unicure_nonkidney.pt", map_location=device, weights_only=True))
    m_b5.eval()

    @torch.no_grad()
    def pred_b5(df):
        c_idx = torch.tensor([uce_cell_to_idx[str(c)] for c in df["cell_id"]], dtype=torch.long, device=device)
        d_idx = torch.tensor([um_ik_to_idx[str(ik)] for ik in df["inchikey_14"]], dtype=torch.long, device=device)
        um = unimol_t[d_idx]
        ld = torch.log10(torch.clamp(torch.tensor(df["dose_uM"].to_numpy(dtype=np.float32), device=device), min=0.0) + 1.0).unsqueeze(1).repeat(1, 16)
        drug_528 = torch.cat([um, ld], dim=1)
        K = uce_k5_t.shape[0]
        pred_acc = torch.zeros((len(df), 978), dtype=torch.float32, device=device)
        for k in range(K):
            pred_acc += m_b5("pertrub_forward", uce_k5_t[k, c_idx], drug_528)
        return (pred_acc / float(K)).cpu().numpy().astype(np.float32)

    b5_can = pred_b5(can_meta)
    b5_saved = np.load(PRED_DIR / ref_files["B5_UniCure"])["cancer_pred"]
    b5_diff = float(np.max(np.abs(b5_can - b5_saved)))
    assert b5_diff < 1e-3, f"B5 fidelity mismatch: {b5_diff}"
    hptec_preds["B5_UniCure"] = pred_b5(hptec_obs)
    print(f"[07] B5_UniCure fidelity max_abs_diff={b5_diff:.2e}", flush=True)

    # Save HPTEC predictions
    np.savez_compressed(
        PRED_DIR / "hptec_all355_preds.npz",
        inchikey_14=hptec_obs["inchikey_14"].astype(str).to_numpy(),
        dose_uM=hptec_obs["dose_uM"].to_numpy(dtype=np.float32),
        time_h=hptec_obs["time_h"].to_numpy(dtype=np.float32),
        seen_in_train=seen_mask,
        **hptec_preds,
    )

    # Evaluate HPTEC subsets + reference cohorts
    summary_rows = []
    per_sample_detail = {}

    for mk in MODEL_KEYS:
        hp_pred = hptec_preds[mk]
        assert np.all(np.isfinite(hp_pred)), f"Non-finite HPTEC predictions for {mk}"
        df_hp = compute_extended_metrics(hptec_dx, hp_pred, hptec_x0, W_prog)
        summary_rows.append(summarize_subset(df_hp, mk, "HPTEC_all355"))
        summary_rows.append(summarize_subset(df_hp.loc[seen_mask], mk, "HPTEC_seen333"))
        summary_rows.append(summarize_subset(df_hp.loc[unseen_mask], mk, "HPTEC_unseen22"))
        summary_rows.append(summarize_subset(df_hp.loc[cond_10_24_mask], mk, "HPTEC_10uM_24h_31"))
        per_sample_detail[mk] = {
            "n_valid": int(df_hp["valid"].sum()),
            "seen_drugs_mean_r_top100": float(df_hp.loc[seen_mask, "pearson_top100_deg"].mean()),
            "unseen_drugs_mean_r_top100": float(df_hp.loc[unseen_mask, "pearson_top100_deg"].mean()),
        }

        npz_ref = np.load(PRED_DIR / ref_files[mk])
        for cohort_name, dat, pred_key in [
            ("A549_200", can_data, "cancer_pred"),
            ("HA1E_200", imm_data, "immort_pred"),
            ("HEK293_200", pri_data, "primary_pred"),
        ]:
            df_ref = compute_extended_metrics(dat["deltaX_978"], npz_ref[pred_key], dat["X0_l3_978"], W_prog)
            summary_rows.append(summarize_subset(df_ref, mk, cohort_name))

    out_df = pd.DataFrame(summary_rows)
    csv_path = TABLES_DIR / "lincs_hptec_all355_eval.csv"
    out_df.to_csv(csv_path, index=False)

    json_payload = {
        "elapsed_sec": round(time.time() - t0, 2),
        "hptec_total_samples": int(len(hptec_obs)),
        "hptec_unique_drugs": int(hptec_obs["inchikey_14"].nunique()),
        "hptec_seen_in_train_samples": int(seen_mask.sum()),
        "hptec_unseen_in_train_samples": int(unseen_mask.sum()),
        "hptec_10uM_24h_samples": int(cond_10_24_mask.sum()),
        "fidelity_max_abs_diff_vs_cancer_pred": {
            "B1_Drug_Mean": b1_diff,
            "B2_Ridge_Linear": b2_diff,
            "B3_DLEPS": b3_diff,
            "B4_PRnet": b4_diff,
            "B5_UniCure": b5_diff,
        },
        "per_model_breakdown": per_sample_detail,
        "summary_table": summary_rows,
    }
    json_path = TABLES_DIR / "hptec_all355_metrics.json"
    metrics.save_json(json_payload, json_path)

    print("\n=== HPTEC ALL 355 SAMPLES (MEAN) ===")
    hp_sub = out_df[out_df["cohort"] == "HPTEC_all355"][[
        "model_label", "n_samples",
        "pearson_top100_deg_mean", "pearson_r2_top100_mean", "r2_delta_top100_mean",
        "pearson_all978_mean", "pearson_r2_all978_mean", "r2_delta_all978_mean",
        "r2_expr_all978_mean", "sign_acc_top100_mean", "pearson_progeny14_mean",
    ]]
    print(hp_sub.to_string(index=False))

    print("\n=== COHORT COMPARISON: pearson_top100_deg_mean / pearson_r2_top100_mean / r2_delta_top100_mean / r2_expr_all978_mean ===")
    comp = out_df[out_df["cohort"].isin(["A549_200", "HA1E_200", "HEK293_200", "HPTEC_all355", "HPTEC_10uM_24h_31"])][[
        "model_label", "cohort", "n_samples",
        "pearson_top100_deg_mean", "pearson_r2_top100_mean", "r2_delta_top100_mean",
        "pearson_all978_mean", "r2_delta_all978_mean", "r2_expr_all978_mean",
    ]]
    print(comp.to_string(index=False))
    print(f"\n[07] Saved {csv_path}, {json_path}, and {PRED_DIR / 'hptec_all355_preds.npz'} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
