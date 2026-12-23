#!/usr/bin/env python3
"""
Run Stage A single-seed (seed=42) controlled ablations on Exam 1 (A549, HA1E, HEK293, HPTEC)
and record All-978 r, Top-100 DEG r, and 50-drug cross-cell specificity.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT_DIR = Path("/home/dongbiao/RenalPerturbNet")
RENCURE_ROOT = ROOT_DIR / "RenCure"
EVAL_DIR = ROOT_DIR / "results/rencure_evaluation"
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model import StageAConfig
from scripts.train_stage_a import check_panel_specificity
from src.data.dataset import MolFeatureStore, build_split_tensors, compute_x0_norm_stats, standardize_x0
from src.data.features import LINCS_DIR, RENCURE_CACHE_DIR, RENCURE_SPLITS_DIR, UPSTREAM_CACHE_DIR, UPSTREAM_SPLITS_DIR, build_progeny_matrix
from src.eval.metrics import compute_cross_cell_specificity, evaluate_978_predictions
from src.models.stage_a_trainer import predict_split, train_step_a1, train_step_a2

VARIANT_SPECS = {
    "no_gtex": ("w/o GTEx Normal-Tissue Encoder", "both", None, False),
    "no_x0": ("w/o Basal Expression (X0)", "p0_only", None, True),
    "no_p0": ("w/o Pathway Context (P0)", "x0_only", None, True),
    "no_ecfp4": ("w/o ECFP4 Fingerprint", "both", "ecfp4", True),
    "no_unimol": ("w/o Uni-Mol Embedding", "both", "unimol", True),
}


def check_spec(model, store, device, x0_mean, x0_std, use_gtex: bool) -> dict:
    if use_gtex:
        return check_panel_specificity(model, store, device, x0_mean, x0_std)
    panel_df = pd.read_parquet(UPSTREAM_CACHE_DIR / "cell_specificity_panel.parquet")
    panel_npz = np.load(UPSTREAM_CACHE_DIR / "cell_specificity_panel.npz", allow_pickle=True)
    p0_npz = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
    cnames = panel_npz["cell_names"].astype(str).tolist()
    x0_cells = standardize_x0(panel_npz["basal_X0_l3_978"].astype(np.float32), x0_mean, x0_std)
    p0_cells = p0_npz["panel_p0"].astype(np.float32)
    ik_idx = np.array([store.ik_to_idx[str(x)] for x in panel_df["inchikey_14"]], dtype=np.int64)
    smi_idx = np.array([store.smi_to_idx[str(x)] for x in panel_df["canonical_smiles"]], dtype=np.int64)
    dose = panel_df["dose_uM"].to_numpy(dtype=np.float32)
    time_h = panel_df["time_h"].to_numpy(dtype=np.float32)
    preds = {}
    for ci, cn in enumerate(cnames):
        p, _ = predict_split(
            model, np.repeat(x0_cells[ci:ci+1], len(panel_df), axis=0),
            np.repeat(p0_cells[ci:ci+1], len(panel_df), axis=0),
            ik_idx, smi_idx, dose, time_h, store, device, h_gtex=None,
        )
        preds[cn] = p
    return compute_cross_cell_specificity(preds["HPTEC"], preds["HA1E"], preds["A549"])


def run_one_ablation(
    key: str,
    ycfg: dict,
    nk_obs: pd.DataFrame,
    k_obs: pd.DataFrame,
    nk_x0: np.ndarray,
    nk_dx: np.ndarray,
    k_x0: np.ndarray,
    k_dx: np.ndarray,
    nk_p0: np.ndarray,
    k_p0: np.ndarray,
    nk_hg: np.ndarray,
    k_hg: np.ndarray,
    sp: dict,
    W_prog: np.ndarray,
    p0_npz: dict,
    hg_npz: dict,
    device: torch.device,
) -> dict:
    variant_name, cell_mode, zero_field, use_gtex = VARIANT_SPECS[key]
    t0 = time.time()
    seed = 42
    store = MolFeatureStore(device)
    if zero_field == "unimol":
        store.unimol_table.zero_()
    elif zero_field == "ecfp4":
        store.ecfp4_table.zero_()

    x0_mean, x0_std = compute_x0_norm_stats(nk_x0, sp["nk_train_idx"])
    nk_tr_idx = sp["nk_train_idx"]
    nk_tr_is_ca = nk_obs.iloc[nk_tr_idx]["is_cancer"].to_numpy(dtype=bool)
    norm_rel_idx = nk_tr_idx[~nk_tr_is_ca]

    hg_nk_in = nk_hg if use_gtex else None
    hg_k_in = k_hg if use_gtex else None

    nk_tr = build_split_tensors(nk_obs, nk_x0, nk_p0, nk_dx, nk_tr_idx, store, x0_mean=x0_mean, x0_std=x0_std, use_pdeb=True, h_gtex_all=hg_nk_in)
    nk_norm_tr = build_split_tensors(nk_obs, nk_x0, nk_p0, nk_dx, norm_rel_idx, store, x0_mean=x0_mean, x0_std=x0_std, use_pdeb=True, h_gtex_all=hg_nk_in)
    nk_va = build_split_tensors(nk_obs, nk_x0, nk_p0, nk_dx, sp["nk_val_idx"], store, x0_mean=x0_mean, x0_std=x0_std, use_pdeb=False, h_gtex_all=hg_nk_in)
    k_tr = build_split_tensors(k_obs, k_x0, k_p0, k_dx, sp["k_train_idx"], store, x0_mean=x0_mean, x0_std=x0_std, use_pdeb=True, h_gtex_all=hg_k_in)
    k_va = build_split_tensors(k_obs, k_x0, k_p0, k_dx, sp["k_val_idx"], store, x0_mean=x0_mean, x0_std=x0_std, use_pdeb=False, h_gtex_all=hg_k_in)

    cfg = StageAConfig(
        p0_dim=store.p0_dim,
        cell_mode=cell_mode,
        use_gtex_context=use_gtex,
        gtex_dim=int(ycfg["model"]["gtex_dim"]),
        gtex_dropout=float(ycfg["model"]["gtex_dropout"]),
        inter_rank=int(ycfg["model"]["inter_rank"]),
        ood_center=float(ycfg["model"]["ood_center"]),
        ood_temp=float(ycfg["model"]["ood_temp"]),
        ood_floor=float(ycfg["model"]["ood_floor"]),
    )
    a1_cfg = ycfg["training"]["step_a1"]
    a2_cfg = ycfg["training"]["step_a2"]
    w_cd = float(ycfg["loss"]["w_cell_diff"])

    m1, _ = train_step_a1(
        nk_tr, nk_va, store, cfg, seed, device,
        lr=float(a1_cfg["lr"]), weight_decay=float(a1_cfg["weight_decay"]),
        batch_size=int(a1_cfg["batch_size"]), n_pairs=int(a1_cfg["n_pairs_per_batch"]),
        max_epochs=int(a1_cfg["max_epochs"]), patience=int(a1_cfg["patience"]),
        inter_l2_weight=float(a1_cfg["inter_l2_weight"]), w_cell_diff=w_cd, ckpt_path=None,
    )
    m2, _ = train_step_a2(
        m1, k_tr, k_va, nk_tr, store, seed, device,
        lr=float(a2_cfg["lr"]), weight_decay=float(a2_cfg["weight_decay"]),
        l2_sp_weight=float(a2_cfg["l2_sp_weight"]), n_kidney_per_batch=int(a2_cfg["n_kidney_per_batch"]),
        max_epochs=int(a2_cfg["max_epochs"]), patience=int(a2_cfg["patience"]),
        inter_l2_weight=float(a2_cfg["inter_l2_weight"]), w_cell_diff=w_cd, ckpt_path=None,
        nk_val=nk_va, nk_norm_train=nk_norm_tr,
    )

    res = {"variant": variant_name}
    for cname, pq, npz, p0k, hgk in [
        ("A549", "cancer_test.parquet", "cancer_data.npz", "cancer_p0", "cancer_hg"),
        ("HA1E", "kidney_immort_test.parquet", "kidney_immort_data.npz", "immort_p0", "immort_hg"),
        ("HEK293", "kidney_primary_test.parquet", "kidney_primary_data.npz", "primary_p0", "primary_hg"),
    ]:
        meta = pd.read_parquet(UPSTREAM_SPLITS_DIR / pq)
        dat = np.load(UPSTREAM_SPLITS_DIR / npz)
        ik, smi, d, t = store.map_obs(meta)
        x0 = standardize_x0(dat["X0_l3_978"].astype(np.float32), x0_mean, x0_std)
        hg_arr = hg_npz[hgk].astype(np.float32) if use_gtex else None
        pred, _ = predict_split(m2, x0, p0_npz[p0k].astype(np.float32), ik, smi, d, t, store, device, h_gtex=hg_arr)
        ev = evaluate_978_predictions(dat["deltaX_978"].astype(np.float32), pred, W_prog)
        res[f"exam1_{cname}_all978"] = float(ev["pearson_all978_mean"])
        res[f"exam1_{cname}_top100"] = float(ev["pearson_top100_deg_mean"])

    hp_mask = (k_obs["cell_id"].astype(str) == "HPTEC").to_numpy()
    hp_obs = k_obs.loc[hp_mask]
    hp_ik, hp_smi, hp_d, hp_t = store.map_obs(hp_obs)
    hp_x0 = standardize_x0(np.asarray(k_x0[hp_mask], dtype=np.float32), x0_mean, x0_std)
    hp_hg = k_hg[hp_mask].astype(np.float32) if use_gtex else None
    hp_pred, _ = predict_split(m2, hp_x0, k_p0[hp_mask].astype(np.float32), hp_ik, hp_smi, hp_d, hp_t, store, device, h_gtex=hp_hg)
    hp_ev = evaluate_978_predictions(np.asarray(k_dx[hp_mask], dtype=np.float32), hp_pred, W_prog)
    res["exam1_HPTEC_all978"] = float(hp_ev["pearson_all978_mean"])
    res["exam1_HPTEC_top100"] = float(hp_ev["pearson_top100_deg_mean"])

    spec = check_spec(m2, store, device, x0_mean, x0_std, use_gtex)
    res["exam1_r_HPTEC_A549"] = float(spec["r_HPTEC_vs_A549"])
    res["exam1_r_HA1E_A549"] = float(spec["r_HA1E_vs_A549"])
    res["exam1_r_HPTEC_HA1E"] = float(spec["r_HPTEC_vs_HA1E"])
    print(f"[02_mol_abl] {variant_name} ({time.time() - t0:.1f}s): HPTEC={res['exam1_HPTEC_all978']:.4f}, HA1E={res['exam1_HA1E_all978']:.4f}, HEK293={res['exam1_HEK293_all978']:.4f}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--variants", nargs="+", default=list(VARIANT_SPECS.keys()), choices=list(VARIANT_SPECS.keys()))
    parser.add_argument("--out", type=str, default=str(EVAL_DIR / "tables/mol_ablations.csv"))
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    print(f"[02_mol_abl] Running {args.variants} on cuda:{args.gpu} ({torch.cuda.get_device_name(device)})", flush=True)
    with open(RENCURE_ROOT / "configs/stage_a_core.yaml") as fp:
        ycfg = yaml.safe_load(fp)

    nk_obs = pd.read_parquet(LINCS_DIR / "lincs_nonkidney_obs.parquet")
    k_obs = pd.read_parquet(LINCS_DIR / "lincs_kidney_obs.parquet")
    nk_x0 = np.load(LINCS_DIR / "lincs_nonkidney_X0_l3_978.npy", mmap_mode="r")
    nk_dx = np.load(LINCS_DIR / "lincs_nonkidney_deltaX_978.npy", mmap_mode="r")
    k_x0 = np.load(LINCS_DIR / "lincs_kidney_X0_l3_978.npy", mmap_mode="r")
    k_dx = np.load(LINCS_DIR / "lincs_kidney_deltaX_978.npy", mmap_mode="r")
    p0_npz = dict(np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True))
    hg_npz = dict(np.load(RENCURE_CACHE_DIR / "gtex_cell_context_cache.npz", allow_pickle=True))
    sp = dict(np.load(RENCURE_SPLITS_DIR / "exam1_kidney_adapt_splits.npz"))
    W_prog, _ = build_progeny_matrix()

    rows = [
        run_one_ablation(
            k, ycfg, nk_obs, k_obs, nk_x0, nk_dx, k_x0, k_dx,
            p0_npz["nk_p0"], p0_npz["k_p0"], hg_npz["nk_hg"], hg_npz["k_hg"],
            sp, W_prog, p0_npz, hg_npz, device,
        )
        for k in args.variants
    ]
    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[02_mol_abl] Saved {out_csv}", flush=True)


if __name__ == "__main__":
    main()
