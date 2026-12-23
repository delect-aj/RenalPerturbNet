#!/usr/bin/env python3
"""
Step 3.0: Build Unseen Cell-Type Generalization pure-LINCS evaluation splits:
  - Training/Validation: strictly non-kidney cells MINUS held-out cancer cell line (A549)
  - Test 1: Unseen Cancer (A549) on 200 matched drugs (10 uM, 24 h)
  - Test 2: Unseen Kidney (HA1E) on the EXACT SAME 200 drugs (10 uM, 24 h)
  - Test 3: Unseen Kidney (HEK293) on the EXACT SAME 200 drugs (10 uM, 24 h)
Plus a 50-drug cross-cell specificity panel drawn from those 200 matched drugs.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics

SEED = 42
rng = np.random.default_rng(SEED)

DATA_DIR = metrics.DATA_DIR
SPLITS_DIR = metrics.SPLITS_DIR
CACHE_DIR = metrics.BENCH_DIR / "cache"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HELD_CANCER_CELL = "A549"
ANCHOR_TRAIN_CELLS = {"MCF7", "PC3", "A375", "VCAP", "HT29", "HELA"}


def build_matched_drug_table(
    obs_df: pd.DataFrame,
    x0_mat: np.ndarray,
    dx_mat: np.ndarray,
    cell_id: str,
    ordered_iks: list[str],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    sub = obs_df[
        (obs_df["cell_id"] == cell_id)
        & np.isclose(obs_df["dose_uM"].to_numpy(), 10.0, atol=0.5)
        & (obs_df["time_h"].to_numpy() == 24.0)
        & obs_df["inchikey_14"].astype(str).isin(ordered_iks)
    ].copy()

    rows_meta = []
    x0_list = []
    dx_list = []
    grouped = {str(ik): grp for ik, grp in sub.groupby("inchikey_14")}
    for ik in ordered_iks:
        grp = grouped[ik]
        r_idx = grp["row_idx"].to_numpy(dtype=np.int64)
        first = grp.iloc[0].copy()
        first["dose_uM"] = 10.0
        first["log10_dose"] = float(np.log10(11.0))
        first["time_h"] = 24.0
        rows_meta.append(first)
        x0_list.append(np.asarray(x0_mat[r_idx, :978], dtype=np.float32).mean(axis=0))
        dx_list.append(np.asarray(dx_mat[r_idx, :978], dtype=np.float32).mean(axis=0))

    df_out = pd.DataFrame(rows_meta).reset_index(drop=True)
    x0_out = np.stack(x0_list, axis=0).astype(np.float32)
    dx_out = np.stack(dx_list, axis=0).astype(np.float32)
    return df_out, x0_out, dx_out


def main():
    t0 = time.time()
    print("[00] Loading cleaned LINCS datasets and molecular feature caches...")
    nk_obs = pd.read_parquet(DATA_DIR / "lincs_nonkidney_obs.parquet").reset_index(drop=True)
    nk_obs["row_idx"] = np.arange(len(nk_obs), dtype=np.int64)
    nk_x0 = np.load(DATA_DIR / "lincs_nonkidney_X0_l3_978.npy", mmap_mode="r")
    nk_dx = np.load(DATA_DIR / "lincs_nonkidney_deltaX_978.npy", mmap_mode="r")

    kid_obs = pd.read_parquet(DATA_DIR / "lincs_kidney_obs.parquet").reset_index(drop=True)
    kid_obs["row_idx"] = np.arange(len(kid_obs), dtype=np.int64)
    kid_x0 = np.load(DATA_DIR / "lincs_kidney_X0_l3_978.npy", mmap_mode="r")
    kid_dx = np.load(DATA_DIR / "lincs_kidney_deltaX_978.npy", mmap_mode="r")

    fp_npz = np.load(CACHE_DIR / "fingerprints_cache.npz", allow_pickle=True)
    cached_smiles = set(str(s) for s in fp_npz["smiles"].tolist())
    um_npz = np.load(CACHE_DIR / "unimol_512_by_ik14.npz", allow_pickle=True)
    cached_ik14 = set(str(x) for x in um_npz["inchikey_14"].tolist())

    # 1. Hold out A549 completely from non-kidney pool
    held_mask = nk_obs["cell_id"].astype(str) == HELD_CANCER_CELL
    rem_nk = nk_obs[~held_mask].copy()
    print(f"[00] Held out unseen cancer cell line {HELD_CANCER_CELL}: {int(held_mask.sum()):,} rows removed from non-kidney training pool")

    # 2. Split remaining non-kidney cell lines strictly by cell_id into train / val
    cell_counts = rem_nk["cell_id"].astype(str).value_counts()
    val_cands = [c for c in cell_counts.index.tolist() if c not in ANCHOR_TRAIN_CELLS]
    rng.shuffle(val_cands)
    val_cells: list[str] = []
    val_n = 0
    for c in val_cands:
        cnt = int(cell_counts[c])
        if val_n + cnt <= 12500:
            val_cells.append(c)
            val_n += cnt
        if val_n >= 9500:
            break
    val_cell_set = set(val_cells)
    is_val = rem_nk["cell_id"].astype(str).isin(val_cell_set).to_numpy()
    train_idx = rem_nk.loc[~is_val, "row_idx"].to_numpy(dtype=np.int64)
    val_idx = rem_nk.loc[is_val, "row_idx"].to_numpy(dtype=np.int64)

    train_cells = set(nk_obs.iloc[train_idx]["cell_id"].astype(str))
    assert HELD_CANCER_CELL not in train_cells and HELD_CANCER_CELL not in val_cell_set
    assert len(train_cells & val_cell_set) == 0
    assert int(nk_obs.iloc[np.concatenate([train_idx, val_idx])]["is_kidney"].sum()) == 0
    print(f"[00] Non-kidney splits by cell_id: train={len(train_idx):,} ({len(train_cells)} cells), val={len(val_idx):,} ({len(val_cell_set)} cells)")

    # 3. Identify exact shared drugs at 10 uM, 24 h across A549, HA1E, HEK293, and train
    train_obs = nk_obs.iloc[train_idx]
    train_ik_set = set(train_obs["inchikey_14"].dropna().astype(str))

    def elig_iks_10uM_24h(df: pd.DataFrame, cid: str) -> tuple[set[str], dict[str, str]]:
        sub = df[
            (df["cell_id"] == cid)
            & np.isclose(df["dose_uM"].to_numpy(), 10.0, atol=0.5)
            & (df["time_h"].to_numpy() == 24.0)
        ]
        valid = sub[
            sub["inchikey_14"].astype(str).isin(cached_ik14)
            & sub["canonical_smiles"].astype(str).isin(cached_smiles)
        ]
        smi_map = dict(zip(valid["inchikey_14"].astype(str), valid["canonical_smiles"].astype(str)))
        return set(smi_map.keys()), smi_map

    ik_a549, smi_a549 = elig_iks_10uM_24h(nk_obs, HELD_CANCER_CELL)
    ik_ha1e, _ = elig_iks_10uM_24h(kid_obs, "HA1E")
    ik_hek293, _ = elig_iks_10uM_24h(kid_obs, "HEK293")
    ik_hptec, _ = elig_iks_10uM_24h(kid_obs, "HPTEC")

    shared_3way = sorted(ik_a549 & ik_ha1e & ik_hek293 & train_ik_set)
    print(f"[00] Exact matched drugs @ 10 uM, 24 h in (A549 & HA1E & HEK293 & train): {len(shared_3way)}")
    assert len(shared_3way) >= 200, f"Fewer than 200 shared 3-way drugs: {len(shared_3way)}"

    chosen_200 = sorted(str(x) for x in rng.choice(shared_3way, size=200, replace=False))

    # 4. Build exact 200-row matched test sets in identical drug order
    cancer_df, c_x0, c_dx = build_matched_drug_table(nk_obs, nk_x0, nk_dx, HELD_CANCER_CELL, chosen_200)
    ha1e_df, ha_x0, ha_dx = build_matched_drug_table(kid_obs, kid_x0, kid_dx, "HA1E", chosen_200)
    hek_df, hek_x0, hek_dx = build_matched_drug_table(kid_obs, kid_x0, kid_dx, "HEK293", chosen_200)

    assert len(cancer_df) == 200 and len(ha1e_df) == 200 and len(hek_df) == 200
    assert list(cancer_df["inchikey_14"]) == list(ha1e_df["inchikey_14"]) == list(hek_df["inchikey_14"])

    # 5. Update 50-drug specificity panel sampled directly from those 200 matched drugs
    panel_50_iks = sorted(str(x) for x in rng.choice(chosen_200, size=50, replace=False))
    panel_df = pd.DataFrame({
        "inchikey_14": panel_50_iks,
        "canonical_smiles": [smi_a549[ik] for ik in panel_50_iks],
        "dose_uM": 10.0,
        "time_h": 24.0,
    })
    assert len(panel_df) == 50
    panel_df.to_parquet(CACHE_DIR / "cell_specificity_panel.parquet", index=False)

    # 6. Save split arrays (preserving file names expected by downstream model scripts)
    np.savez_compressed(SPLITS_DIR / "nonkidney_split_indices.npz", train_idx=train_idx, val_idx=val_idx)

    cancer_df.to_parquet(SPLITS_DIR / "cancer_test.parquet", index=False)
    np.savez_compressed(SPLITS_DIR / "cancer_data.npz", X0_l3_978=c_x0, deltaX_978=c_dx)

    ha1e_df.to_parquet(SPLITS_DIR / "kidney_immort_test.parquet", index=False)
    np.savez_compressed(SPLITS_DIR / "kidney_immort_data.npz", X0_l3_978=ha_x0, deltaX_978=ha_dx)

    hek_df.to_parquet(SPLITS_DIR / "kidney_primary_test.parquet", index=False)
    np.savez_compressed(SPLITS_DIR / "kidney_primary_data.npz", X0_l3_978=hek_x0, deltaX_978=hek_dx)

    shared_with_hptec = sorted(ik_a549 & ik_ha1e & ik_hptec & train_ik_set)
    tv_cells = set(nk_obs.iloc[np.concatenate([train_idx, val_idx])]["cell_id"].astype(str))
    audit = {
        "split_strategy": "unseen_cell_type_exact_200_matched_drugs_10uM_24h",
        "nonkidney_total": int(len(nk_obs)),
        "nonkidney_train": int(len(train_idx)),
        "nonkidney_val": int(len(val_idx)),
        "nonkidney_train_cells": int(len(train_cells)),
        "nonkidney_val_cells": int(len(val_cell_set)),
        "held_cancer_cell": HELD_CANCER_CELL,
        "kidney_cell_1": "HA1E",
        "kidney_cell_2": "HEK293",
        "matched_shared_pool_size": int(len(shared_3way)),
        "matched_test_drugs_per_cell": 200,
        "hptec_shared_pool_size_at_10uM_24h": int(len(shared_with_hptec)),
        "panel_drugs": 50,
        "leakage_checks": {
            "kidney_cells_in_nonkidney": int(nk_obs.iloc[np.concatenate([train_idx, val_idx])]["is_kidney"].sum()),
            "a549_in_train_or_val": int(HELD_CANCER_CELL in tv_cells),
            "ha1e_in_train_or_val": int("HA1E" in tv_cells),
            "hek293_in_train_or_val": int("HEK293" in tv_cells),
            "train_val_cell_overlap": int(len(train_cells & val_cell_set)),
            "identical_200_drug_order": bool(list(cancer_df["inchikey_14"]) == list(ha1e_df["inchikey_14"]) == list(hek_df["inchikey_14"])),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    assert all(
        audit["leakage_checks"][k] == 0
        for k in ["kidney_cells_in_nonkidney", "a549_in_train_or_val", "ha1e_in_train_or_val", "hek293_in_train_or_val", "train_val_cell_overlap"]
    )
    assert audit["leakage_checks"]["identical_200_drug_order"]
    metrics.save_json(audit, SPLITS_DIR / "split_audit.json")
    print("[00] Unseen Cell-Type Split Audit:\n", json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
