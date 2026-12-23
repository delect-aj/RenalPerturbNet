#!/usr/bin/env python3
"""Build P0 pathway/TF cache, RDKit 20-descriptor cache, and strict anti-leakage splits."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
sys.path.insert(0, str(RENCURE_ROOT))

from src.data.features import (
    LINCS_DIR,
    RENCURE_CACHE_DIR,
    RENCURE_SPLITS_DIR,
    UPSTREAM_CACHE_DIR,
    UPSTREAM_SPLITS_DIR,
    build_collectri_matrix,
    build_progeny_matrix,
    compute_rdkit_desc_20,
    compute_ulm_tstats,
    load_core_gene_space,
)


def _valid_scaf(s: str) -> bool:
    s = str(s).strip()
    return s != "" and s.lower() not in {"nan", "none", "na", "null"}


def build_p0_cache(nk_obs: pd.DataFrame, k_obs: pd.DataFrame, nk_train_idx: np.ndarray) -> None:
    t0 = time.time()
    core_df = load_core_gene_space()
    W_prog, prog_names = build_progeny_matrix(core_df)
    W_tf, tf_names = build_collectri_matrix(
        RENCURE_CACHE_DIR / "collectri_human.tsv",
        core_df=core_df,
        min_targets=5,
        max_tfs=282,
    )
    W_all = np.concatenate([W_prog, W_tf], axis=1)
    feat_names = np.array([f"PROGENy:{p}" for p in prog_names] + [f"CollecTRI:{t}" for t in tf_names])
    print(f"[prepare_data] P0 matrices: PROGENy={W_prog.shape[1]}, CollecTRI={W_tf.shape[1]}, total={W_all.shape[1]}")

    nk_x0 = np.load(LINCS_DIR / "lincs_nonkidney_X0_l3_978.npy", mmap_mode="r")
    k_x0 = np.load(LINCS_DIR / "lincs_kidney_X0_l3_978.npy", mmap_mode="r")
    c_x0 = np.load(UPSTREAM_SPLITS_DIR / "cancer_data.npz")["X0_l3_978"]
    hi_x0 = np.load(UPSTREAM_SPLITS_DIR / "kidney_immort_data.npz")["X0_l3_978"]
    hp_x0 = np.load(UPSTREAM_SPLITS_DIR / "kidney_primary_data.npz")["X0_l3_978"]
    panel_x0 = np.load(UPSTREAM_CACHE_DIR / "cell_specificity_panel.npz")["basal_X0_l3_978"]

    nk_raw = compute_ulm_tstats(nk_x0, W_all)
    k_raw = compute_ulm_tstats(k_x0, W_all)
    c_raw = compute_ulm_tstats(c_x0, W_all)
    hi_raw = compute_ulm_tstats(hi_x0, W_all)
    hp_raw = compute_ulm_tstats(hp_x0, W_all)
    panel_raw = compute_ulm_tstats(panel_x0, W_all)

    ref = nk_raw[nk_train_idx]
    mean = ref.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(ref.std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)

    def std_fn(arr: np.ndarray) -> np.ndarray:
        z = (arr - mean) / std
        z = np.clip(z, -10.0, 10.0)
        return np.where(np.isfinite(z), z, 0.0).astype(np.float32)

    np.savez_compressed(
        RENCURE_CACHE_DIR / "p0_shared978_cache.npz",
        W_progeny=W_prog,
        W_collectri=W_tf,
        progeny_names=np.array(prog_names),
        collectri_names=np.array(tf_names),
        feature_names=feat_names,
        p0_mean=mean,
        p0_std=std,
        nk_p0=std_fn(nk_raw),
        k_p0=std_fn(k_raw),
        cancer_p0=std_fn(c_raw),
        immort_p0=std_fn(hi_raw),
        primary_p0=std_fn(hp_raw),
        panel_p0=std_fn(panel_raw),
    )
    print(f"[prepare_data] Saved p0_shared978_cache.npz ({W_all.shape[1]} dims) in {time.time()-t0:.2f}s")


def build_rdkit_cache(nk_obs: pd.DataFrame, nk_train_idx: np.ndarray) -> None:
    t0 = time.time()
    fp = np.load(UPSTREAM_CACHE_DIR / "fingerprints_cache.npz", allow_pickle=True)
    smiles = fp["smiles"].astype(str).tolist()
    raw_desc = compute_rdkit_desc_20(smiles)

    smi_to_row = {s: i for i, s in enumerate(smiles)}
    train_smis = sorted(set(nk_obs.iloc[nk_train_idx]["canonical_smiles"].astype(str)))
    train_rows = np.array([smi_to_row[s] for s in train_smis if s in smi_to_row], dtype=np.int64)

    ref = raw_desc[train_rows]
    p_lo = np.percentile(ref, 0.5, axis=0).astype(np.float32)
    p_hi = np.percentile(ref, 99.5, axis=0).astype(np.float32)
    ref_c = np.clip(ref, p_lo, p_hi)
    mean = ref_c.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(ref_c.std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)

    desc_z = (np.clip(raw_desc, p_lo, p_hi) - mean) / std
    desc_z = np.clip(desc_z, -10.0, 10.0)
    desc_z = np.where(np.isfinite(desc_z), desc_z, 0.0).astype(np.float32)

    np.savez_compressed(
        RENCURE_CACHE_DIR / "rdkit_desc_cache.npz",
        smiles=np.array(smiles),
        desc_z=desc_z,
        p_lo=p_lo,
        p_hi=p_hi,
        desc_mean=mean,
        desc_std=std,
    )
    print(f"[prepare_data] Saved rdkit_desc_cache.npz ({len(smiles)} smiles x 20) in {time.time()-t0:.2f}s")


def build_splits_and_audit(nk_obs: pd.DataFrame, k_obs: pd.DataFrame, nk_train_idx: np.ndarray, nk_val_idx: np.ndarray) -> None:
    rng = np.random.default_rng(42)

    # --- Split 1: Exam 1 Kidney Adapt (non-HPTEC, excluding matched 200 drugs, grouped by butina_cluster) ---
    m200_df = pd.read_parquet(UPSTREAM_SPLITS_DIR / "kidney_immort_test.parquet")
    m200_iks = set(m200_df["inchikey_14"].astype(str))
    adapt_mask = (~k_obs["cell_id"].isin(["HPTEC"])) & (~k_obs["inchikey_14"].astype(str).isin(m200_iks))
    adapt_idx = np.where(adapt_mask.to_numpy())[0]

    adapt_df = k_obs.iloc[adapt_idx]
    clusters = sorted(adapt_df["butina_cluster"].astype(str).unique().tolist())
    rng.shuffle(clusters)
    n_val_c = max(1, int(round(0.15 * len(clusters))))
    val_clusters = set(clusters[:n_val_c])
    is_val_adapt = adapt_df["butina_cluster"].astype(str).isin(val_clusters).to_numpy()
    e1_k_train_idx = adapt_idx[~is_val_adapt]
    e1_k_val_idx = adapt_idx[is_val_adapt]

    assert not (set(k_obs.iloc[e1_k_train_idx]["butina_cluster"]) & set(k_obs.iloc[e1_k_val_idx]["butina_cluster"]))
    assert not (set(k_obs.iloc[adapt_idx]["inchikey_14"]) & m200_iks)
    assert "HPTEC" not in set(k_obs.iloc[adapt_idx]["cell_id"])

    hptec_idx = np.where((k_obs["cell_id"] == "HPTEC").to_numpy())[0]
    hptec_10_24_idx = np.where(
        ((k_obs["cell_id"] == "HPTEC") & np.isclose(k_obs["dose_uM"].to_numpy(), 10.0, atol=0.5) & (k_obs["time_h"].to_numpy() == 24.0)).to_numpy()
    )[0]

    np.savez_compressed(
        RENCURE_SPLITS_DIR / "exam1_kidney_adapt_splits.npz",
        nk_train_idx=nk_train_idx,
        nk_val_idx=nk_val_idx,
        k_train_idx=e1_k_train_idx,
        k_val_idx=e1_k_val_idx,
        hptec_idx=hptec_idx,
        hptec_10uM_24h_idx=hptec_10_24_idx,
    )

    # --- Split 2: Exam 2 Globally Unseen-Scaffold Kidney OOD ---
    non_hptec_idx = np.where((k_obs["cell_id"] != "HPTEC").to_numpy())[0]
    n_k_nh = len(non_hptec_idx)
    parent = np.arange(n_k_nh)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    nh_df = k_obs.iloc[non_hptec_idx].reset_index(drop=True)
    for col, check_valid in [("inchikey_14", False), ("butina_cluster", False), ("murcko_scaffold", True)]:
        first_seen = {}
        for pos, val in enumerate(nh_df[col].astype(str)):
            if check_valid and not _valid_scaf(val):
                continue
            if val in first_seen:
                union(first_seen[val], pos)
            else:
                first_seen[val] = pos

    comp_map = {}
    for pos in range(n_k_nh):
        r = find(pos)
        comp_map.setdefault(r, []).append(pos)
    comps = list(comp_map.values())
    rng2 = np.random.default_rng(42)
    perm = rng2.permutation(len(comps))

    train_pos, val_pos, test_pos = [], [], []
    target_test = int(round(0.20 * n_k_nh))
    target_val = int(round(0.10 * n_k_nh))
    for ci in perm:
        c_rows = comps[int(ci)]
        if len(test_pos) < target_test:
            test_pos.extend(c_rows)
        elif len(val_pos) < target_val:
            val_pos.extend(c_rows)
        else:
            train_pos.extend(c_rows)

    e2_k_train_idx = np.sort(non_hptec_idx[np.array(train_pos, dtype=np.int64)])
    e2_k_val_idx = np.sort(non_hptec_idx[np.array(val_pos, dtype=np.int64)])
    e2_k_test_idx = np.sort(non_hptec_idx[np.array(test_pos, dtype=np.int64)])

    def collect_entities(df_sub: pd.DataFrame):
        iks = set(df_sub["inchikey_14"].astype(str))
        buts = set(df_sub["butina_cluster"].astype(str))
        scafs = {s for s in df_sub["murcko_scaffold"].astype(str) if _valid_scaf(s)}
        return iks, buts, scafs

    t_iks, t_buts, t_scafs = collect_entities(k_obs.iloc[e2_k_test_idx])
    v_iks, v_buts, v_scafs = collect_entities(k_obs.iloc[e2_k_val_idx])

    def not_in_entities(df: pd.DataFrame, idx: np.ndarray, iks, buts, scafs) -> np.ndarray:
        sub = df.iloc[idx]
        bad = (
            sub["inchikey_14"].astype(str).isin(iks)
            | sub["butina_cluster"].astype(str).isin(buts)
            | sub["murcko_scaffold"].astype(str).isin(scafs)
        ).to_numpy()
        return idx[~bad]

    e2_nk_train_idx = not_in_entities(nk_obs, nk_train_idx, t_iks | v_iks, t_buts | v_buts, t_scafs | v_scafs)
    e2_nk_val_idx = not_in_entities(nk_obs, nk_val_idx, t_iks, t_buts, t_scafs)

    all_tv_k = np.concatenate([e2_k_train_idx, e2_k_val_idx])
    all_tv_nk = np.concatenate([e2_nk_train_idx, e2_nk_val_idx])
    tv_iks, tv_buts, tv_scafs = collect_entities(pd.concat([k_obs.iloc[all_tv_k], nk_obs.iloc[all_tv_nk]]))
    assert len(t_iks & tv_iks) == 0
    assert len(t_buts & tv_buts) == 0
    assert len(t_scafs & tv_scafs) == 0
    assert "HPTEC" not in set(k_obs.iloc[all_tv_k]["cell_id"])

    fp = np.load(UPSTREAM_CACHE_DIR / "fingerprints_cache.npz", allow_pickle=True)
    fp_smis = fp["smiles"].astype(str)
    ecfp4 = fp["ecfp4"].astype(np.float32)
    smi_to_fp = {s: i for i, s in enumerate(fp_smis)}

    train_union_smis = sorted(
        set(nk_obs.iloc[e2_nk_train_idx]["canonical_smiles"].astype(str))
        | set(k_obs.iloc[e2_k_train_idx]["canonical_smiles"].astype(str))
    )
    train_fp_idx = np.array([smi_to_fp[s] for s in train_union_smis], dtype=np.int64)
    A = ecfp4[train_fp_idx]
    A_sum = A.sum(axis=1)[None, :]

    test_smis_unique = sorted(set(k_obs.iloc[e2_k_test_idx]["canonical_smiles"].astype(str)))
    test_fp_idx = np.array([smi_to_fp[s] for s in test_smis_unique], dtype=np.int64)
    B = ecfp4[test_fp_idx]
    B_sum = B.sum(axis=1)[:, None]

    inter = B @ A.T
    denom = np.maximum(B_sum + A_sum - inter, 1e-6)
    tan_max = (inter / denom).max(axis=1)
    smi_to_tan = dict(zip(test_smis_unique, tan_max.tolist()))
    k_test_max_tan = np.array([smi_to_tan[s] for s in k_obs.iloc[e2_k_test_idx]["canonical_smiles"].astype(str)], dtype=np.float32)

    np.savez_compressed(
        RENCURE_SPLITS_DIR / "exam2_unseen_scaffold_splits.npz",
        nk_train_idx=e2_nk_train_idx,
        nk_val_idx=e2_nk_val_idx,
        k_train_idx=e2_k_train_idx,
        k_val_idx=e2_k_val_idx,
        k_test_idx=e2_k_test_idx,
        k_test_max_tanimoto=k_test_max_tan,
        hptec_idx=hptec_idx,
        hptec_10uM_24h_idx=hptec_10_24_idx,
    )

    # --- Split 3: Stage B 180-gene self-masked blind validation ---
    core_df = load_core_gene_space()
    bi_idx = np.where((core_df["lincs_feature_space"] == "best inferred").to_numpy())[0]
    assert len(bi_idx) == 717
    nk_dx2113 = np.load(LINCS_DIR / "lincs_nonkidney_deltaX_2113.npy", mmap_mode="r")
    noncancer_tr = e2_nk_train_idx[~nk_obs.iloc[e2_nk_train_idx]["is_cancer"].to_numpy()]
    bi_std = np.std(nk_dx2113[noncancer_tr][:, bi_idx], axis=0)
    tertile = pd.qcut(bi_std, q=3, labels=False)
    is_renal = (core_df.iloc[bi_idx]["is_renal_panel"].to_numpy() | core_df.iloc[bi_idx]["is_kpmp_marker"].to_numpy()).astype(int)
    strata = is_renal * 3 + tertile

    rng3 = np.random.default_rng(42)
    heldout_list = []
    for st in sorted(np.unique(strata)):
        cand = bi_idx[strata == st]
        n_pick = int(round(len(cand) * (180.0 / len(bi_idx))))
        picked = rng3.choice(cand, size=min(n_pick, len(cand)), replace=False)
        heldout_list.extend(picked.tolist())
    heldout_set = set(heldout_list)
    remaining = [int(x) for x in bi_idx if int(x) not in heldout_set]
    rng3.shuffle(remaining)
    while len(heldout_set) < 180:
        heldout_set.add(remaining.pop())
    while len(heldout_set) > 180:
        lst = sorted(heldout_set)
        heldout_set.remove(lst[int(rng3.integers(0, len(lst)))])

    blind_heldout_idx = np.array(sorted(heldout_set), dtype=np.int64)
    blind_visible_bi_idx = np.array(sorted(set(bi_idx.tolist()) - heldout_set), dtype=np.int64)
    assert len(blind_heldout_idx) == 180 and len(blind_visible_bi_idx) == 537

    blind_mask_2113 = np.zeros(2113, dtype=np.float32)
    blind_mask_2113[:978] = 1.0
    blind_mask_2113[blind_visible_bi_idx] = 1.0

    full_mask_2113 = np.zeros(2113, dtype=np.float32)
    full_mask_2113[:978] = 1.0
    full_mask_2113[bi_idx] = 1.0

    np.savez_compressed(
        RENCURE_SPLITS_DIR / "stage_b_gene_holdout.npz",
        landmark_idx=np.arange(978, dtype=np.int64),
        best_inferred_idx=bi_idx,
        blind_heldout_gene_idx=blind_heldout_idx,
        blind_visible_bi_idx=blind_visible_bi_idx,
        inferred_idx=np.where((core_df["lincs_feature_space"] == "inferred").to_numpy())[0],
        unmeasured_idx=np.where((core_df["lincs_feature_space"] == "unmeasured").to_numpy())[0],
        blind_mask_2113=blind_mask_2113,
        full_mask_2113=full_mask_2113,
    )

    b0 = int((k_test_max_tan <= 0.3).sum())
    b1 = int(((k_test_max_tan > 0.3) & (k_test_max_tan <= 0.5)).sum())
    b2 = int((k_test_max_tan > 0.5).sum())

    audit = {
        "exam1": {
            "nk_train": int(len(nk_train_idx)),
            "nk_val": int(len(nk_val_idx)),
            "k_train": int(len(e1_k_train_idx)),
            "k_val": int(len(e1_k_val_idx)),
            "hptec_total": int(len(hptec_idx)),
            "hptec_10uM_24h": int(len(hptec_10_24_idx)),
            "m200_overlap_in_k_train_val": 0,
        },
        "exam2": {
            "nk_train": int(len(e2_nk_train_idx)),
            "nk_val": int(len(e2_nk_val_idx)),
            "k_train": int(len(e2_k_train_idx)),
            "k_val": int(len(e2_k_val_idx)),
            "k_test": int(len(e2_k_test_idx)),
            "k_test_unique_ik14": int(k_obs.iloc[e2_k_test_idx]["inchikey_14"].nunique()),
            "k_test_cells": k_obs.iloc[e2_k_test_idx]["cell_id"].value_counts().to_dict(),
            "tanimoto_buckets": {"(0.0, 0.3]": b0, "(0.3, 0.5]": b1, "(0.5, 1.0]": b2},
            "leakage_ik14_butina_scaf": 0,
        },
        "stage_b": {
            "landmark": 978,
            "best_inferred_total": 717,
            "blind_visible_bi": 537,
            "blind_heldout_bi": 180,
            "inferred_masked": 108,
            "unmeasured_masked": 310,
            "blind_heldout_renal_or_kpmp": int(is_renal[np.isin(bi_idx, blind_heldout_idx)].sum()),
        },
    }
    with open(RENCURE_SPLITS_DIR / "split_audit_stage4.json", "w") as fp_out:
        json.dump(audit, fp_out, indent=2)
    print("[prepare_data] Stage 4 Split Audit:\n", json.dumps(audit, indent=2))


def main() -> None:
    nk_obs = pd.read_parquet(LINCS_DIR / "lincs_nonkidney_obs.parquet")
    k_obs = pd.read_parquet(LINCS_DIR / "lincs_kidney_obs.parquet")
    up_idx = np.load(UPSTREAM_SPLITS_DIR / "nonkidney_split_indices.npz")
    nk_train_idx = up_idx["train_idx"]
    nk_val_idx = up_idx["val_idx"]

    build_p0_cache(nk_obs, k_obs, nk_train_idx)
    build_rdkit_cache(nk_obs, nk_train_idx)
    build_splits_and_audit(nk_obs, k_obs, nk_train_idx, nk_val_idx)


if __name__ == "__main__":
    main()
