#!/usr/bin/env python3
"""
Path A2-v2: Literature-Grounded Robust Pairing + MODZ Aggregation on LINCS 2020 Level 3.

Upgrades over Path A2 (build_lincs_unicure_level3.py):
  1. Control side (DMSO):
     - Strict same-plate, same-cell, same-timepoint (pert_time == 24.0) ctl_vehicle matching
       (fallback to same-plate any-timepoint ctl_vehicle only if 0 24h DMSO wells exist).
     - Within-plate outlier DMSO rejection: drop wells with median correlation < 0.85 to
       same-plate DMSO peers (when >= 2 wells remain).
     - Gene-wise median across clean DMSO wells (robust against corrupted/low-bead wells).
  2. Within-plate differential FIRST:
     - deltaX^(p, r) = X1^(p, r) - X0_robust_p computed strictly inside each replicate plate.
  3. Replicate aggregation via Broad CMap / TranSiGen MODZ:
     - For K >= 3 replicates, compute pairwise Pearson correlation on 978 landmark deltaX,
       weight each replicate by w_k = clip(mean_{j!=k} r_kj, 0.01, None), normalize sum(w_k)=1,
       and aggregate both deltaX (1,803 genes) and X0 (978 genes) with identical weights.
     - For K = 1, 2 replicates, exact equal weights (1.0 or 0.5/0.5).
  4. Preserves 100% schema compatibility with RenCure Stage 1/2/3 & writes to lincs_clean_v2_modz/.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

BASE = Path("/home/dongbiao/RenalPerturbNet")
RAW = BASE / "data/raw/lincs2020_level3"
OLD_CLEAN = BASE / "data/processed/lincs_clean"
OUT_DIR = BASE / "data/processed/lincs_clean_v2_modz"

KIDNEY_CELL_IDS = {
    "HA1E", "HEK293", "HEK293T", "NKDBA", "HPTEC",
    "RCC10RGB", "G401", "HEKTE", "P2X2B2",
}

HGNC_TO_LINCS_ALIAS = {
    # 15 landmark genes
    "AARS1": "AARS",
    "BLTP2": "KIAA0100",
    "EPRS1": "EPRS",
    "GARRE1": "KIAA0355",
    "GET1": "WRB",
    "GFUS": "TSTA3",
    "H2AZ2": "H2AFV",
    "H2BC12": "HIST1H2BK",
    "H2BC21": "HIST2H2BE",
    "KIFBP": "KIF1BP",
    "SKIC2": "SKIV2L",
    "SKIC8": "WDR61",
    "SLC75A1": "MFSD10",
    "TLCD3A": "FAM57A",
    "ZBTB35": "ZNF131",
    # 15 non-landmark in_lincs_full genes
    "ACP3": "ACPP",
    "CCNP": "CNTD2",
    "COXFA4L2": "NDUFA4L2",
    "DARS1": "DARS",
    "EEIG1": "FAM102A",
    "ENTREP2": "FAM189A2",
    "EPCIP": "C21orf62",
    "MACROH2A1": "H2AFY",
    "NHERF2": "SLC9A3R2",
    "NIBAN1": "FAM129A",
    "ODAD2": "ARMC4",
    "PALS1": "MPP5",
    "PRMT2IP": "C2orf68",
    "SEPTIN7": "SEPT7",
    "TASL": "CXorf21",
}


def build_gene_column_map(cg: pd.DataFrame, gi: pd.DataFrame, gctx_row_ids: list[str]):
    sym_to_gid = dict(zip(gi["gene_symbol"].astype(str), gi["gene_id"].astype(str)))
    gid_to_gctx_col = {gid: idx for idx, gid in enumerate(gctx_row_ids)}

    core_pos_list = []
    gctx_col_list = []
    lm_core_pos = []

    for core_pos, row in cg.iterrows():
        if not bool(row["in_lincs_full"]):
            continue
        sym = str(row["gene_symbol"])
        lincs_sym = HGNC_TO_LINCS_ALIAS.get(sym, sym)
        gid = sym_to_gid.get(lincs_sym)
        if gid is None or gid not in gid_to_gctx_col:
            raise RuntimeError(f"Failed to map gene {sym} (alias {lincs_sym}) into GCTX")
        gcol = gid_to_gctx_col[gid]
        core_pos_list.append(int(core_pos))
        gctx_col_list.append(int(gcol))
        if bool(row["is_l1000_landmark"]):
            lm_core_pos.append(int(core_pos))

    assert len(lm_core_pos) == 978
    assert len(core_pos_list) == 1803
    assert lm_core_pos == list(range(978))
    return np.array(core_pos_list, dtype=np.int64), np.array(gctx_col_list, dtype=np.int64)


def compute_modz_aggregate(
    buf_dx: np.ndarray,
    buf_pidx: np.ndarray,
    offsets: np.ndarray,
    counts: np.ndarray,
    plate_x0_978: np.ndarray,
    x0_out: np.ndarray,
    dx_out: np.ndarray,
    cnt_out: np.ndarray,
    emp_q75_out: np.ndarray,
    kge3_cids: np.ndarray,
):
    """Exact Broad CMap / TranSiGen MODZ weighted aggregation for all K >= 3 conditions."""
    n_modz = 0
    for slot_idx, cid in enumerate(kge3_cids):
        k = int(counts[slot_idx])
        if k == 0:
            continue
        s = int(offsets[slot_idx])
        D = buf_dx[s : s + k]  # (k, 1803) float32
        pidxs = buf_pidx[s : s + k]  # (k,) int32
        X0s = plate_x0_978[pidxs]  # (k, 978) float32

        if k == 1:
            dx_out[cid] = D[0]
            x0_out[cid] = X0s[0]
            cnt_out[cid] = 1
            emp_q75_out[cid] = 0.0
            continue
        if k == 2:
            d0 = D[0, :978] - D[0, :978].mean()
            d1 = D[1, :978] - D[1, :978].mean()
            denom = float(np.linalg.norm(d0) * np.linalg.norm(d1)) + 1e-8
            r01 = float(np.dot(d0, d1) / denom)
            dx_out[cid] = 0.5 * (D[0] + D[1])
            x0_out[cid] = 0.5 * (X0s[0] + X0s[1])
            cnt_out[cid] = 2
            emp_q75_out[cid] = r01
            continue

        # K >= 3: MODZ on 978 landmark genes
        D978 = D[:, :978]
        Dc = D978 - D978.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(Dc, axis=1, keepdims=True) + 1e-8
        Dn = Dc / norms
        C = Dn @ Dn.T  # (k, k)
        tri = C[np.triu_indices(k, k=1)]
        emp_q75_out[cid] = float(np.percentile(tri, 75))

        np.fill_diagonal(C, np.nan)
        mean_r_k = np.nanmean(C, axis=1)
        w = np.clip(mean_r_k, 0.01, None).astype(np.float64)
        w /= w.sum()

        dx_out[cid] = (w[:, None] * D.astype(np.float64)).sum(axis=0).astype(np.float32)
        x0_out[cid] = (w[:, None] * X0s.astype(np.float64)).sum(axis=0).astype(np.float32)
        cnt_out[cid] = k
        n_modz += 1
    return n_modz


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[A2-v2] Starting Robust DMSO Median + Within-Plate dX + MODZ build...", flush=True)

    cg = pd.read_parquet(OLD_CLEAN / "core_gene_space.parquet").reset_index(drop=True)
    gi = pd.read_csv(RAW / "geneinfo_beta.txt", sep="\t", low_memory=False)
    cell_df = pd.read_csv(RAW / "cellinfo_beta.txt", sep="\t", low_memory=False).drop_duplicates("cell_iname")
    cell_meta = cell_df.set_index("cell_iname").to_dict(orient="index")

    old_nk = pd.read_parquet(OLD_CLEAN / "lincs_nonkidney_obs.parquet", columns=["inchikey_14", "butina_cluster"])
    old_kd = pd.read_parquet(OLD_CLEAN / "lincs_kidney_obs.parquet", columns=["inchikey_14", "butina_cluster"])
    old_butina = dict(
        zip(
            pd.concat([old_nk, old_kd])["inchikey_14"].astype(str),
            pd.concat([old_nk, old_kd])["butina_cluster"].astype(str),
        )
    )

    ctl_path = RAW / "level3_beta_ctl_n188708x12328.gctx"
    trt_path = RAW / "level3_beta_trt_cp_n1805898x12328.gctx"
    with h5py.File(ctl_path, "r") as f_ctl:
        ctl_rids = [x.decode() if isinstance(x, bytes) else str(x) for x in f_ctl["0/META/ROW/id"][:]]
        ctl_cids = [x.decode() if isinstance(x, bytes) else str(x) for x in f_ctl["0/META/COL/id"][:]]
    with h5py.File(trt_path, "r") as f_trt:
        trt_rids = [x.decode() if isinstance(x, bytes) else str(x) for x in f_trt["0/META/ROW/id"][:]]
        trt_cids = [x.decode() if isinstance(x, bytes) else str(x) for x in f_trt["0/META/COL/id"][:]]
    assert ctl_rids == trt_rids

    core_pos, gctx_cols = build_gene_column_map(cg, gi, ctl_rids)
    sort_ord = np.argsort(gctx_cols)
    gctx_cols_sorted = gctx_cols[sort_ord]
    inv_sort = np.empty_like(sort_ord)
    inv_sort[sort_ord] = np.arange(len(sort_ord))
    n_genes = len(core_pos)
    print(f"[A2-v2] Verified 978 landmark / 1803 full genes ({time.time()-t0:.1f}s)", flush=True)

    # 1. Load instinfo_beta.txt
    inst = pd.read_csv(
        RAW / "instinfo_beta.txt",
        sep="\t",
        usecols=["sample_id", "pert_id", "cell_iname", "pert_type", "pert_time",
                 "pert_dose", "pert_dose_unit", "rna_plate"],
        low_memory=False,
    )

    # Identify all 24h trt_cp plates first
    trt_inst = inst[
        (inst["pert_type"] == "trt_cp")
        & (inst["pert_time"] == 24.0)
        & (inst["pert_dose"] > 0)
        & (inst["pert_dose_unit"] == "uM")
    ][["sample_id", "pert_id", "cell_iname", "pert_dose", "rna_plate"]].dropna().copy()
    trt_plates = set(zip(trt_inst["rna_plate"].astype(str), trt_inst["cell_iname"].astype(str)))

    # Strict 24h ctl_vehicle first, with fallback only for plates having 0 24h DMSO wells
    ctl_all = inst[inst["pert_type"] == "ctl_vehicle"][
        ["sample_id", "rna_plate", "cell_iname", "pert_time"]
    ].dropna(subset=["sample_id", "rna_plate", "cell_iname"]).copy()
    ctl_all["pk"] = list(zip(ctl_all["rna_plate"].astype(str), ctl_all["cell_iname"].astype(str)))
    ctl_all = ctl_all[ctl_all["pk"].isin(trt_plates)].copy()

    ctl_24 = ctl_all[ctl_all["pert_time"] == 24.0]
    plates_with_24_ctl = set(ctl_24["pk"].unique())
    ctl_fallback = ctl_all[~ctl_all["pk"].isin(plates_with_24_ctl)]
    n_fallback_plates = ctl_fallback["pk"].nunique()
    ctl_use = pd.concat([ctl_24, ctl_fallback], ignore_index=True)
    print(
        f"[A2-v2] CTL wells on 24h plates: {len(ctl_use):,} ({len(ctl_24):,} strict 24h across "
        f"{len(plates_with_24_ctl):,} plates; {len(ctl_fallback):,} fallback across {n_fallback_plates} plates)",
        flush=True,
    )

    # 2. Load ALL matched ctl_vehicle rows (1803 genes) into RAM (~550 MB) for exact outlier rejection + median
    ctl_sid_to_pk = dict(zip(ctl_use["sample_id"].astype(str), ctl_use["pk"]))
    plate_to_idx = {pk: i for i, pk in enumerate(sorted(ctl_use["pk"].unique()))}
    n_plates = len(plate_to_idx)

    ctl_row_list = []
    ctl_pidx_list = []
    for i, sid in enumerate(ctl_cids):
        pk = ctl_sid_to_pk.get(sid)
        if pk is not None:
            ctl_row_list.append(i)
            ctl_pidx_list.append(plate_to_idx[pk])
    ctl_row_arr = np.array(ctl_row_list, dtype=np.int64)
    ctl_pidx_arr = np.array(ctl_pidx_list, dtype=np.int32)

    X_ctl = np.empty((len(ctl_row_arr), n_genes), dtype=np.float32)
    with h5py.File(ctl_path, "r") as f_ctl:
        mat = f_ctl["0/DATA/0/matrix"]
        n_total = mat.shape[0]
        row_to_pos = np.full(n_total, -1, dtype=np.int32)
        row_to_pos[ctl_row_arr] = np.arange(len(ctl_row_arr), dtype=np.int32)
        chunk = 16384
        for s in range(0, n_total, chunk):
            e = min(s + chunk, n_total)
            pos = row_to_pos[s:e]
            mask = pos >= 0
            if not np.any(mask):
                continue
            blk = np.asarray(mat[s:e, :], dtype=np.float32)[mask][:, gctx_cols_sorted][:, inv_sort]
            X_ctl[pos[mask]] = blk
    del row_to_pos
    print(f"[A2-v2] Loaded X_ctl {X_ctl.shape} ({time.time()-t0:.1f}s)", flush=True)

    # Group by plate_idx, reject finite failures + outlier DMSO wells (med_r < 0.85 on 978 LM), compute median
    plate_x0_robust = np.zeros((n_plates, n_genes), dtype=np.float32)
    valid_plate_mask = np.zeros(n_plates, dtype=bool)
    n_wells_rejected = 0
    n_plates_cleaned = 0
    order_p = np.argsort(ctl_pidx_arr, kind="mergesort")
    p_sorted = ctl_pidx_arr[order_p]
    split_pts = np.flatnonzero(np.diff(p_sorted)) + 1
    starts = np.concatenate([[0], split_pts])
    ends = np.concatenate([split_pts, [len(p_sorted)]])

    for st, en in zip(starts, ends):
        pidx = int(p_sorted[st])
        rows = order_p[st:en]
        Xp = X_ctl[rows]
        fin = np.all(np.isfinite(Xp), axis=1)
        Xp = Xp[fin]
        if len(Xp) == 0:
            continue
        valid_plate_mask[pidx] = True
        if len(Xp) >= 3:
            X978 = Xp[:, :978]
            Xc = X978 - X978.mean(axis=1, keepdims=True)
            norms = np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8
            Xn = Xc / norms
            C = Xn @ Xn.T
            np.fill_diagonal(C, np.nan)
            med_r = np.nanmedian(C, axis=1)
            good = med_r >= 0.85
            if int(good.sum()) >= 2 and int((~good).sum()) > 0:
                n_wells_rejected += int((~good).sum())
                n_plates_cleaned += 1
                Xp = Xp[good]
        plate_x0_robust[pidx] = np.median(Xp, axis=0).astype(np.float32)

    del X_ctl
    valid_plate_keys = {pk: idx for pk, idx in plate_to_idx.items() if valid_plate_mask[idx]}
    print(
        f"[A2-v2] Built robust plate medians for {len(valid_plate_keys):,} plates; "
        f"rejected {n_wells_rejected:,} outlier DMSO wells across {n_plates_cleaned:,} plates ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # 3. Filter trt_cp replicates & canonicalize SMILES
    trt_inst["plate_idx"] = [
        valid_plate_keys.get((str(p), str(c)), -1)
        for p, c in zip(trt_inst["rna_plate"], trt_inst["cell_iname"])
    ]
    trt_inst = trt_inst[trt_inst["plate_idx"] >= 0].copy()

    comp = pd.read_csv(RAW / "compoundinfo_beta.txt", sep="\t", usecols=["pert_id", "canonical_smiles"], low_memory=False)
    comp = comp.dropna(subset=["pert_id", "canonical_smiles"]).drop_duplicates(subset=["pert_id"])
    comp = comp[~comp["canonical_smiles"].astype(str).str.strip().isin(["", "restricted", "-666", "nan"])]
    used_perts = set(trt_inst["pert_id"].astype(str))
    comp = comp[comp["pert_id"].astype(str).isin(used_perts)]

    pert_mol_info = {}
    smi_cache = {}
    for pid, smi in zip(comp["pert_id"].astype(str), comp["canonical_smiles"].astype(str)):
        info = smi_cache.get(smi)
        if info is None:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                smi_cache[smi] = False
                continue
            csmi = Chem.MolToSmiles(mol, canonical=True)
            try:
                ik = inchi.MolToInchiKey(mol)
            except Exception:
                smi_cache[smi] = False
                continue
            if not ik or len(ik) < 14:
                smi_cache[smi] = False
                continue
            ik14 = ik[:14]
            try:
                scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or csmi
            except Exception:
                scaf = csmi
            butina = old_butina.get(ik14)
            if butina is None:
                h = hashlib.md5(scaf.encode("utf-8")).hexdigest()[:8]
                butina = f"SCAF_{h}"
            info = (csmi, ik, ik14, scaf, butina)
            smi_cache[smi] = info
        if info:
            pert_mol_info[pid] = info

    trt_inst = trt_inst[trt_inst["pert_id"].astype(str).isin(pert_mol_info)].copy()
    trt_inst["ik14"] = [pert_mol_info[str(p)][2] for p in trt_inst["pert_id"]]
    trt_inst["dose_round"] = np.round(trt_inst["pert_dose"].to_numpy(dtype=np.float64), 6)
    print(f"[A2-v2] Filtered 24h paired valid-SMILES trt_cp replicates: {len(trt_inst):,} ({time.time()-t0:.1f}s)", flush=True)

    # 4. Load siginfo_beta.txt for Broad cc_q75 & tas metadata
    sig = pd.read_csv(
        RAW / "siginfo_beta.txt",
        sep="\t",
        usecols=["cell_iname", "pert_id", "pert_dose", "pert_time", "pert_type", "cc_q75", "tas"],
        low_memory=False,
    )
    sig = sig[(sig["pert_type"] == "trt_cp") & (sig["pert_time"] == 24.0)].copy()
    sig["dose_round"] = np.round(pd.to_numeric(sig["pert_dose"], errors="coerce").fillna(-1.0).to_numpy(), 6)
    sig_agg = sig.groupby(["cell_iname", "pert_id", "dose_round"], as_index=False)[["cc_q75", "tas"]].median()
    sig_qc_map = {
        (str(c), str(p), float(d)): (float(q) if np.isfinite(q) else 0.0, float(t) if np.isfinite(t) else 0.0)
        for c, p, d, q, t in zip(
            sig_agg["cell_iname"], sig_agg["pert_id"], sig_agg["dose_round"], sig_agg["cc_q75"], sig_agg["tas"]
        )
    }
    del sig, sig_agg

    # 5. Split nonkidney vs kidney & map GCTX rows
    trt_inst["is_kidney"] = trt_inst["cell_iname"].astype(str).isin(KIDNEY_CELL_IDS)
    trt_inst["cond_key"] = list(
        zip(trt_inst["cell_iname"].astype(str), trt_inst["ik14"].astype(str), trt_inst["dose_round"].astype(float))
    )

    def build_cond_index(sub_df: pd.DataFrame):
        sub_sorted = sub_df.sort_values(["cell_iname", "ik14", "dose_round", "sample_id"])
        cond_keys = sub_sorted["cond_key"].drop_duplicates().tolist()
        key_to_cid = {k: i for i, k in enumerate(cond_keys)}
        first_df = sub_sorted.drop_duplicates(subset=["cond_key"], keep="first").reset_index(drop=True)
        return key_to_cid, first_df

    nk_sub = trt_inst[~trt_inst["is_kidney"]]
    kd_sub = trt_inst[trt_inst["is_kidney"]]
    nk_key_to_cid, nk_first = build_cond_index(nk_sub)
    kd_key_to_cid, kd_first = build_cond_index(kd_sub)
    n_nk = len(nk_first)
    n_kd = len(kd_first)
    print(f"[A2-v2] Unique conditions: nonkidney={n_nk:,}, kidney={n_kd:,}", flush=True)

    sid_to_info = {}
    for sid, is_k, ck, pidx in zip(
        trt_inst["sample_id"].astype(str),
        trt_inst["is_kidney"].to_numpy(dtype=bool),
        trt_inst["cond_key"],
        trt_inst["plate_idx"].to_numpy(dtype=np.int32),
    ):
        cid = kd_key_to_cid[ck] if is_k else nk_key_to_cid[ck]
        sid_to_info[sid] = (1 if is_k else 0, cid, int(pidx))

    n_trt_rows = len(trt_cids)
    row_cohort = np.full(n_trt_rows, -1, dtype=np.int8)
    row_cid = np.full(n_trt_rows, -1, dtype=np.int32)
    row_pidx = np.full(n_trt_rows, -1, dtype=np.int32)
    nk_expected_cnt = np.zeros(n_nk, dtype=np.int32)
    kd_expected_cnt = np.zeros(n_kd, dtype=np.int32)

    for i, sid in enumerate(trt_cids):
        v = sid_to_info.get(sid)
        if v is not None:
            row_cohort[i] = v[0]
            row_cid[i] = v[1]
            row_pidx[i] = v[2]
            if v[0] == 0:
                nk_expected_cnt[v[1]] += 1
            else:
                kd_expected_cnt[v[1]] += 1
    del sid_to_info

    # Pre-allocate compact MODZ replicate buffers ONLY for K >= 3 conditions (saves RAM & runs in 1 pass!)
    def make_modz_buffers(expected_cnt: np.ndarray, label: str):
        kge3_cids = np.flatnonzero(expected_cnt >= 3).astype(np.int32)
        cid_to_slot = np.full(len(expected_cnt), -1, dtype=np.int32)
        cid_to_slot[kge3_cids] = np.arange(len(kge3_cids), dtype=np.int32)
        cap = expected_cnt[kge3_cids]
        offsets = np.zeros(len(kge3_cids), dtype=np.int64)
        if len(kge3_cids) > 1:
            offsets[1:] = np.cumsum(cap[:-1], dtype=np.int64)
        total_reps = int(cap.sum())
        print(
            f"[A2-v2] {label}: K>=3 conditions={len(kge3_cids):,} ({total_reps:,} reps, "
            f"{total_reps * n_genes * 4 / 1e9:.2f} GB buffer)",
            flush=True,
        )
        buf_dx = np.empty((total_reps, n_genes), dtype=np.float32)
        buf_pidx = np.empty(total_reps, dtype=np.int32)
        fill_cnt = np.zeros(len(kge3_cids), dtype=np.int32)
        return kge3_cids, cid_to_slot, offsets, buf_dx, buf_pidx, fill_cnt

    nk_kge3_cids, nk_cid_to_slot, nk_offsets, nk_buf_dx, nk_buf_pidx, nk_fill = make_modz_buffers(nk_expected_cnt, "nonkidney")
    kd_kge3_cids, kd_cid_to_slot, kd_offsets, kd_buf_dx, kd_buf_pidx, kd_fill = make_modz_buffers(kd_expected_cnt, "kidney")

    # Direct accumulators for K <= 2 (and final output arrays for all K)
    nk_x0_sum = np.zeros((n_nk, 978), dtype=np.float64)
    nk_dx_sum = np.zeros((n_nk, n_genes), dtype=np.float64)
    nk_cnt = np.zeros(n_nk, dtype=np.int32)

    kd_x0_sum = np.zeros((n_kd, 978), dtype=np.float64)
    kd_dx_sum = np.zeros((n_kd, n_genes), dtype=np.float64)
    kd_cnt = np.zeros(n_kd, dtype=np.int32)

    # 6. Single-pass stream-read of trt_cp GCTX
    print(f"[A2-v2] Single-pass streaming trt_cp GCTX ({n_trt_rows:,} rows)...", flush=True)
    with h5py.File(trt_path, "r") as f_trt:
        mat = f_trt["0/DATA/0/matrix"]
        chunk = 16384
        for s in range(0, n_trt_rows, chunk):
            e = min(s + chunk, n_trt_rows)
            coh = row_cohort[s:e]
            mask = coh >= 0
            if not np.any(mask):
                continue
            blk = np.asarray(mat[s:e, :], dtype=np.float32)[mask][:, gctx_cols_sorted][:, inv_sort]
            cids = row_cid[s:e][mask]
            pidxs = row_pidx[s:e][mask]
            cohs = coh[mask]

            fin = np.all(np.isfinite(blk), axis=1)
            if not np.all(fin):
                blk = blk[fin]
                cids = cids[fin]
                pidxs = pidxs[fin]
                cohs = cohs[fin]

            x0_blk = plate_x0_robust[pidxs]
            dx_blk = blk - x0_blk

            for target_coh, cid_to_slot, offsets, buf_dx, buf_pidx, fill_cnt, x0_sum, dx_sum, cnt_arr in [
                (0, nk_cid_to_slot, nk_offsets, nk_buf_dx, nk_buf_pidx, nk_fill, nk_x0_sum, nk_dx_sum, nk_cnt),
                (1, kd_cid_to_slot, kd_offsets, kd_buf_dx, kd_buf_pidx, kd_fill, kd_x0_sum, kd_dx_sum, kd_cnt),
            ]:
                cm = cohs == target_coh
                if not np.any(cm):
                    continue
                c_sub = cids[cm]
                p_sub = pidxs[cm]
                dx_sub = dx_blk[cm]
                x0_sub = x0_blk[cm, :978]
                slots = cid_to_slot[c_sub]

                small_m = slots < 0
                if np.any(small_m):
                    np.add.at(x0_sum, c_sub[small_m], x0_sub[small_m])
                    np.add.at(dx_sum, c_sub[small_m], dx_sub[small_m])
                    np.add.at(cnt_arr, c_sub[small_m], 1)

                big_idx = np.flatnonzero(~small_m)
                for bi in big_idx:
                    sl = int(slots[bi])
                    pos = int(offsets[sl] + fill_cnt[sl])
                    buf_dx[pos] = dx_sub[bi]
                    buf_pidx[pos] = p_sub[bi]
                    fill_cnt[sl] += 1

            if (s // chunk) % 15 == 0 or e == n_trt_rows:
                print(f"  [stream] {e:,}/{n_trt_rows:,} rows ({100.0*e/n_trt_rows:.1f}%, {time.time()-t0:.1f}s)", flush=True)

    # 7. Finalize K <= 2 (equal mean) + K >= 3 (MODZ) & save both cohorts
    plate_x0_978 = plate_x0_robust[:, :978].copy()

    def finalize_cohort(
        name: str,
        first_df: pd.DataFrame,
        x0_sum: np.ndarray,
        dx_sum: np.ndarray,
        cnt: np.ndarray,
        kge3_cids: np.ndarray,
        offsets: np.ndarray,
        buf_dx: np.ndarray,
        buf_pidx: np.ndarray,
        fill_cnt: np.ndarray,
        is_kid: bool,
    ):
        n_cond = len(first_df)
        x0_978 = np.zeros((n_cond, 978), dtype=np.float32)
        dx_1803 = np.zeros((n_cond, n_genes), dtype=np.float32)
        emp_q75 = np.zeros(n_cond, dtype=np.float32)

        # K <= 2 rows
        small_valid = cnt > 0
        if np.any(small_valid):
            x0_978[small_valid] = (x0_sum[small_valid] / cnt[small_valid, None]).astype(np.float32)
            dx_1803[small_valid] = (dx_sum[small_valid] / cnt[small_valid, None]).astype(np.float32)

        # K >= 3 rows via exact MODZ
        t_modz = time.time()
        n_modz = compute_modz_aggregate(
            buf_dx, buf_pidx, offsets, fill_cnt, plate_x0_978, x0_978, dx_1803, cnt, emp_q75, kge3_cids
        )
        print(f"  [{name}] MODZ aggregated {n_modz:,} K>=3 conditions in {time.time()-t_modz:.1f}s", flush=True)

        valid = cnt > 0
        if not np.all(valid):
            print(f"  [{name}] Dropping {int((~valid).sum())} conditions with 0 finite rows", flush=True)
        first_df = first_df.loc[valid].reset_index(drop=True)
        cnt_v = cnt[valid]
        x0_978 = x0_978[valid]
        dx_1803 = dx_1803[valid]
        emp_q75_v = emp_q75[valid]

        assert np.all(np.isfinite(x0_978))
        assert np.all(np.isfinite(dx_1803))

        dx_978 = dx_1803[:, :978].copy()
        dx_2113 = np.zeros((len(first_df), 2113), dtype=np.float32)
        dx_2113[:, core_pos] = dx_1803

        rows = []
        for idx_r, r in first_df.iterrows():
            cid_str = str(r["cell_iname"])
            pid_str = str(r["pert_id"])
            dose = float(r["pert_dose"])
            d_rnd = float(r["dose_round"])
            csmi, ik, ik14, scaf, butina = pert_mol_info[pid_str]
            cm = cell_meta.get(cid_str, {})
            ctype = str(cm.get("cell_type", "Unknown"))
            lineage = str(cm.get("cell_lineage", "Unknown"))
            is_cancer = ctype.lower() != "normal"
            qc_val, tas_val = sig_qc_map.get((cid_str, pid_str, d_rnd), (0.0, 0.0))
            rows.append({
                "sample_id": f"LINCS2020_LINCS_CELL_{cid_str}_{ik14}_{dose:g}uM_24h",
                "data_tier": "tier1",
                "study_id": "LINCS2020",
                "plate_or_batch_id": f"{cid_str}::{r['rna_plate']}",
                "control_sample_id": f"DMSO_MEDIAN_CLEAN_{cid_str}::{r['rna_plate']}",
                "cell_id": cid_str,
                "cell_rrid": f"LINCS_CELL_{cid_str}",
                "cell_parent_id": f"LINCS_CELL_{cid_str}",
                "cell_type": ctype,
                "lineage": lineage,
                "species": "Homo sapiens",
                "is_kidney": bool(is_kid),
                "is_cancer": bool(is_cancer),
                "assay_type": "l1000_l3_modz",
                "background_stimulus": "basal",
                "differentiation_state": "NA",
                "inchikey": ik,
                "inchikey_14": ik14,
                "canonical_smiles": csmi,
                "murcko_scaffold": scaf,
                "butina_cluster": butina,
                "dose_uM": dose,
                "log10_dose": float(np.log10(max(dose, 0.0) + 1.0)),
                "time_h": 24.0,
                "n_replicates_or_cells": int(cnt_v[idx_r]),
                "qc_replicate_corr": float(qc_val),
                "emp_modz_cc_q75": float(emp_q75_v[idx_r]),
                "tas": float(tas_val),
                "cytotoxicity_flag": False,
                "source_accession": "CMap_LINCS2020_Level3_BroadS3",
                "license": "NIH-Open",
                "split_fold": "pretrain",
            })
        obs_df = pd.DataFrame(rows)
        obs_df.to_parquet(OUT_DIR / f"lincs_{name}_obs.parquet", index=False)
        np.save(OUT_DIR / f"lincs_{name}_X0_l3_978.npy", x0_978)
        np.save(OUT_DIR / f"lincs_{name}_deltaX_978.npy", dx_978)
        np.save(OUT_DIR / f"lincs_{name}_deltaX_2113.npy", dx_2113)

        summary = {
            "rows": int(len(obs_df)),
            "unique_cells": int(obs_df["cell_id"].nunique()),
            "unique_drugs_ik14": int(obs_df["inchikey_14"].nunique()),
            "unique_canonical_smiles": int(obs_df["canonical_smiles"].nunique()),
            "n_modz_kge3": int(n_modz),
            "X0_l3_978_min_max_mean": [round(float(x0_978.min()), 4), round(float(x0_978.max()), 4), round(float(x0_978.mean()), 4)],
            "deltaX_978_min_max_std": [round(float(dx_978.min()), 4), round(float(dx_978.max()), 4), round(float(dx_978.std()), 4)],
            "qc_replicate_corr_ge_0.2_frac": round(float((obs_df["qc_replicate_corr"] >= 0.2).mean()), 4),
            "emp_modz_cc_q75_ge_0.2_frac": round(float((obs_df["emp_modz_cc_q75"] >= 0.2).mean()), 4),
        }
        print(
            f"[A2-v2] Saved lincs_{name}: {summary['rows']:,} rows, MODZ K>=3={n_modz:,}, "
            f"dX_std={summary['deltaX_978_min_max_std'][2]}",
            flush=True,
        )
        return summary

    nk_sum = finalize_cohort(
        "nonkidney", nk_first, nk_x0_sum, nk_dx_sum, nk_cnt,
        nk_kge3_cids, nk_offsets, nk_buf_dx, nk_buf_pidx, nk_fill, False,
    )
    del nk_buf_dx, nk_buf_pidx
    kd_sum = finalize_cohort(
        "kidney", kd_first, kd_x0_sum, kd_dx_sum, kd_cnt,
        kd_kge3_cids, kd_offsets, kd_buf_dx, kd_buf_pidx, kd_fill, True,
    )
    del kd_buf_dx, kd_buf_pidx

    for fname in ["core_gene_space.parquet", "decoupler_progeny.parquet",
                  "l1000_loss_mask.npy", "l1000_soft_loss_mask.npy"]:
        shutil.copy2(OLD_CLEAN / fname, OUT_DIR / fname)

    full_summary = {
        "protocol": "Path_A2_v2_Robust_DMSO_Median_and_MODZ_LINCS2020_Level3",
        "pairing_upgrades": {
            "strict_24h_ctl_vehicle": True,
            "fallback_non24h_ctl_plates": int(n_fallback_plates),
            "dmso_outlier_rejection_med_r_lt": 0.85,
            "dmso_wells_rejected": int(n_wells_rejected),
            "dmso_plates_cleaned": int(n_plates_cleaned),
            "dmso_aggregator": "gene_wise_median",
            "replicate_aggregator": "MODZ_clipped_0.01_on_978_LM_for_Kge3",
            "within_plate_deltaX_first": True,
        },
        "clean_total_rows": int(nk_sum["rows"] + kd_sum["rows"]),
        "nonkidney": nk_sum,
        "kidney": kd_sum,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(OUT_DIR / "cleaning_summary.json", "w") as f:
        json.dump(full_summary, f, indent=2)
    print(f"[A2-v2] ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
