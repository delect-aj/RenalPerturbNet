"""Tier 1: CMap LINCS 2020 Level 3 same-plate DMSO pairing, QC, and MODZ consensus builder.

Reads instinfo_beta.txt, siginfo_beta.txt, cellinfo_beta.txt, geneinfo_beta.txt, and
standardized_compounds.parquet, pairs trt_cp instances with same-(cell_iname, plate)
ctl_vehicle DMSO controls, filters to 2h..72h (preserving 6h & 24h), attaches Level 5
QC metadata (tas, cc_q75, is_exemplar_sig) without hard-thresholding TAS in training,
and extracts Level 3 log2 expression + delta_X = X_pert - X_DMSO_median + MODZ consensus.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess.chem_standardize import convert_dose_to_uM
from preprocess.schema import standardize_obs_df, validate_obs_df

NON_CANCER_CELLS = {
    "HA1E", "MCF10A", "BJ", "WI38", "FIBRNPC", "ASC", "NPC", "NEU",
    "PHH", "HUVEC", "SKB", "NKDBA", "HEKTE", "1HAE", "AALE", "SHSY5Y"
}
# Explicit Cellosaurus RRID overrides where cellinfo_beta lacks cellosaurus_id
CELL_RRID_OVERRIDES = {
    "HA1E": "CVCL_4366",
    "HEK293": "CVCL_0045",
    "HEK293T": "CVCL_0063",
    "MCF10A": "CVCL_0598",
    "BJ": "CVCL_3653",
    "WI38": "CVCL_0579",
    "HUVEC": "CVCL_2959",
    "A549": "CVCL_0023",
    "MCF7": "CVCL_0031",
    "PC3": "CVCL_0035",
    "HT29": "CVCL_0320",
    "HEPG2": "CVCL_0027",
    "THP1": "CVCL_0006",
}
CELL_PARENT_MAP = {
    "CVCL_0063": "CVCL_0045",  # HEK293T -> HEK293 parent
    "CVCL_4366": "CVCL_4366",  # HA1E
}


def decode_arr(arr) -> np.ndarray:
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in arr])


def parse_time_h(val: str) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s.endswith("h"):
        try:
            return float(s[:-1].strip())
        except Exception:
            return np.nan
    try:
        return float(s)
    except Exception:
        return np.nan


def build_pairing_metadata(raw_dir: Path, chem_path: Path, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    chem = pd.read_parquet(chem_path)
    chem_lincs = (
        chem[chem["source"] == "LINCS2020"]
        .drop_duplicates(subset=["source_compound_id"])
        .set_index("source_compound_id")
    )

    cell_df = pd.read_csv(raw_dir / "cellinfo_beta.txt", sep="\t", dtype=str)
    cell_df = cell_df.drop_duplicates(subset=["cell_iname"]).set_index("cell_iname")

    inst_cols = [
        "sample_id", "pert_id", "cmap_name", "pert_type", "cell_iname",
        "pert_dose", "pert_dose_unit", "pert_time", "pert_time_unit", "pert_itime",
        "rna_plate", "det_plate", "qc_pass", "failure_mode", "project_code",
    ]
    inst = pd.read_csv(raw_dir / "instinfo_beta.txt", sep="\t", dtype=str, usecols=lambda c: c in inst_cols, low_memory=False)
    print(f"[LINCS] Loaded instinfo_beta: {len(inst):,} rows", flush=True)

    # 1. Identify valid DMSO ctl_vehicle instances (prefer qc_pass == '1')
    ctl = inst[(inst["pert_type"] == "ctl_vehicle") & (inst["cmap_name"] == "DMSO")].copy()
    ctl["qc_ok"] = ctl["qc_pass"].astype(str).isin(["1", "1.0", "True", "true"])
    ctl = ctl[ctl["qc_ok"]].copy()
    ctl["time_h"] = pd.to_numeric(ctl["pert_time"], errors="coerce")
    ctl["match_plate"] = ctl["rna_plate"].fillna(ctl["det_plate"]).astype(str)

    # Index controls by (cell_iname, rna_plate) and fallback (cell_iname, det_plate)
    ctl_by_rna = defaultdict(list)
    ctl_by_det = defaultdict(list)
    for sid, cell, rp, dp in zip(ctl["sample_id"], ctl["cell_iname"], ctl["rna_plate"].fillna(""), ctl["det_plate"].fillna("")):
        if rp:
            ctl_by_rna[(cell, rp)].append(sid)
        if dp:
            ctl_by_det[(cell, dp)].append(sid)

    # 2. Filter trt_cp instances
    cp = inst[inst["pert_type"] == "trt_cp"].copy()
    print(f"[LINCS] trt_cp raw instances: {len(cp):,}", flush=True)

    # Time window: keep 2h..72h (mainstream 6h and 24h; drop <2h or >72h)
    cp["time_h"] = pd.to_numeric(cp["pert_time"], errors="coerce")
    cp = cp[cp["time_h"].notna() & (cp["time_h"] >= 2.0) & (cp["time_h"] <= 72.0)].copy()
    cp["is_24h_standard"] = cp["time_h"] == 24.0
    print(f"[LINCS] After time filter (2h..72h): {len(cp):,}", flush=True)

    # Chemical domain filter (must exist in standardized_compounds.parquet)
    cp = cp[cp["pert_id"].isin(chem_lincs.index)].copy()
    cp["mol_wt"] = cp["pert_id"].map(chem_lincs["mol_wt"]).astype(float)
    cp["inchikey"] = cp["pert_id"].map(chem_lincs["inchikey"])
    cp["inchikey_14"] = cp["pert_id"].map(chem_lincs["inchikey_14"])
    cp["canonical_smiles"] = cp["pert_id"].map(chem_lincs["canonical_smiles"])
    cp["murcko_scaffold"] = cp["pert_id"].map(chem_lincs["murcko_scaffold"])
    cp["butina_cluster"] = cp["pert_id"].map(chem_lincs["butina_cluster"])

    # Dose conversion to uM
    doses = pd.to_numeric(cp["pert_dose"], errors="coerce").to_numpy()
    units = cp["pert_dose_unit"].fillna("").astype(str).tolist()
    mws = cp["mol_wt"].to_numpy()
    dose_um = np.full(len(cp), np.nan, dtype=np.float64)
    log10_dose = np.full(len(cp), np.nan, dtype=np.float64)
    for i, (dv, un, mw) in enumerate(zip(doses, units, mws)):
        du, ld = convert_dose_to_uM(dv, un, mw)
        dose_um[i] = du
        log10_dose[i] = ld
    cp["dose_uM"] = dose_um
    cp["log10_dose"] = log10_dose
    cp = cp[cp["dose_uM"].notna() & (cp["dose_uM"] > 0)].copy()
    print(f"[LINCS] After chemical + dose_uM filter: {len(cp):,}", flush=True)

    # Same-plate DMSO pairing: prioritize (cell_iname, rna_plate), fallback (cell_iname, det_plate)
    matched_ctl_ids = []
    matched_plate_key = []
    keep_mask = np.zeros(len(cp), dtype=bool)
    for i, (cell, rp, dp) in enumerate(zip(cp["cell_iname"].fillna(""), cp["rna_plate"].fillna(""), cp["det_plate"].fillna(""))):
        if rp and (cell, rp) in ctl_by_rna:
            keep_mask[i] = True
            matched_ctl_ids.append("|".join(ctl_by_rna[(cell, rp)]))
            matched_plate_key.append(f"{cell}::{rp}")
        elif dp and (cell, dp) in ctl_by_det:
            keep_mask[i] = True
            matched_ctl_ids.append("|".join(ctl_by_det[(cell, dp)]))
            matched_plate_key.append(f"{cell}::{dp}")
    cp = cp[keep_mask].copy().reset_index(drop=True)
    cp["matched_ctl_sample_ids"] = matched_ctl_ids
    cp["ctl_group_key"] = matched_plate_key
    print(f"[LINCS] After strict same-plate DMSO pairing: {len(cp):,} instances across {cp['ctl_group_key'].nunique():,} plate-cell groups", flush=True)

    # Attach Level 5 QC metadata (tas, cc_q75, is_exemplar_sig) via distil_ids -> sample_id
    sig_cols = ["sig_id", "distil_ids", "tas", "cc_q75", "is_exemplar_sig", "pert_type"]
    sig = pd.read_csv(raw_dir / "siginfo_beta.txt", sep="\t", dtype=str, usecols=lambda c: c in sig_cols, low_memory=False)
    sig = sig[sig["pert_type"] == "trt_cp"].copy()
    sig["tas"] = pd.to_numeric(sig["tas"], errors="coerce")
    sig["cc_q75"] = pd.to_numeric(sig["cc_q75"], errors="coerce")
    sig["is_exemplar_sig"] = sig["is_exemplar_sig"].astype(str).isin(["1", "1.0", "True", "true"])
    # Explode distil_ids to map each instance sample_id to its Level 5 signature QC
    sig_exp = sig[["sig_id", "distil_ids", "tas", "cc_q75", "is_exemplar_sig"]].dropna(subset=["distil_ids"]).copy()
    sig_exp["sample_id"] = sig_exp["distil_ids"].str.split("|")
    sig_exp = sig_exp.explode("sample_id").drop(columns=["distil_ids"]).drop_duplicates(subset=["sample_id"])
    cp = cp.merge(sig_exp, on="sample_id", how="left")

    # Cellosaurus RRID, lineage, non-cancer flag
    def get_rrid(c):
        if c in CELL_RRID_OVERRIDES:
            return CELL_RRID_OVERRIDES[c]
        if c in cell_df.index:
            val = cell_df.loc[c, "cellosaurus_id"]
            if pd.notna(val) and str(val).startswith("CVCL_"):
                return str(val).strip()
        return f"LINCS_CELL_{c}"

    def get_lineage(c):
        if c in cell_df.index:
            val = cell_df.loc[c, "cell_lineage"]
            if pd.notna(val) and str(val).strip() not in ("", "unknown", '""'):
                return str(val).strip().title()
        return "Unknown"

    def get_is_cancer(c):
        if c in NON_CANCER_CELLS:
            return False
        if c in cell_df.index:
            ct = str(cell_df.loc[c, "cell_type"]).strip().lower()
            if ct == "normal":
                return False
        return True

    cp["cell_rrid"] = cp["cell_iname"].map(get_rrid)
    cp["cell_parent_id"] = cp["cell_rrid"].map(lambda r: CELL_PARENT_MAP.get(r, r))
    cp["lineage"] = cp["cell_iname"].map(get_lineage)
    cp["is_cancer"] = cp["cell_iname"].map(get_is_cancer)
    cp["is_kidney"] = cp["lineage"].str.lower().str.contains("kidney") | cp["cell_iname"].isin(["HA1E", "HEKTE", "HEK293", "HEK293T", "NKDBA", "A498", "786O", "ACHN", "CAKI1"])

    cp.to_parquet(out_dir / "l1000_paired_instances_meta.parquet", index=False)
    ctl.to_parquet(out_dir / "l1000_ctl_dmso_meta.parquet", index=False)
    print(f"[LINCS] Saved pairing metadata in {time.time()-t0:.1f}s -> {out_dir / 'l1000_paired_instances_meta.parquet'}")
    print(f"[LINCS] Summary: non-cancer instances={(~cp['is_cancer']).sum():,}, kidney instances={cp['is_kidney'].sum():,}, unique inchikey_14={cp['inchikey_14'].nunique():,}")
    return cp, ctl


def extract_level3_and_modz(raw_dir: Path, out_dir: Path) -> None:
    """Extract Level 3 matrices once level3_beta_ctl & level3_beta_trt_cp GCTX files are ready."""
    ctl_gctx = raw_dir / "level3_beta_ctl_n188708x12328.gctx"
    cp_gctx = raw_dir / "level3_beta_trt_cp_n1805898x12328.gctx"
    if not ctl_gctx.exists() or not cp_gctx.exists():
        raise FileNotFoundError("Level 3 GCTX files not finished downloading yet.")
    if ctl_gctx.with_suffix(".gctx.aria2").exists() or cp_gctx.with_suffix(".gctx.aria2").exists():
        raise RuntimeError("Level 3 GCTX download still in progress (.aria2 control file exists).")

    cp_meta = pd.read_parquet(out_dir / "l1000_paired_instances_meta.parquet")
    ctl_meta = pd.read_parquet(out_dir / "l1000_ctl_dmso_meta.parquet")
    geneinfo = pd.read_csv(raw_dir / "geneinfo_beta.txt", sep="\t", dtype=str)
    lm_genes = set(geneinfo.loc[geneinfo["feature_space"] == "landmark", "gene_id"].astype(str))

    # 1. Read CTL GCTX and compute per-(ctl_group_key) DMSO median X0
    with h5py.File(ctl_gctx, "r") as fh:
        ctl_cols = decode_arr(fh["/0/META/COL/id"][:])
        row_ids = decode_arr(fh["/0/META/ROW/id"][:])
        ds = fh["/0/DATA/0/matrix"]
        sig_first = ds.shape[0] == len(ctl_cols)
        ctl_col_map = {sid: i for i, sid in enumerate(ctl_cols)}

        lm_idx = np.array([i for i, g in enumerate(row_ids) if g in lm_genes], dtype=np.int64)
        # Load all needed DMSO control columns
        needed_sids = sorted({sid for s in cp_meta["matched_ctl_sample_ids"] for sid in s.split("|") if sid in ctl_col_map})
        needed_idx = np.array([ctl_col_map[sid] for sid in needed_sids], dtype=np.int64)
        order = np.argsort(needed_idx)
        sorted_sids = [needed_sids[i] for i in order]
        sorted_idx = needed_idx[order]

        print(f"[LINCS] Reading {len(sorted_idx):,} DMSO control Level 3 profiles...", flush=True)
        ctl_mat = np.empty((len(sorted_idx), len(row_ids)), dtype=np.float32)
        blk = 4096
        for start in range(0, len(sorted_idx), blk):
            sl = sorted_idx[start:start + blk]
            sub = ds[sl, :] if sig_first else ds[:, sl].T
            ctl_mat[start:start + len(sl)] = sub

    ctl_row_lookup = {sid: i for i, sid in enumerate(sorted_sids)}
    # Compute group median X0
    group_x0 = {}
    for gkey, grp in cp_meta.groupby("ctl_group_key", sort=False):
        sids = [s for s in grp["matched_ctl_sample_ids"].iloc[0].split("|") if s in ctl_row_lookup]
        if sids:
            idx = [ctl_row_lookup[s] for s in sids]
            group_x0[gkey] = np.median(ctl_mat[idx], axis=0).astype(np.float32)

    group_keys = sorted(group_x0.keys())
    group_key_to_idx = {k: i for i, k in enumerate(group_keys)}
    x0_matrix = np.vstack([group_x0[k] for k in group_keys]).astype(np.float32)
    np.save(out_dir / "l1000_plate_dmso_x0.npy", x0_matrix)
    pd.DataFrame({"ctl_group_key": group_keys, "x0_row_idx": np.arange(len(group_keys))}).to_parquet(
        out_dir / "l1000_plate_dmso_x0_index.parquet", index=False
    )

    # 2. Extract trt_cp Level 3 profiles, UniCure low-info QC (>50% of 978 landmark < 1), compute delta_X
    cp_meta = cp_meta[cp_meta["ctl_group_key"].isin(group_key_to_idx)].copy()
    with h5py.File(cp_gctx, "r") as fh:
        cp_cols = decode_arr(fh["/0/META/COL/id"][:])
        cp_col_map = {sid: i for i, sid in enumerate(cp_cols)}
        cp_meta["gctx_col_idx"] = cp_meta["sample_id"].map(cp_col_map)
        cp_meta = cp_meta[cp_meta["gctx_col_idx"].notna()].copy()
        cp_meta["gctx_col_idx"] = cp_meta["gctx_col_idx"].astype(np.int64)
        cp_meta = cp_meta.sort_values("gctx_col_idx", kind="mergesort").reset_index(drop=True)

        ds = fh["/0/DATA/0/matrix"]
        sig_first = ds.shape[0] == len(cp_cols)
        n_inst = len(cp_meta)
        n_genes = len(row_ids)
        dx_tmp = out_dir / "l1000_l3_inst_deltaX.tmp.npy"
        mm_dx = np.lib.format.open_memmap(dx_tmp, mode="w+", dtype=np.float32, shape=(n_inst, n_genes))

        low_info_mask = np.zeros(n_inst, dtype=bool)
        cols_idx = cp_meta["gctx_col_idx"].to_numpy()
        gkeys_arr = cp_meta["ctl_group_key"].map(group_key_to_idx).to_numpy()
        blk = 4096
        for start in range(0, n_inst, blk):
            end = min(start + blk, n_inst)
            sl = cols_idx[start:end]
            x_pert = (ds[sl, :] if sig_first else ds[:, sl].T).astype(np.float32)
            # UniCure QC: drop if >50% of 978 landmark genes < 1.0
            frac_low = np.mean(x_pert[:, lm_idx] < 1.0, axis=1)
            low_info_mask[start:end] = frac_low > 0.5
            x0_blk = x0_matrix[gkeys_arr[start:end]]
            mm_dx[start:end] = x_pert - x0_blk
            if (start // blk) % 40 == 0:
                print(f"[LINCS] Extracted {end:,}/{n_inst:,} instances...", flush=True)
        del mm_dx

    # Filter out low-info instances cleanly
    keep = ~low_info_mask
    print(f"[LINCS] UniCure low-info QC removed {int(low_info_mask.sum()):,} instances, kept {int(keep.sum()):,}", flush=True)
    cp_clean = cp_meta[keep].copy().reset_index(drop=True)
    cp_clean["inst_dx_row_idx"] = np.flatnonzero(keep)
    cp_clean["x0_row_idx"] = cp_clean["ctl_group_key"].map(group_key_to_idx).astype(np.int32)
    cp_clean.to_parquet(out_dir / "l1000_l3_unaggregated_meta.parquet", index=False)
    dx_tmp.replace(out_dir / "l1000_l3_inst_deltaX.npy")

    # 3. MODZ correlation-weighted consensus per (cell_rrid, inchikey_14, dose_uM, time_h)
    dx_mm = np.load(out_dir / "l1000_l3_inst_deltaX.npy", mmap_mode="r")
    grp_cols = ["cell_rrid", "inchikey_14", "dose_uM", "time_h"]
    grouped = cp_clean.groupby(grp_cols, sort=False)
    n_cons = len(grouped)
    cons_dx = np.empty((n_cons, n_genes), dtype=np.float32)
    cons_x0 = np.empty((n_cons, n_genes), dtype=np.float32)
    obs_records = []

    for ci, ((rrid, ik14, dose, th), grp) in enumerate(grouped):
        rows = grp["inst_dx_row_idx"].to_numpy()
        x0_rows = grp["x0_row_idx"].to_numpy()
        sub = np.asarray(dx_mm[rows], dtype=np.float32)
        if len(rows) == 1:
            cons_dx[ci] = sub[0]
            rep_corr = np.nan
        elif len(rows) == 2:
            cons_dx[ci] = 0.5 * (sub[0] + sub[1])
            c = np.corrcoef(sub[0, lm_idx], sub[1, lm_idx])[0, 1]
            rep_corr = float(c) if np.isfinite(c) else np.nan
        else:
            # CMap MODZ correlation weighting on landmark genes
            lm_sub = sub[:, lm_idx]
            corr_mat = np.corrcoef(lm_sub)
            np.fill_diagonal(corr_mat, np.nan)
            mean_corrs = np.nanmean(np.clip(corr_mat, 0.0, 1.0), axis=1)
            weights = np.clip(mean_corrs, 0.01, None)
            weights = weights / weights.sum()
            cons_dx[ci] = (weights[:, None] * sub).sum(axis=0)
            rep_corr = float(np.nanmedian(corr_mat)) if np.isfinite(np.nanmedian(corr_mat)) else np.nan
        cons_x0[ci] = np.mean(x0_matrix[x0_rows], axis=0)

        first = grp.iloc[0]
        cc_q75 = pd.to_numeric(grp["cc_q75"], errors="coerce").median()
        tas_val = pd.to_numeric(grp["tas"], errors="coerce").median()
        qc_corr = float(cc_q75) if pd.notna(cc_q75) else rep_corr
        obs_records.append({
            "sample_id": f"LINCS2020_{rrid}_{ik14}_{dose:.6g}uM_{th:.4g}h",
            "data_tier": "tier1",
            "study_id": "LINCS2020",
            "plate_or_batch_id": "|".join(sorted(set(grp["ctl_group_key"].astype(str)))[:5]),
            "control_sample_id": f"DMSO_MEDIAN_{first['ctl_group_key']}",
            "cell_id": str(first["cell_iname"]),
            "cell_rrid": str(rrid),
            "cell_parent_id": str(first["cell_parent_id"]),
            "cell_type": str(first["lineage"]),
            "lineage": str(first["lineage"]),
            "species": "Homo sapiens",
            "is_kidney": bool(first["is_kidney"]),
            "is_cancer": bool(first["is_cancer"]),
            "assay_type": "l1000_l3",
            "background_stimulus": "basal",
            "differentiation_state": "NA",
            "inchikey": str(first["inchikey"]),
            "inchikey_14": str(ik14),
            "canonical_smiles": str(first["canonical_smiles"]),
            "murcko_scaffold": str(first["murcko_scaffold"]),
            "butina_cluster": str(first["butina_cluster"]),
            "dose_uM": float(dose),
            "log10_dose": float(first["log10_dose"]),
            "time_h": float(th),
            "n_replicates_or_cells": int(len(rows)),
            "qc_replicate_corr": qc_corr,
            "tas": float(tas_val) if pd.notna(tas_val) else np.nan,
            "cytotoxicity_flag": False,
            "source_accession": "CMap_LINCS2020_Level3",
            "license": "NIH-Open",
            "split_fold": "pretrain",
        })

    np.save(out_dir / "l1000_l3_modz_deltaX.npy", cons_dx)
    np.save(out_dir / "l1000_l3_modz_X0.npy", cons_x0)
    obs_df = standardize_obs_df(pd.DataFrame(obs_records))
    summary = validate_obs_df(obs_df)
    obs_df.to_parquet(out_dir / "l1000_l3_modz_obs.parquet", index=False)
    pd.DataFrame({"gene_id": row_ids}).to_parquet(out_dir / "l1000_l3_genes.parquet", index=False)
    print(f"[LINCS] Saved MODZ consensus ({n_cons:,} conditions x {n_genes} genes): {summary}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-meta-only", action="store_true")
    ap.add_argument("--raw-dir", default="/public/home/dongb/RenalPerturbNet/data/raw/lincs2020")
    ap.add_argument("--chem-path", default="/public/home/dongb/RenalPerturbNet/data/interim/chem/standardized_compounds.parquet")
    ap.add_argument("--out-dir", default="/public/home/dongb/RenalPerturbNet/data/interim/tier1_lincs2020")
    args = ap.parse_args()
    build_pairing_metadata(Path(args.raw_dir), Path(args.chem_path), Path(args.out_dir))
    if not args.prepare_meta_only:
        extract_level3_and_modz(Path(args.raw_dir), Path(args.out_dir))
