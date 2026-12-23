#!/usr/bin/env python3
"""Align GSE92743 (L1000 <-> RNA-seq) and GTEx v8 TPM by exact same-tube GTEX-SM IDs for 2,113 renal genes."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

RAW_DIR = Path("/home/dongbiao/RenalPerturbNet/data/raw/gse92743_gtex")
PROC_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/gse92743_gtex_paired")
CORE_PARQUET = Path("/home/dongbiao/RenalPerturbNet/data/processed/lincs_clean/core_gene_space.parquet")
SB_SPLITS = Path("/home/dongbiao/RenalPerturbNet/RenCure/splits/stage_b_gene_holdout.npz")


def decode_str_arr(arr) -> list[str]:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in arr]


def build_hgnc_lookup(hgnc_path: Path):
    usecols = ["symbol", "alias_symbol", "prev_symbol", "entrez_id", "ensembl_gene_id"]
    hgnc = pd.read_csv(hgnc_path, sep="\t", usecols=usecols, dtype=str, low_memory=False)
    sym_to_row = {}
    prev_to_rows = {}
    alias_to_rows = {}

    for idx, row in hgnc.iterrows():
        s = str(row["symbol"]).strip() if pd.notna(row["symbol"]) else ""
        if s:
            sym_to_row[s] = row
        if pd.notna(row["prev_symbol"]):
            for p in str(row["prev_symbol"]).split("|"):
                p = p.strip().strip('"')
                if p:
                    prev_to_rows.setdefault(p, []).append(row)
        if pd.notna(row["alias_symbol"]):
            for a in str(row["alias_symbol"]).split("|"):
                a = a.strip().strip('"')
                if a:
                    alias_to_rows.setdefault(a, []).append(row)
    return sym_to_row, prev_to_rows, alias_to_rows


def resolve_core_genes(core: pd.DataFrame, hgnc_path: Path):
    sym_to_row, prev_to_rows, alias_to_rows = build_hgnc_lookup(hgnc_path)
    resolved = []
    for _, r in core.iterrows():
        sym = str(r["gene_symbol"]).strip()
        hrow = sym_to_row.get(sym)
        if hrow is None and sym in prev_to_rows and len(prev_to_rows[sym]) == 1:
            hrow = prev_to_rows[sym][0]
        if hrow is None and sym in alias_to_rows and len(alias_to_rows[sym]) == 1:
            hrow = alias_to_rows[sym][0]

        entrez = ""
        ensembl = ""
        cands = [sym]
        if hrow is not None:
            if pd.notna(hrow["entrez_id"]):
                entrez = str(hrow["entrez_id"]).split(".")[0].strip()
            if pd.notna(hrow["ensembl_gene_id"]):
                ensembl = str(hrow["ensembl_gene_id"]).strip()
            cands.append(str(hrow["symbol"]).strip())
            if pd.notna(hrow["prev_symbol"]):
                cands.extend([x.strip().strip('"') for x in str(hrow["prev_symbol"]).split("|") if x.strip()])
            if pd.notna(hrow["alias_symbol"]):
                cands.extend([x.strip().strip('"') for x in str(hrow["alias_symbol"]).split("|") if x.strip()])

        seen = []
        for c in cands:
            if c and c not in seen:
                seen.append(c)
        resolved.append({
            "gene_symbol": sym,
            "lincs_feature_space": str(r["lincs_feature_space"]),
            "entrez_id": entrez,
            "ensembl_id": ensembl,
            "candidates": seen,
        })
    return resolved


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    core = pd.read_parquet(CORE_PARQUET)
    sb_sp = np.load(SB_SPLITS)
    inst = pd.read_csv(RAW_DIR / "GSE92743_Broad_GTEx_inst_info.txt", sep="\t")
    ginfo = pd.read_csv(RAW_DIR / "GSE92743_Broad_GTEx_gene_info.txt", sep="\t")
    ginfo["pr_gene_id"] = ginfo["pr_gene_id"].astype(str)
    g92_sym_to_eid = dict(zip(ginfo["pr_gene_symbol"].astype(str), ginfo["pr_gene_id"]))

    resolved = resolve_core_genes(core, RAW_DIR / "hgnc_complete_set.txt")

    # Inspect GSE92743 GCTX IDs
    with h5py.File(RAW_DIR / "GSE92743_Broad_GTEx_L1000_Level3_Q2NORM_n3176x12320.gctx", "r") as f_l1:
        l1_cids = decode_str_arr(f_l1["0/META/COL/id"][:])
        l1_rids = decode_str_arr(f_l1["0/META/ROW/id"][:])
        l1_mat = f_l1["0/DATA/0/matrix"][:].astype(np.float32)

    with h5py.File(RAW_DIR / "GSE92743_Broad_GTEx_RNAseq_Log2RPKM_q2norm_n3176x12320.gctx", "r") as f_rn:
        rn_cids = decode_str_arr(f_rn["0/META/COL/id"][:])
        rn_rids = decode_str_arr(f_rn["0/META/ROW/id"][:])
        rn_mat = f_rn["0/DATA/0/matrix"][:].astype(np.float32)

    with h5py.File(RAW_DIR / "GSE92743_Broad_GTEx_L1000_Test_Level3_Q2NORM_n650x12320.gctx", "r") as f_te:
        test_gtex_ids = set(decode_str_arr(f_te["0/META/COL/id"][:]))

    with h5py.File(RAW_DIR / "GSE92743_Broad_GTEx_L1000_Holdout_Level3_Q2NORM_n1000x12320.gctx", "r") as f_ho:
        holdout_gtex_ids = set(decode_str_arr(f_ho["0/META/COL/id"][:]))

    with h5py.File(RAW_DIR / "GSE92743_Broad_OLS_WEIGHTS_n979x11350.gctx", "r") as f_w:
        w_cids = decode_str_arr(f_w["0/META/COL/id"][:])
        w_rids = decode_str_arr(f_w["0/META/ROW/id"][:])
        w_mat = f_w["0/DATA/0/matrix"][:].astype(np.float32)  # (979, 11350)

    assert l1_rids == rn_rids, "L1000 and GSE92743 RNAseq row IDs mismatch!"
    l1_eid_to_col = {eid: i for i, eid in enumerate(l1_rids)}
    w_row_to_col = {eid: i for i, eid in enumerate(w_rids)}

    # Stream GTEx v8 header and align exact same-tube GTEX-SM samples
    v8_path = RAW_DIR / "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz"
    with gzip.open(v8_path, "rt") as fp:
        fp.readline()
        fp.readline()
        v8_hdr = fp.readline().rstrip("\n").split("\t")
    v8_sample_to_col = {col: i - 2 for i, col in enumerate(v8_hdr) if i >= 2}

    inst_by_gtex = inst.set_index("gtex_id")
    rn_cid_to_idx = {sm: i for i, sm in enumerate(rn_cids)}

    matched_l1_idx = []
    matched_rn_idx = []
    matched_v8_col = []
    matched_gtex_ids = []
    matched_sm_ids = []
    matched_tissues = []
    matched_donors = []
    is_test_flags = []
    is_holdout_flags = []

    for i, gid in enumerate(l1_cids):
        if gid in v8_sample_to_col:
            sm = str(inst_by_gtex.loc[gid, "id"])
            matched_l1_idx.append(i)
            matched_rn_idx.append(rn_cid_to_idx[sm])
            matched_v8_col.append(v8_sample_to_col[gid])
            matched_gtex_ids.append(gid)
            matched_sm_ids.append(sm)
            matched_tissues.append(str(inst_by_gtex.loc[gid, "tissue"]))
            parts = gid.split("-")
            matched_donors.append(f"{parts[0]}-{parts[1]}")
            is_test_flags.append(gid in test_gtex_ids)
            is_holdout_flags.append(gid in holdout_gtex_ids)

    n_samp = len(matched_gtex_ids)
    matched_v8_col_arr = np.asarray(matched_v8_col, dtype=np.int64)
    print(f"Matched same-tube samples across L1000 + GSE92743_RNAseq + GTEx_v8: {n_samp} / {len(l1_cids)}")
    print(f"  Official Test overlap: {sum(is_test_flags)}, Holdout overlap: {sum(is_holdout_flags)}, Train/NotUsed: {n_samp - sum(is_test_flags) - sum(is_holdout_flags)}")
    print(f"  Kidney samples: {sum('kidney' in t.lower() for t in matched_tissues)}")

    # Build maps to stream GTEx v8 in a single pass
    ens_to_core_idxs = {}
    sym_to_core_idxs = {}
    for g_idx, item in enumerate(resolved):
        if item["ensembl_id"]:
            ens_to_core_idxs.setdefault(item["ensembl_id"], []).append(g_idx)
        for cand in item["candidates"]:
            sym_to_core_idxs.setdefault(cand, []).append(g_idx)

    v8_best_mean = np.full(len(resolved), -1.0, dtype=np.float64)
    v8_best_priority = np.full(len(resolved), 99, dtype=np.int32)
    v8_mat = np.full((n_samp, len(resolved)), np.nan, dtype=np.float32)

    print("Streaming GTEx v8 TPM matrix for exact 2,929 samples and 2,113 renal genes...", flush=True)
    with gzip.open(v8_path, "rt") as fp:
        fp.readline()
        fp.readline()
        fp.readline()
        for line in fp:
            tab1 = line.find("\t")
            tab2 = line.find("\t", tab1 + 1)
            ens_ver = line[:tab1]
            ens_base = ens_ver.split(".")[0]
            sym = line[tab1 + 1 : tab2]

            hits = []
            if ens_base in ens_to_core_idxs:
                for g_idx in ens_to_core_idxs[ens_base]:
                    hits.append((g_idx, 0))
            if sym in sym_to_core_idxs:
                for g_idx in sym_to_core_idxs[sym]:
                    prio = 1 if sym == resolved[g_idx]["gene_symbol"] else 2
                    hits.append((g_idx, prio))

            if not hits:
                continue

            vals = np.fromstring(line[tab2 + 1 :], sep="\t", dtype=np.float32)[matched_v8_col_arr]
            m_tpm = float(vals.mean())
            log2_vals = np.log2(vals + 1.0)
            for g_idx, prio in hits:
                if (prio < v8_best_priority[g_idx]) or (prio == v8_best_priority[g_idx] and m_tpm > v8_best_mean[g_idx]):
                    v8_best_priority[g_idx] = prio
                    v8_best_mean[g_idx] = m_tpm
                    v8_mat[:, g_idx] = log2_vals

    # Map GSE92743 Entrez columns & OLS weights
    g92_col_idx = np.full(len(resolved), -1, dtype=np.int64)
    ols_col_idx = np.full(len(resolved), -1, dtype=np.int64)
    matched_eids = []

    for g_idx, item in enumerate(resolved):
        eid = item["entrez_id"] if item["entrez_id"] in l1_eid_to_col else ""
        if not eid:
            for cand in item["candidates"]:
                ce = g92_sym_to_eid.get(cand, "")
                if ce in l1_eid_to_col:
                    eid = ce
                    break
        matched_eids.append(eid)
        if eid:
            g92_col_idx[g_idx] = l1_eid_to_col[eid]
            if eid in w_row_to_col:
                ols_col_idx[g_idx] = w_row_to_col[eid]

    # Map landmarks present in GSE92743 L1000 (971/978; 7 pilot-omitted landmarks zero-filled & masked)
    lm_eids = matched_eids[:978]
    assert w_cids[0] == "OFFSET", f"Unexpected OLS_WEIGHTS cid[0]: {w_cids[0]}"
    w_cid_to_row = {eid: i for i, eid in enumerate(w_cids)}
    lm_valid_mask = np.array([eid in l1_eid_to_col for eid in lm_eids], dtype=bool)
    print(f"Landmarks in GSE92743 L1000: {int(lm_valid_mask.sum())} / 978")

    l1_sub = l1_mat[np.asarray(matched_l1_idx, dtype=np.int64)]
    X_l1000_978 = np.zeros((n_samp, 978), dtype=np.float32)
    X_l1000_978[:, lm_valid_mask] = l1_sub[:, g92_col_idx[:978][lm_valid_mask]]

    # For Broad OLS, use all 970 GSE92743 landmarks present in both L1000 & OLS_WEIGHTS
    ols_lm_eids = [eid for eid in w_cids[1:] if eid in l1_eid_to_col]
    ols_lm_l1_cols = [l1_eid_to_col[eid] for eid in ols_lm_eids]
    ols_lm_w_rows = [w_cid_to_row[eid] for eid in ols_lm_eids]
    W_ols_all = w_mat[ols_lm_w_rows, :]
    b_ols_all = w_mat[0, :]
    X_l1000_for_ols = l1_sub[:, ols_lm_l1_cols]

    # Build GSE92743 matrices for 2113 core genes (NaN where unmapped)
    valid_g92 = g92_col_idx >= 0
    Y_g92_l1000_2113 = np.full((n_samp, len(resolved)), np.nan, dtype=np.float32)
    Y_g92_rnaseq_2113 = np.full((n_samp, len(resolved)), np.nan, dtype=np.float32)
    Y_g92_l1000_2113[:, valid_g92] = l1_mat[np.asarray(matched_l1_idx, dtype=np.int64)][:, g92_col_idx[valid_g92]]
    Y_g92_rnaseq_2113[:, valid_g92] = rn_mat[np.asarray(matched_rn_idx, dtype=np.int64)][:, g92_col_idx[valid_g92]]

    valid_ols = ols_col_idx >= 0
    Y_broad_ols_2113 = np.full((n_samp, len(resolved)), np.nan, dtype=np.float32)
    pred_ols_all = X_l1000_for_ols @ W_ols_all + b_ols_all[None, :]
    Y_broad_ols_2113[:, valid_ols] = pred_ols_all[:, ols_col_idx[valid_ols]]

    v8_valid = np.isfinite(v8_mat).all(axis=0)

    # Audit gene coverage by lincs_feature_space
    cov_report = {}
    for space in ["landmark", "best inferred", "inferred", "unmeasured"]:
        mask = np.array([x["lincs_feature_space"] == space for x in resolved])
        cov_report[space] = {
            "total": int(mask.sum()),
            "in_gse92743": int((mask & valid_g92).sum()),
            "in_broad_ols": int((mask & valid_ols).sum()),
            "in_gtex_v8": int((mask & v8_valid).sum()),
        }
    print("\n=== Gene Space Coverage (2,113 Core Renal Genes) ===")
    print(json.dumps(cov_report, indent=2))

    miss_v8_syms = [resolved[i]["gene_symbol"] for i in range(len(resolved)) if not v8_valid[i]]
    print(f"Total GTEx v8 mapped: {int(v8_valid.sum())} / {len(resolved)}; unmatched ({len(miss_v8_syms)}): {miss_v8_syms}")

    # Sanity check Broad OLS vs GSE92743 RNAseq on best inferred genes (Holdout samples)
    ho_mask = np.asarray(is_holdout_flags, dtype=bool)
    bi_mask = np.array([x["lincs_feature_space"] == "best inferred" for x in resolved]) & valid_ols & v8_valid
    ols_ho = Y_broad_ols_2113[ho_mask][:, bi_mask]
    g92_ho = Y_g92_rnaseq_2113[ho_mask][:, bi_mask]
    v8_ho = v8_mat[ho_mask][:, bi_mask]

    def quick_gene_r(a: np.ndarray, b: np.ndarray) -> float:
        ac = a - a.mean(axis=0, keepdims=True)
        bc = b - b.mean(axis=0, keepdims=True)
        den = np.sqrt((ac ** 2).sum(axis=0) * (bc ** 2).sum(axis=0))
        ok = den > 1e-8
        return float(np.mean((ac[:, ok] * bc[:, ok]).sum(axis=0) / den[ok]))

    print(f"\n[Sanity Broad OLS on Holdout n={int(ho_mask.sum())}, {int(bi_mask.sum())} best-inferred genes]")
    print(f"  vs GSE92743 Log2RPKM mean gene r = {quick_gene_r(ols_ho, g92_ho):.4f}")
    print(f"  vs GTEx v8 Log2TPM+1  mean gene r = {quick_gene_r(ols_ho, v8_ho):.4f}")

    # Save aligned npz & audit json
    np.savez_compressed(
        PROC_DIR / "gse92743_gtex_aligned.npz",
        X_l1000_978=X_l1000_978,
        Y_gtex_v8_2113=v8_mat,
        Y_g92_rnaseq_2113=Y_g92_rnaseq_2113,
        Y_g92_l1000_2113=Y_g92_l1000_2113,
        Y_broad_ols_2113=Y_broad_ols_2113,
        lm_valid_mask=lm_valid_mask,
        v8_valid_mask=v8_valid,
        g92_valid_mask=valid_g92,
        ols_valid_mask=valid_ols,
        is_test=np.asarray(is_test_flags, dtype=bool),
        is_holdout=np.asarray(is_holdout_flags, dtype=bool),
        gtex_ids=np.asarray(matched_gtex_ids),
        sm_ids=np.asarray(matched_sm_ids),
        donor_ids=np.asarray(matched_donors),
        tissues=np.asarray(matched_tissues),
        gene_symbols=np.asarray([x["gene_symbol"] for x in resolved]),
        gene_spaces=np.asarray([x["lincs_feature_space"] for x in resolved]),
        landmark_idx=sb_sp["landmark_idx"],
        best_inferred_idx=sb_sp["best_inferred_idx"],
        inferred_idx=sb_sp["inferred_idx"],
        unmeasured_idx=sb_sp["unmeasured_idx"],
    )

    audit = {
        "n_matched_samples": n_samp,
        "n_official_test": int(sum(is_test_flags)),
        "n_official_holdout": int(sum(is_holdout_flags)),
        "n_train_notused": int(n_samp - sum(is_test_flags) - sum(is_holdout_flags)),
        "n_unique_donors": len(set(matched_donors)),
        "n_kidney_samples": sum("kidney" in t.lower() for t in matched_tissues),
        "gene_coverage": cov_report,
        "unmatched_in_gtex_v8": miss_v8_syms,
        "sanity_broad_ols_holdout_best_inferred_gene_r_gse92743": round(quick_gene_r(ols_ho, g92_ho), 4),
        "sanity_broad_ols_holdout_best_inferred_gene_r_gtex_v8": round(quick_gene_r(ols_ho, v8_ho), 4),
    }
    (PROC_DIR / "alignment_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"\nSaved aligned dataset -> {PROC_DIR / 'gse92743_gtex_aligned.npz'}")


if __name__ == "__main__":
    main()
