#!/usr/bin/env python3
"""Extract all 17,382 GTEx v8 samples x 2,113 core renal genes and exclude val/test donors strictly."""

from __future__ import annotations

import gzip
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

RAW_DIR = Path("/home/dongbiao/RenalPerturbNet/data/raw/gse92743_gtex")
PROC_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/gse92743_gtex_paired")
CORE_PARQUET = Path("/home/dongbiao/RenalPerturbNet/data/processed/lincs_clean/core_gene_space.parquet")

spec = importlib.util.spec_from_file_location("prep01", "/home/dongbiao/RenalPerturbNet/RenCure/scripts/01_prepare_gse92743_gtex_paired.py")
prep01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep01)


def main() -> None:
    d_paired = np.load(PROC_DIR / "gse92743_gtex_aligned.npz")
    donors_p = d_paired["donor_ids"]
    all_idx = np.arange(len(donors_p))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    trva_idx, test_idx = next(gss1.split(all_idx, groups=donors_p))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=42)
    _, va_rel = next(gss2.split(trva_idx, groups=donors_p[trva_idx]))
    val_idx = trva_idx[va_rel]
    va_donors = set(donors_p[val_idx])
    te_donors = set(donors_p[test_idx])
    held_donors = va_donors | te_donors
    print(f"Excluding {len(va_donors)} val donors + {len(te_donors)} test donors = {len(held_donors)} held-out donors")

    core = pd.read_parquet(CORE_PARQUET)
    resolved = prep01.resolve_core_genes(core, RAW_DIR / "hgnc_complete_set.txt")

    ens_to_core_idxs = {}
    sym_to_core_idxs = {}
    for g_idx, item in enumerate(resolved):
        if item["ensembl_id"]:
            ens_to_core_idxs.setdefault(item["ensembl_id"], []).append(g_idx)
        for cand in item["candidates"]:
            sym_to_core_idxs.setdefault(cand, []).append(g_idx)

    v8_path = RAW_DIR / "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz"
    with gzip.open(v8_path, "rt") as fp:
        fp.readline()
        fp.readline()
        hdr = fp.readline().rstrip("\n").split("\t")
        v8_gtex_ids = hdr[2:]
        n_samp = len(v8_gtex_ids)
        v8_donors = np.asarray(["-".join(g.split("-")[:2]) for g in v8_gtex_ids])
        pretrain_mask = np.asarray([dn not in held_donors for dn in v8_donors], dtype=bool)
        pre_donors = set(v8_donors[pretrain_mask])
        assert len(pre_donors & va_donors) == 0 and len(pre_donors & te_donors) == 0

        Y_full = np.full((n_samp, len(resolved)), np.nan, dtype=np.float32)
        best_mean = np.full(len(resolved), -1.0, dtype=np.float64)
        best_prio = np.full(len(resolved), 99, dtype=np.int32)

        print(f"Streaming GTEx v8 ({n_samp} samples) for 2,113 renal genes...", flush=True)
        for line in fp:
            tab1 = line.find("\t")
            tab2 = line.find("\t", tab1 + 1)
            ens_base = line[:tab1].split(".")[0]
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

            vals = np.fromstring(line[tab2 + 1 :], sep="\t", dtype=np.float32)
            m_tpm = float(vals.mean())
            log2_vals = np.log2(vals + 1.0)
            for g_idx, prio in hits:
                if (prio < best_prio[g_idx]) or (prio == best_prio[g_idx] and m_tpm > best_mean[g_idx]):
                    best_prio[g_idx] = prio
                    best_mean[g_idx] = m_tpm
                    Y_full[:, g_idx] = log2_vals

    v8_valid = np.isfinite(Y_full).all(axis=0)
    assert np.array_equal(v8_valid, d_paired["v8_valid_mask"]), "Valid gene mask mismatch!"
    print(f"Extracted GTEx v8 full: {Y_full.shape}, valid_genes={int(v8_valid.sum())}/2113")
    print(f"Pretrain samples: {int(pretrain_mask.sum())} / {n_samp} across {len(pre_donors)} donors (0 val/test donor overlap)")

    out_path = PROC_DIR / "gtex_v8_full_2113.npz"
    np.savez_compressed(
        out_path,
        Y_v8_full_2113=Y_full,
        gtex_ids=np.asarray(v8_gtex_ids),
        donor_ids=v8_donors,
        pretrain_mask=pretrain_mask,
        v8_valid_mask=v8_valid,
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
