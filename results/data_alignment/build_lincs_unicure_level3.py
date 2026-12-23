#!/usr/bin/env python3
"""
Path A2: Build UniCure-Aligned LINCS 2020 Level 3 Dataset from Official Broad S3 GCTX.

Follows UniCure's exact 4 cleaning rules:
  1. 24 h exposure only (pert_time == 24.0)
  2. All valid micromolar concentrations (pert_dose > 0, pert_dose_unit == 'uM')
  3. RDKit-parsable canonical SMILES + valid 14-char InChIKey
  4. Strict same-plate (rna_plate, cell_iname) DMSO ctl_vehicle pairing
  - NO hard cutoff on non-responsive / qc_replicate_corr / tas samples.

Preserves RenCure's 2 scientific redlines:
  1. Native Level 3 perturbation delta target: deltaX = X1 - X0 (never absolute X1)
  2. Strict zero-leakage kidney isolation: all 9 kidney-lineage cell lines separated
     into lincs_kidney_* and completely excluded from lincs_nonkidney_*.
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

RDLogger.DisableLog('rdApp.*')

BASE = Path('/home/dongbiao/RenalPerturbNet')
RAW = BASE / 'data/raw/lincs2020_level3'
OLD_CLEAN = BASE / 'data/processed/lincs_clean'
OUT_DIR = BASE / 'data/processed/lincs_unicure_24h'

KIDNEY_CELL_IDS = {
    'HA1E', 'HEK293', 'HEK293T', 'NKDBA', 'HPTEC',
    'RCC10RGB', 'G401', 'HEKTE', 'P2X2B2',
}

# Verified 1-to-1 HGNC new symbol (core_gene_space) -> LINCS 2020 geneinfo_beta symbol
HGNC_TO_LINCS_ALIAS = {
    # 15 landmark genes
    'AARS1': 'AARS',
    'BLTP2': 'KIAA0100',
    'EPRS1': 'EPRS',
    'GARRE1': 'KIAA0355',
    'GET1': 'WRB',
    'GFUS': 'TSTA3',
    'H2AZ2': 'H2AFV',
    'H2BC12': 'HIST1H2BK',
    'H2BC21': 'HIST2H2BE',
    'KIFBP': 'KIF1BP',
    'SKIC2': 'SKIV2L',
    'SKIC8': 'WDR61',
    'SLC75A1': 'MFSD10',
    'TLCD3A': 'FAM57A',
    'ZBTB35': 'ZNF131',
    # 15 non-landmark in_lincs_full genes
    'ACP3': 'ACPP',
    'CCNP': 'CNTD2',
    'COXFA4L2': 'NDUFA4L2',
    'DARS1': 'DARS',
    'EEIG1': 'FAM102A',
    'ENTREP2': 'FAM189A2',
    'EPCIP': 'C21orf62',
    'MACROH2A1': 'H2AFY',
    'NHERF2': 'SLC9A3R2',
    'NIBAN1': 'FAM129A',
    'ODAD2': 'ARMC4',
    'PALS1': 'MPP5',
    'PRMT2IP': 'C2orf68',
    'SEPTIN7': 'SEPT7',
    'TASL': 'CXorf21',
}


def build_gene_column_map(cg: pd.DataFrame, gi: pd.DataFrame, gctx_row_ids: list[str]):
    sym_to_gid = dict(zip(gi['gene_symbol'].astype(str), gi['gene_id'].astype(str)))
    gid_to_gctx_col = {gid: idx for idx, gid in enumerate(gctx_row_ids)}

    core_pos_list = []
    gctx_col_list = []
    lm_core_pos = []
    lm_gctx_col = []

    for core_pos, row in cg.iterrows():
        if not bool(row['in_lincs_full']):
            continue
        sym = str(row['gene_symbol'])
        lincs_sym = HGNC_TO_LINCS_ALIAS.get(sym, sym)
        gid = sym_to_gid.get(lincs_sym)
        if gid is None or gid not in gid_to_gctx_col:
            raise RuntimeError(f'Failed to map gene {sym} (alias {lincs_sym}) into GCTX')
        gcol = gid_to_gctx_col[gid]
        core_pos_list.append(int(core_pos))
        gctx_col_list.append(int(gcol))
        if bool(row['is_l1000_landmark']):
            lm_core_pos.append(int(core_pos))
            lm_gctx_col.append(int(gcol))

    assert len(lm_core_pos) == 978, f'Expected 978 landmark genes, got {len(lm_core_pos)}'
    assert len(core_pos_list) == 1803, f'Expected 1803 in_lincs_full genes, got {len(core_pos_list)}'
    # Landmark genes are indices 0..977 in core_gene_space.parquet
    assert lm_core_pos == list(range(978)), 'Landmark genes must be first 978 rows of core_gene_space'
    return np.array(core_pos_list, dtype=np.int64), np.array(gctx_col_list, dtype=np.int64)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print('[A2] Loading core_gene_space, geneinfo, cellinfo, compoundinfo, instinfo, siginfo...', flush=True)

    cg = pd.read_parquet(OLD_CLEAN / 'core_gene_space.parquet').reset_index(drop=True)
    gi = pd.read_csv(RAW / 'geneinfo_beta.txt', sep='\t', low_memory=False)
    cell_df = pd.read_csv(RAW / 'cellinfo_beta.txt', sep='\t', low_memory=False).drop_duplicates('cell_iname')
    cell_meta = cell_df.set_index('cell_iname').to_dict(orient='index')

    # Preserve existing ik14 -> butina_cluster mapping from OLD_CLEAN for continuity
    old_nk = pd.read_parquet(OLD_CLEAN / 'lincs_nonkidney_obs.parquet', columns=['inchikey_14', 'butina_cluster'])
    old_kd = pd.read_parquet(OLD_CLEAN / 'lincs_kidney_obs.parquet', columns=['inchikey_14', 'butina_cluster'])
    old_butina = dict(zip(pd.concat([old_nk, old_kd])['inchikey_14'].astype(str),
                          pd.concat([old_nk, old_kd])['butina_cluster'].astype(str)))

    # 1. Read GCTX gene row IDs and verify gene mapping
    ctl_path = RAW / 'level3_beta_ctl_n188708x12328.gctx'
    trt_path = RAW / 'level3_beta_trt_cp_n1805898x12328.gctx'
    with h5py.File(ctl_path, 'r') as f_ctl:
        ctl_rids = [x.decode() if isinstance(x, bytes) else str(x) for x in f_ctl['0/META/ROW/id'][:]]
        ctl_cids = [x.decode() if isinstance(x, bytes) else str(x) for x in f_ctl['0/META/COL/id'][:]]
    with h5py.File(trt_path, 'r') as f_trt:
        trt_rids = [x.decode() if isinstance(x, bytes) else str(x) for x in f_trt['0/META/ROW/id'][:]]
        trt_cids = [x.decode() if isinstance(x, bytes) else str(x) for x in f_trt['0/META/COL/id'][:]]
    assert ctl_rids == trt_rids, 'ROW/id mismatch between ctl and trt_cp GCTX!'

    core_pos, gctx_cols = build_gene_column_map(cg, gi, ctl_rids)
    # h5py fancy indexing requires sorted column indices; map back to core_pos order
    sort_ord = np.argsort(gctx_cols)
    gctx_cols_sorted = gctx_cols[sort_ord]
    inv_sort = np.empty_like(sort_ord)
    inv_sort[sort_ord] = np.arange(len(sort_ord))
    print(f'[A2] Verified gene mapping: 978/978 landmark, 1803/1803 in_lincs_full ({time.time()-t0:.1f}s)', flush=True)

    # 2. Load instinfo_beta.txt
    inst = pd.read_csv(
        RAW / 'instinfo_beta.txt', sep='\t',
        usecols=['sample_id', 'pert_id', 'cell_iname', 'pert_type', 'pert_time',
                 'pert_dose', 'pert_dose_unit', 'rna_plate'],
        low_memory=False,
    )
    ctl_inst = inst[inst['pert_type'] == 'ctl_vehicle'][['sample_id', 'rna_plate', 'cell_iname']].dropna()
    ctl_cid_to_plate = dict(zip(ctl_inst['sample_id'].astype(str),
                                zip(ctl_inst['rna_plate'].astype(str), ctl_inst['cell_iname'].astype(str))))

    # 3. Stream-read ctl_vehicle GCTX and compute per-(rna_plate, cell_iname) mean X0 (1803 genes)
    print(f'[A2] Streaming ctl_vehicle GCTX ({len(ctl_cids):,} cols)...', flush=True)
    plate_to_idx = {}
    ctl_row_indices = []
    ctl_plate_indices = []
    for i, sid in enumerate(ctl_cids):
        pk = ctl_cid_to_plate.get(sid)
        if pk is not None:
            pidx = plate_to_idx.get(pk)
            if pidx is None:
                pidx = len(plate_to_idx)
                plate_to_idx[pk] = pidx
            ctl_row_indices.append(i)
            ctl_plate_indices.append(pidx)
    ctl_row_indices = np.array(ctl_row_indices, dtype=np.int64)
    ctl_plate_indices = np.array(ctl_plate_indices, dtype=np.int64)
    n_plates = len(plate_to_idx)
    plate_x0_sum = np.zeros((n_plates, len(core_pos)), dtype=np.float64)
    plate_x0_cnt = np.zeros(n_plates, dtype=np.int64)

    with h5py.File(ctl_path, 'r') as f_ctl:
        mat = f_ctl['0/DATA/0/matrix']
        chunk = 16384
        n_total = mat.shape[0]
        # Build quick lookup from row idx to plate idx (-1 if not ctl_vehicle)
        row_to_pidx = np.full(n_total, -1, dtype=np.int32)
        row_to_pidx[ctl_row_indices] = ctl_plate_indices
        for s in range(0, n_total, chunk):
            e = min(s + chunk, n_total)
            pidxs = row_to_pidx[s:e]
            mask = pidxs >= 0
            if not np.any(mask):
                continue
            blk = np.asarray(mat[s:e, :], dtype=np.float32)[mask][:, gctx_cols_sorted][:, inv_sort]
            valid_fin = np.all(np.isfinite(blk), axis=1)
            if not np.all(valid_fin):
                blk = blk[valid_fin]
                pidxs_m = pidxs[mask][valid_fin]
            else:
                pidxs_m = pidxs[mask]
            np.add.at(plate_x0_sum, pidxs_m, blk)
            np.add.at(plate_x0_cnt, pidxs_m, 1)

    valid_plate_mask = plate_x0_cnt > 0
    plate_x0_mean = np.zeros((n_plates, len(core_pos)), dtype=np.float32)
    plate_x0_mean[valid_plate_mask] = (plate_x0_sum[valid_plate_mask] / plate_x0_cnt[valid_plate_mask, None]).astype(np.float32)
    valid_plate_keys = {pk: idx for pk, idx in plate_to_idx.items() if valid_plate_mask[idx]}
    print(f'[A2] Computed same-plate DMSO X0 for {len(valid_plate_keys):,} (rna_plate, cell_iname) plates ({time.time()-t0:.1f}s)', flush=True)
    del plate_x0_sum, plate_x0_cnt, row_to_pidx

    # 4. Canonicalize compounds & build pert_id -> (canonical_smiles, inchikey, ik14, murcko, butina)
    comp = pd.read_csv(RAW / 'compoundinfo_beta.txt', sep='\t', usecols=['pert_id', 'canonical_smiles'], low_memory=False)
    comp = comp.dropna(subset=['pert_id', 'canonical_smiles']).drop_duplicates(subset=['pert_id'])
    comp = comp[~comp['canonical_smiles'].astype(str).str.strip().isin(['', 'restricted', '-666', 'nan'])]

    trt_inst = inst[
        (inst['pert_type'] == 'trt_cp')
        & (inst['pert_time'] == 24.0)
        & (inst['pert_dose'] > 0)
        & (inst['pert_dose_unit'] == 'uM')
    ][['sample_id', 'pert_id', 'cell_iname', 'pert_dose', 'rna_plate']].dropna().copy()

    # Keep only rows with same-plate ctl_vehicle
    trt_inst['plate_idx'] = [valid_plate_keys.get((str(p), str(c)), -1)
                             for p, c in zip(trt_inst['rna_plate'], trt_inst['cell_iname'])]
    trt_inst = trt_inst[trt_inst['plate_idx'] >= 0].copy()

    # Keep only pert_ids with valid RDKit SMILES
    used_perts = set(trt_inst['pert_id'].astype(str))
    comp = comp[comp['pert_id'].astype(str).isin(used_perts)]
    pert_mol_info = {}
    smi_cache = {}
    for pid, smi in zip(comp['pert_id'].astype(str), comp['canonical_smiles'].astype(str)):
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
                h = hashlib.md5(scaf.encode('utf-8')).hexdigest()[:8]
                butina = f'SCAF_{h}'
            info = (csmi, ik, ik14, scaf, butina)
            smi_cache[smi] = info
        if info:
            pert_mol_info[pid] = info

    trt_inst = trt_inst[trt_inst['pert_id'].astype(str).isin(pert_mol_info)].copy()
    trt_inst['ik14'] = [pert_mol_info[str(p)][2] for p in trt_inst['pert_id']]
    trt_inst['dose_round'] = np.round(trt_inst['pert_dose'].to_numpy(dtype=np.float64), 6)
    print(f'[A2] Filtered 24h paired valid-SMILES trt_cp replicates: {len(trt_inst):,} ({time.time()-t0:.1f}s)', flush=True)

    # 5. Load siginfo_beta.txt for optional qc_replicate_corr (cc_q75) & tas metadata (NO filtering!)
    sig = pd.read_csv(
        RAW / 'siginfo_beta.txt', sep='\t',
        usecols=['cell_iname', 'pert_id', 'pert_dose', 'pert_time', 'pert_type', 'cc_q75', 'tas'],
        low_memory=False,
    )
    sig = sig[(sig['pert_type'] == 'trt_cp') & (sig['pert_time'] == 24.0)].copy()
    sig['dose_round'] = np.round(pd.to_numeric(sig['pert_dose'], errors='coerce').fillna(-1.0).to_numpy(), 6)
    sig_agg = sig.groupby(['cell_iname', 'pert_id', 'dose_round'], as_index=False)[['cc_q75', 'tas']].median()
    sig_qc_map = {
        (str(c), str(p), float(d)): (float(q) if np.isfinite(q) else 0.0, float(t) if np.isfinite(t) else 0.0)
        for c, p, d, q, t in zip(sig_agg['cell_iname'], sig_agg['pert_id'], sig_agg['dose_round'],
                                 sig_agg['cc_q75'], sig_agg['tas'])
    }
    del sig, sig_agg

    # 6. Map trt_cp sample_ids to condition IDs (split into nonkidney vs kidney)
    trt_inst['is_kidney'] = trt_inst['cell_iname'].astype(str).isin(KIDNEY_CELL_IDS)
    trt_inst['cond_key'] = list(zip(trt_inst['cell_iname'].astype(str),
                                    trt_inst['ik14'].astype(str),
                                    trt_inst['dose_round'].astype(float)))

    # Build deterministic condition tables for nonkidney and kidney
    def build_cond_index(sub_df: pd.DataFrame):
        # First row per cond_key for metadata + aggregate plates and siginfo qc/tas
        sub_sorted = sub_df.sort_values(['cell_iname', 'ik14', 'dose_round', 'sample_id'])
        cond_keys = sub_sorted['cond_key'].drop_duplicates().tolist()
        key_to_cid = {k: i for i, k in enumerate(cond_keys)}
        first_df = sub_sorted.drop_duplicates(subset=['cond_key'], keep='first').reset_index(drop=True)
        return key_to_cid, first_df

    nk_sub = trt_inst[~trt_inst['is_kidney']]
    kd_sub = trt_inst[trt_inst['is_kidney']]
    nk_key_to_cid, nk_first = build_cond_index(nk_sub)
    kd_key_to_cid, kd_first = build_cond_index(kd_sub)
    n_nk = len(nk_first)
    n_kd = len(kd_first)
    print(f'[A2] Unique 24h conditions: nonkidney={n_nk:,} ({nk_first["cell_iname"].nunique()} cells), '
          f'kidney={n_kd:,} ({kd_first["cell_iname"].nunique()} cells)', flush=True)

    # Map each GCTX trt_cp row to (is_kidney, cond_id, plate_idx)
    sid_to_info = {}
    for sid, is_k, ck, pidx in zip(
        trt_inst['sample_id'].astype(str),
        trt_inst['is_kidney'].to_numpy(dtype=bool),
        trt_inst['cond_key'],
        trt_inst['plate_idx'].to_numpy(dtype=np.int32),
    ):
        cid = kd_key_to_cid[ck] if is_k else nk_key_to_cid[ck]
        sid_to_info[sid] = (1 if is_k else 0, cid, int(pidx))

    n_trt_rows = len(trt_cids)
    row_cohort = np.full(n_trt_rows, -1, dtype=np.int8)
    row_cid = np.full(n_trt_rows, -1, dtype=np.int32)
    row_pidx = np.full(n_trt_rows, -1, dtype=np.int32)
    matched_reps = 0
    for i, sid in enumerate(trt_cids):
        v = sid_to_info.get(sid)
        if v is not None:
            row_cohort[i] = v[0]
            row_cid[i] = v[1]
            row_pidx[i] = v[2]
            matched_reps += 1
    print(f'[A2] Matched {matched_reps:,}/{len(trt_inst):,} trt_cp replicates in GCTX ({time.time()-t0:.1f}s)', flush=True)
    del sid_to_info

    # 7. Allocate accumulators (float64 for X0_978 and deltaX_1803)
    n_genes = len(core_pos)
    nk_x0_sum = np.zeros((n_nk, 978), dtype=np.float64)
    nk_dx_sum = np.zeros((n_nk, n_genes), dtype=np.float64)
    nk_cnt = np.zeros(n_nk, dtype=np.int32)

    kd_x0_sum = np.zeros((n_kd, 978), dtype=np.float64)
    kd_dx_sum = np.zeros((n_kd, n_genes), dtype=np.float64)
    kd_cnt = np.zeros(n_kd, dtype=np.int32)

    # Stream-read trt_cp GCTX
    print(f'[A2] Streaming trt_cp GCTX ({n_trt_rows:,} rows)...', flush=True)
    with h5py.File(trt_path, 'r') as f_trt:
        mat = f_trt['0/DATA/0/matrix']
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

            x0_blk = plate_x0_mean[pidxs]
            dx_blk = blk - x0_blk

            nk_m = cohs == 0
            if np.any(nk_m):
                np.add.at(nk_x0_sum, cids[nk_m], x0_blk[nk_m, :978])
                np.add.at(nk_dx_sum, cids[nk_m], dx_blk[nk_m])
                np.add.at(nk_cnt, cids[nk_m], 1)

            kd_m = cohs == 1
            if np.any(kd_m):
                np.add.at(kd_x0_sum, cids[kd_m], x0_blk[kd_m, :978])
                np.add.at(kd_dx_sum, cids[kd_m], dx_blk[kd_m])
                np.add.at(kd_cnt, cids[kd_m], 1)

            if (s // chunk) % 15 == 0 or e == n_trt_rows:
                print(f'  [stream] {e:,}/{n_trt_rows:,} rows ({100.0*e/n_trt_rows:.1f}%, {time.time()-t0:.1f}s)', flush=True)

    # 8. Finalize & save each cohort
    def finalize_cohort(name: str, first_df: pd.DataFrame, x0_sum: np.ndarray, dx_sum: np.ndarray, cnt: np.ndarray, is_kid: bool):
        valid = cnt > 0
        if not np.all(valid):
            print(f'  [{name}] Dropping {int((~valid).sum())} conditions with 0 finite GCTX rows', flush=True)
        first_df = first_df.loc[valid].reset_index(drop=True)
        cnt_v = cnt[valid]
        x0_978 = (x0_sum[valid] / cnt_v[:, None]).astype(np.float32)
        dx_1803 = (dx_sum[valid] / cnt_v[:, None]).astype(np.float32)

        assert np.all(np.isfinite(x0_978)), f'Non-finite X0 in {name}'
        assert np.all(np.isfinite(dx_1803)), f'Non-finite deltaX in {name}'

        dx_978 = dx_1803[:, :978].copy()
        dx_2113 = np.zeros((len(first_df), 2113), dtype=np.float32)
        dx_2113[:, core_pos] = dx_1803

        # Build 31-column obs dataframe matching existing schema
        rows = []
        for idx_r, r in first_df.iterrows():
            cid_str = str(r['cell_iname'])
            pid_str = str(r['pert_id'])
            dose = float(r['pert_dose'])
            d_rnd = float(r['dose_round'])
            csmi, ik, ik14, scaf, butina = pert_mol_info[pid_str]
            cm = cell_meta.get(cid_str, {})
            ctype = str(cm.get('cell_type', 'Unknown'))
            lineage = str(cm.get('cell_lineage', 'Unknown'))
            is_cancer = (ctype.lower() != 'normal')
            qc_val, tas_val = sig_qc_map.get((cid_str, pid_str, d_rnd), (0.0, 0.0))
            rows.append({
                'sample_id': f'LINCS2020_LINCS_CELL_{cid_str}_{ik14}_{dose:g}uM_24h',
                'data_tier': 'tier1',
                'study_id': 'LINCS2020',
                'plate_or_batch_id': f'{cid_str}::{r["rna_plate"]}',
                'control_sample_id': f'DMSO_MEAN_{cid_str}::{r["rna_plate"]}',
                'cell_id': cid_str,
                'cell_rrid': f'LINCS_CELL_{cid_str}',
                'cell_parent_id': f'LINCS_CELL_{cid_str}',
                'cell_type': ctype,
                'lineage': lineage,
                'species': 'Homo sapiens',
                'is_kidney': bool(is_kid),
                'is_cancer': bool(is_cancer),
                'assay_type': 'l1000_l3',
                'background_stimulus': 'basal',
                'differentiation_state': 'NA',
                'inchikey': ik,
                'inchikey_14': ik14,
                'canonical_smiles': csmi,
                'murcko_scaffold': scaf,
                'butina_cluster': butina,
                'dose_uM': dose,
                'log10_dose': float(np.log10(max(dose, 0.0) + 1.0)),
                'time_h': 24.0,
                'n_replicates_or_cells': int(cnt_v[idx_r]),
                'qc_replicate_corr': float(qc_val),
                'tas': float(tas_val),
                'cytotoxicity_flag': False,
                'source_accession': 'CMap_LINCS2020_Level3_BroadS3',
                'license': 'NIH-Open',
                'split_fold': 'pretrain',
            })
        obs_df = pd.DataFrame(rows)
        obs_df.to_parquet(OUT_DIR / f'lincs_{name}_obs.parquet', index=False)
        np.save(OUT_DIR / f'lincs_{name}_X0_l3_978.npy', x0_978)
        np.save(OUT_DIR / f'lincs_{name}_deltaX_978.npy', dx_978)
        np.save(OUT_DIR / f'lincs_{name}_deltaX_2113.npy', dx_2113)

        summary = {
            'rows': int(len(obs_df)),
            'unique_cells': int(obs_df['cell_id'].nunique()),
            'unique_drugs_ik14': int(obs_df['inchikey_14'].nunique()),
            'unique_canonical_smiles': int(obs_df['canonical_smiles'].nunique()),
            'time_h_counts': {'24.0': int(len(obs_df))},
            'cell_counts_top10': {str(k): int(v) for k, v in obs_df['cell_id'].value_counts().head(10).items()},
            'X0_l3_978_min_max_mean': [round(float(x0_978.min()), 4), round(float(x0_978.max()), 4), round(float(x0_978.mean()), 4)],
            'deltaX_978_min_max_std': [round(float(dx_978.min()), 4), round(float(dx_978.max()), 4), round(float(dx_978.std()), 4)],
            'qc_replicate_corr_ge_0.2_frac': round(float((obs_df['qc_replicate_corr'] >= 0.2).mean()), 4),
        }
        print(f'[A2] Saved lincs_{name}: {summary["rows"]:,} rows, {summary["unique_cells"]} cells, '
              f'{summary["unique_drugs_ik14"]:,} ik14, X0={summary["X0_l3_978_min_max_mean"]}, '
              f'dX_std={summary["deltaX_978_min_max_std"][2]}', flush=True)
        return summary

    nk_sum = finalize_cohort('nonkidney', nk_first, nk_x0_sum, nk_dx_sum, nk_cnt, False)
    kd_sum = finalize_cohort('kidney', kd_first, kd_x0_sum, kd_dx_sum, kd_cnt, True)

    # Copy shared gene/mask reference files
    for fname in ['core_gene_space.parquet', 'decoupler_progeny.parquet',
                  'l1000_loss_mask.npy', 'l1000_soft_loss_mask.npy']:
        shutil.copy2(OLD_CLEAN / fname, OUT_DIR / fname)

    full_summary = {
        'protocol': 'Path_A2_UniCure_Aligned_LINCS2020_Level3',
        'filters': {
            'time_h': [24.0],
            'qc_replicate_corr_min': None,
            'dose_uM': '> 0 (uM only)',
            'valid_rdkit_smiles': True,
            'same_plate_ctl_vehicle_pairing': True,
            'target': 'deltaX = X1 - X0 (native Level 3)',
        },
        'kidney_cell_ids': sorted(KIDNEY_CELL_IDS),
        'clean_total_rows': nk_sum['rows'] + kd_sum['rows'],
        'nonkidney': nk_sum,
        'kidney': kd_sum,
        'elapsed_sec': round(time.time() - t0, 2),
    }
    (OUT_DIR / 'cleaning_summary.json').write_text(json.dumps(full_summary, indent=2))
    print(f'[A2] ALL DONE in {time.time()-t0:.1f}s -> {OUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
