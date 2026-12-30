#!/usr/bin/env python3
"""Build unified clinical & Drug Repurposing Hub small-molecule library for Figure 4.

Stages:
  build    - Merge Broad Repurposing Hub + missing renal clinical drugs, standardize via RDKit,
             deduplicate by inchikey_14, attach DIRIL nephrotoxicity & L1000 experimental mapping,
             compute ECFP4 (2048), RDKit (20, exact LINCS scaler), Morgan-r3 (1024 for GPS),
             and reuse cached Uni-Mol 512d embeddings.
  unimol   - Verify Uni-Mol weight-space cosine > 0.99 on 5 cached drugs, then encode remaining
             library compounds with checkpointing every 500 compounds (run in tdiki_unimol env).
  finalize - Merge Uni-Mol embeddings, validate zero NaNs & anchor presence, save final cache.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = pathlib.Path('/public/home/dongb/RenalPerturbNet')
OUT_DIR = ROOT / 'results/drug_repurposing'
CACHE_DIR = OUT_DIR / 'cache'
RENCURE_CACHE = ROOT / 'RenCure/cache'
BENCH_CACHE = ROOT / 'results/benchmark/cache'
RENALKB_STORE = pathlib.Path('/public/home/dongb/agent/renalkb/store')

REQUIRED_ANCHORS = [
    'bi-2536', 'vorinostat', 'entinostat', 'panobinostat', 'trichostatin-a',
    'valproic-acid', 'barasertib', 'dexamethasone', 'prednisolone',
    'mycophenolate-mofetil', 'mycophenolic-acid', 'tacrolimus', 'cyclosporin-a',
    'sirolimus', 'baricitinib', 'pirfenidone', 'nintedanib', 'bardoxolone-methyl',
    'empagliflozin', 'dapagliflozin', 'canagliflozin', 'losartan', 'valsartan',
    'spironolactone', 'finerenone', 'pioglitazone', 'metformin', 'tretinoin',
]

# Extra clinically crucial renal drugs (fallback SMILES check against clinical_reference_drugs/LINCS)
PRIORITY_EXTRA_NAMES = {
    'finerenone', 'azd1152', 'azd-1152', 'saha', 'belinostat', 'romidepsin',
    'mocetinostat', 'prednisone', 'methylprednisolone', 'hydrocortisone',
    'hydroxychloroquine', 'azathioprine', 'cyclophosphamide', 'methotrexate',
    'leflunomide', 'everolimus', 'tofacitinib', 'ruxolitinib', 'pentoxifylline',
    'rosiglitazone', 'fenofibrate', 'irbesartan', 'telmisartan', 'candesartan',
    'olmesartan', 'captopril', 'lisinopril', 'enalapril', 'ramipril',
    'eplerenone', 'atrasentan', 'isotretinoin', 'sparsentan', 'avacopan',
    'dapagliflozin', 'empagliflozin', 'canagliflozin',
}


def stage_build() -> None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')

    sys.path.insert(0, str(ROOT / 'RenCure'))
    from src.data.features import compute_rdkit_desc_20

    t0 = time.time()
    print('[build] Loading Broad Drug Repurposing Hub...')
    rd = pd.read_csv(ROOT / 'data/raw/annotations/repurposing_drugs.txt', sep='\t', comment='!')
    rs = pd.read_csv(ROOT / 'data/raw/annotations/repurposing_samples.txt', sep='\t', comment='!')
    rd['name_lower'] = rd['pert_iname'].astype(str).str.strip().str.lower()
    rs['name_lower'] = rs['pert_iname'].astype(str).str.strip().str.lower()

    # Best sample SMILES per drug (prefer non-null, qc_incompatible != 1, longest/canonical)
    rs_clean = rs[rs['smiles'].notna() & (rs['smiles'].astype(str).str.len() > 2)].copy()
    rs_clean['qc_bad'] = rs_clean['qc_incompatible'].fillna(0).astype(str).isin(['1', '1.0', 'True']).astype(int)
    rs_clean = rs_clean.sort_values(['name_lower', 'qc_bad', 'purity'], ascending=[True, True, False])
    rs_best = rs_clean.drop_duplicates(subset=['name_lower'], keep='first')

    hub = rd.merge(
        rs_best[['name_lower', 'broad_id', 'smiles', 'InChIKey', 'pubchem_cid']],
        on='name_lower', how='left'
    )
    hub['source'] = 'Broad_Repurposing_Hub'
    print(f'  Hub drugs: {len(hub)}, with SMILES: {hub["smiles"].notna().sum()}')

    # Supplement missing priority clinical renal drugs from clinical_reference_drugs.parquet
    crd = pd.read_parquet(RENALKB_STORE / 'annotations/clinical_reference_drugs.parquet')
    crd['name_lower'] = crd['drug_name'].astype(str).str.strip().str.lower()
    hub_names = set(hub['name_lower'])
    extra_rows = []
    # 1) All missing priority renal drugs
    for nm in sorted(PRIORITY_EXTRA_NAMES):
        if nm in hub_names:
            continue
        hit = crd[crd['name_lower'] == nm]
        if len(hit) == 0:
            hit = crd[crd['name_lower'].str.contains(rf'\b{nm}\b', regex=True, na=False)]
        if len(hit) > 0:
            r = hit.iloc[0]
            smi = str(r['canonical_smiles'] or '')
            if len(smi) > 2 and smi != 'None':
                phase = 'Launched' if bool(r['is_approved']) else f'Phase {r["max_clinical_phase"]}'
                extra_rows.append({
                    'pert_iname': str(r['drug_name']).lower(),
                    'name_lower': nm,
                    'clinical_phase': phase,
                    'moa': str(r['action_type'] or 'clinical renal reference'),
                    'target': '',
                    'disease_area': 'nephrology',
                    'indication': str(r['renal_indications_json'] or ''),
                    'broad_id': str(r['chembl_id'] or ''),
                    'smiles': smi,
                    'InChIKey': str(r['inchikey'] or ''),
                    'pubchem_cid': np.nan,
                    'source': 'Clinical_Reference_Renal',
                })
                hub_names.add(nm)
    # 2) Also check compoundinfo_beta.txt for any remaining missing priority drugs
    ci = pd.read_csv(ROOT / 'data/raw/lincs2020_level3/compoundinfo_beta.txt', sep='\t')
    ci['name_lower'] = ci['cmap_name'].astype(str).str.strip().str.lower()
    for nm in sorted(PRIORITY_EXTRA_NAMES):
        if nm in hub_names:
            continue
        hit = ci[(ci['name_lower'] == nm) & ci['canonical_smiles'].notna()]
        if len(hit) > 0:
            r = hit.iloc[0]
            extra_rows.append({
                'pert_iname': str(r['cmap_name']).lower(),
                'name_lower': nm,
                'clinical_phase': 'Phase 2/3',
                'moa': str(r['moa'] or ''),
                'target': str(r['target'] or ''),
                'disease_area': 'nephrology',
                'indication': '',
                'broad_id': str(r['pert_id'] or ''),
                'smiles': str(r['canonical_smiles']),
                'InChIKey': str(r['inchi_key'] or ''),
                'pubchem_cid': np.nan,
                'source': 'LINCS_Clinical_Supplement',
            })
            hub_names.add(nm)

    if extra_rows:
        print(f'  Added {len(extra_rows)} extra renal clinical drugs:', [r['name_lower'] for r in extra_rows])
        hub = pd.concat([hub, pd.DataFrame(extra_rows)], ignore_index=True)

    # Also add clinical_phase == Approved/Phase 4 drugs from clinical_reference_drugs if not already present (cap clean)
    # First standardize existing hub + extras with RDKit
    lfc = rdMolStandardize.LargestFragmentChooser()
    print('[build] Standardizing SMILES via RDKit (largest organic fragment)...', flush=True)
    records = []
    seen_bad = 0
    for idx, row in hub.iterrows():
        if idx % 1000 == 0:
            print(f'  std progress {idx}/{len(hub)} ({time.time()-t0:.1f}s)', flush=True)
        raw_smi = row['smiles']
        if pd.isna(raw_smi) or not str(raw_smi).strip():
            seen_bad += 1
            continue
        s_str = str(raw_smi).strip()
        # Handle occasional multi-component or malformed SMILES
        mol = Chem.MolFromSmiles(s_str)
        if mol is None:
            seen_bad += 1
            continue
        try:
            mol_l = lfc.choose(mol)
            if mol_l is None or mol_l.GetNumAtoms() < 2:
                mol_l = mol
            Chem.SanitizeMol(mol_l)
            # Keep organic molecules with at least 1 carbon atom and heavy atoms <= 150
            has_c = any(a.GetAtomicNum() == 6 for a in mol_l.GetAtoms())
            if not has_c or mol_l.GetNumHeavyAtoms() < 3 or mol_l.GetNumHeavyAtoms() > 100:
                seen_bad += 1
                continue
            can_smi = Chem.MolToSmiles(mol_l, isomericSmiles=True, canonical=True)
            ik = Chem.MolToInchiKey(mol_l)
            if not ik or len(ik) < 14:
                seen_bad += 1
                continue
            ik14 = ik[:14]
        except Exception:
            seen_bad += 1
            continue
        records.append({
            'pert_iname': str(row['pert_iname']).strip(),
            'name_lower': str(row['name_lower']).strip(),
            'clinical_phase': str(row['clinical_phase']) if pd.notna(row['clinical_phase']) else 'Unknown',
            'moa': str(row['moa']) if pd.notna(row['moa']) else '',
            'target': str(row['target']) if pd.notna(row['target']) else '',
            'disease_area': str(row['disease_area']) if pd.notna(row['disease_area']) else '',
            'indication': str(row['indication']) if pd.notna(row['indication']) else '',
            'broad_id': str(row['broad_id']) if pd.notna(row['broad_id']) else '',
            'pubchem_cid': str(row['pubchem_cid']) if pd.notna(row['pubchem_cid']) else '',
            'canonical_smiles': can_smi,
            'inchikey': ik,
            'inchikey_14': ik14,
            'heavy_atoms': int(mol_l.GetNumHeavyAtoms()),
            'source': str(row['source']),
        })
    print(f'  Standardized valid organic compounds: {len(records)}, skipped invalid/inorganic/macro: {seen_bad}')
    lib_df = pd.DataFrame(records)

    # Deduplicate by inchikey_14 (prefer drugs with clinical_phase != Unknown, richer MOA, Broad Hub)
    phase_rank = {
        'Launched': 0, 'Phase 3': 1, 'Phase 2/Phase 3': 2, 'Phase 2': 3,
        'Phase 1/Phase 2': 4, 'Phase 1': 5, 'Preclinical': 6, 'Withdrawn': 7, 'Unknown': 8
    }
    lib_df['_pr'] = lib_df['clinical_phase'].map(phase_rank).fillna(6)
    lib_df['_has_moa'] = (lib_df['moa'].str.len() > 0).astype(int)
    lib_df = lib_df.sort_values(['inchikey_14', '_pr', '_has_moa'], ascending=[True, True, False])
    lib_df = lib_df.drop_duplicates(subset=['inchikey_14'], keep='first').drop(columns=['_pr', '_has_moa'])
    lib_df = lib_df.sort_values('name_lower').reset_index(drop=True)
    print(f'  Deduplicated unique inchikey_14 library size: {len(lib_df)}')

    # Attach FDA DIRIL nephrotoxicity annotations (both by inchikey_14 and name_lower)
    diril_raw = pd.read_parquet(RENALKB_STORE / 'annotations/diril.parquet')
    diril_ik = diril_raw.dropna(subset=['inchikey14', 'label']).drop_duplicates('inchikey14').set_index('inchikey14')['label'].to_dict()
    diril_nm = diril_raw.dropna(subset=['name_lower', 'label']).drop_duplicates('name_lower').set_index('name_lower')['label'].to_dict()
    diril_neph = pd.read_parquet(RENALKB_STORE / 'annotations/nephrotoxicity_diril.parquet')
    cp_idx = pd.read_parquet(RENALKB_STORE / 'cp_index.parquet')
    rk_comp = pd.read_parquet(RENALKB_STORE / 'chem/compounds.parquet')
    rk_comp['ik14'] = rk_comp['inchikey'].astype(str).str[:14]
    pert_to_ik14 = rk_comp.set_index('pert_id')['ik14'].to_dict()
    diril_neph['ik14'] = diril_neph['pert_id'].map(pert_to_ik14)
    for _, r in diril_neph.dropna(subset=['ik14', 'diril_label']).iterrows():
        diril_ik.setdefault(str(r['ik14']), int(r['diril_label']))

    d_labels = []
    for _, r in lib_df.iterrows():
        ik = r['inchikey_14']
        nm = r['name_lower']
        if ik in diril_ik:
            d_labels.append(int(diril_ik[ik]))
        elif nm in diril_nm:
            d_labels.append(int(diril_nm[nm]))
        elif nm.replace('-', ' ') in diril_nm:
            d_labels.append(int(diril_nm[nm.replace('-', ' ')]))
        else:
            d_labels.append(-1)
    lib_df['diril_label'] = d_labels
    print(f'  DIRIL nephrotoxicity mapped: {(lib_df["diril_label"] >= 0).sum()} drugs '
          f'(toxic={(lib_df["diril_label"] == 1).sum()}, non-toxic={(lib_df["diril_label"] == 0).sum()})')

    # Map experimental L1000 consensus profile row index (from renalkb pan_cp_zscore.npy)
    cp_m = cp_idx[['matrix_row_idx', 'pert_id', 'pert_iname', 'n_sigs', 'n_renal_sigs', 'tas_renal']].copy()
    cp_m['ik14'] = cp_m['pert_id'].map(pert_to_ik14)
    cp_m['name_lower'] = cp_m['pert_iname'].astype(str).str.strip().str.lower()
    cp_best = cp_m.sort_values(['n_sigs', 'n_renal_sigs'], ascending=[False, False])
    ik_to_lincs_row = cp_best.dropna(subset=['ik14']).drop_duplicates('ik14').set_index('ik14')['matrix_row_idx'].to_dict()
    nm_to_lincs_row = cp_best.drop_duplicates('name_lower').set_index('name_lower')['matrix_row_idx'].to_dict()

    lincs_rows = []
    for _, r in lib_df.iterrows():
        ik, nm = r['inchikey_14'], r['name_lower']
        if ik in ik_to_lincs_row:
            lincs_rows.append(int(ik_to_lincs_row[ik]))
        elif nm in nm_to_lincs_row:
            lincs_rows.append(int(nm_to_lincs_row[nm]))
        else:
            lincs_rows.append(-1)
    lib_df['lincs_row_idx'] = lincs_rows
    lib_df['has_exp_l1000'] = lib_df['lincs_row_idx'] >= 0
    print(f'  Experimental L1000 mapped: {lib_df["has_exp_l1000"].sum()} / {len(lib_df)} ({100*lib_df["has_exp_l1000"].mean():.1f}%)')

    # Also check lincs_clean overlap for independent renal injury module audit
    l_k = pd.read_parquet(ROOT / 'data/processed/lincs_clean/lincs_kidney_obs.parquet', columns=['inchikey_14', 'cell_id'])
    lk_iks = set(l_k['inchikey_14'].astype(str))
    lib_df['in_lincs_kidney'] = lib_df['inchikey_14'].isin(lk_iks)
    print(f'  In lincs_clean kidney cells: {lib_df["in_lincs_kidney"].sum()}')

    # Compute ECFP4 (2048, r=2) and Morgan-r3 (1024, r=3, GPS exact)
    N = len(lib_df)
    smis = lib_df['canonical_smiles'].tolist()
    print(f'[build] Computing ECFP4 (2048, r=2) & Morgan-r3 (1024, r=3) for {N} drugs...', flush=True)
    ecfp4 = np.zeros((N, 2048), dtype=np.uint8)
    morgan_r3 = np.zeros((N, 1024), dtype=np.uint8)
    for i, smi in enumerate(smis):
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        bv2 = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048, useFeatures=False)
        ecfp4[i] = np.frombuffer(bv2.ToBitString().encode('ascii'), dtype=np.uint8) - ord('0')
        bv3 = AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=1024, useFeatures=False)
        morgan_r3[i] = np.frombuffer(bv3.ToBitString().encode('ascii'), dtype=np.uint8) - ord('0')

    # Compute RDKit 20d descriptors using EXACT LINCS scaler from RenCure/cache/rdkit_desc_cache.npz
    print('[build] Computing RDKit 20d descriptors (exact LINCS scaler)...', flush=True)
    def _rd1(smi):
        return compute_rdkit_desc_20([smi])[0]
    from concurrent.futures import ProcessPoolExecutor, TimeoutError as FTimeout
    rd_raw = np.zeros((N, 20), dtype=np.float32)
    for i, smi in enumerate(smis):
        if i % 1000 == 0:
            print(f'  rdkit progress {i}/{N} ({time.time()-t0:.1f}s)', flush=True)
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        from rdkit.Chem import Descriptors, QED, rdMolDescriptors
        # Guard BertzCT on very large macrocycles (known RDKit O(n^4) slowdown)
        ha = mol.GetNumHeavyAtoms()
        bct = Descriptors.BertzCT(mol) if ha <= 65 else 2500.0
        vals = [
            Descriptors.MolWt(mol), Descriptors.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol),
            rdMolDescriptors.CalcNumHBD(mol), rdMolDescriptors.CalcNumHBA(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol), rdMolDescriptors.CalcNumAromaticRings(mol),
            rdMolDescriptors.CalcNumAliphaticRings(mol), rdMolDescriptors.CalcFractionCSP3(mol),
            ha, rdMolDescriptors.CalcNumRings(mol), rdMolDescriptors.CalcLabuteASA(mol),
            Descriptors.MolMR(mol), QED.qed(mol), bct,
            rdMolDescriptors.CalcNumHeteroatoms(mol), Descriptors.NumValenceElectrons(mol),
            Descriptors.Chi0v(mol), Descriptors.Kappa1(mol), Descriptors.HallKierAlpha(mol),
        ]
        arr = np.asarray(vals, dtype=np.float32)
        rd_raw[i] = np.where(np.isfinite(arr), arr, 0.0)
    rd_lincs = np.load(RENCURE_CACHE / 'rdkit_desc_cache.npz', allow_pickle=True)
    p_lo = rd_lincs['p_lo'].astype(np.float32)
    p_hi = rd_lincs['p_hi'].astype(np.float32)
    d_mean = rd_lincs['desc_mean'].astype(np.float32)
    d_std = np.maximum(rd_lincs['desc_std'].astype(np.float32), 1e-6)
    rd_clip = np.clip(rd_raw, p_lo, p_hi)
    rd_z = np.clip((rd_clip - d_mean) / d_std, -10.0, 10.0).astype(np.float32)
    rd_z = np.nan_to_num(rd_z, nan=0.0, posinf=10.0, neginf=-10.0)

    # Verify RDKit 20d alignment against 5 drugs present in rdkit_desc_cache.npz
    rd_lincs_dz = rd_lincs['desc_z']
    cache_smi_map = {str(s): j for j, s in enumerate(rd_lincs['smiles'].tolist())}
    n_chk, max_diff = 0, 0.0
    for i, smi in enumerate(smis):
        if smi in cache_smi_map:
            diff = float(np.max(np.abs(rd_z[i] - rd_lincs_dz[cache_smi_map[smi]])))
            max_diff = max(max_diff, diff)
            n_chk += 1
            if n_chk >= 10:
                break
    print(f'  RDKit 20d exact alignment check: {n_chk} drugs checked, max_abs_diff = {max_diff:.6f}')
    assert n_chk >= 5 and max_diff < 1e-3, f'RDKit alignment failed: max_diff={max_diff}'

    # Reuse Uni-Mol 512d cache
    u_lincs = np.load(BENCH_CACHE / 'unimol_512_by_ik14.npz', allow_pickle=True)
    u_lincs_emb = u_lincs['emb_512'].astype(np.float32)
    lincs_map = {str(k): u_lincs_emb[j] for j, k in enumerate(u_lincs['inchikey_14'].tolist())}
    # Also check rptec_mol_features.npz
    u_rp = np.load(RENCURE_CACHE / 'rptec_mol_features.npz', allow_pickle=True)
    u_rp_emb = u_rp['emb_512'].astype(np.float32)
    for j, k in enumerate(u_rp['inchikey_14'].tolist()):
        lincs_map.setdefault(str(k), u_rp_emb[j])

    reused_mask = np.zeros(N, dtype=bool)
    emb_512 = np.zeros((N, 512), dtype=np.float32)
    for i, ik in enumerate(lib_df['inchikey_14'].tolist()):
        if ik in lincs_map:
            emb_512[i] = lincs_map[ik]
            reused_mask[i] = True
    print(f'  Uni-Mol cache reused: {reused_mask.sum()} / {N}; need new encoding: {(~reused_mask).sum()}')

    # Verify required anchor drugs are present
    lib_names = set(lib_df['name_lower'].tolist())
    missing = [a for a in REQUIRED_ANCHORS if a not in lib_names]
    print(f'  Required anchors check: {len(REQUIRED_ANCHORS) - len(missing)}/{len(REQUIRED_ANCHORS)} present. Missing: {missing}')
    if missing:
        for m in missing:
            hits = lib_df[lib_df['name_lower'].str.contains(m.split('-')[0], na=False)]['name_lower'].tolist()[:5]
            print(f'    near matches for {m}: {hits}')

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lib_df.to_parquet(CACHE_DIR / 'compound_library.parquet', index=False)
    np.savez_compressed(
        CACHE_DIR / 'library_mol_features_pre_unimol.npz',
        inchikey_14=lib_df['inchikey_14'].to_numpy(dtype=object),
        canonical_smiles=lib_df['canonical_smiles'].to_numpy(dtype=object),
        ecfp4_2048=ecfp4,
        morgan_r3_1024=morgan_r3,
        rdkit_20=rd_z,
        unimol_512=emb_512,
        reused_mask=reused_mask,
    )
    print(f'[build] DONE in {time.time()-t0:.1f}s -> saved compound_library.parquet (N={N})')


def _unimol_fixed_batch(m, items, remap, n_types, device, batch_size=32):
    import torch
    N = len(items)
    out = np.zeros((N, 512), dtype=np.float32)
    for st in range(0, N, batch_size):
        sub = items[st:st + batch_size]
        bsz = len(sub)
        max_len = max(len(it['src_tokens']) for it in sub)
        tok_b = np.zeros((bsz, max_len), dtype=np.int64)  # pad_id = 0
        dist_b = np.zeros((bsz, max_len, max_len), dtype=np.float32)
        coord_b = np.zeros((bsz, max_len, 3), dtype=np.float32)
        et_b = np.zeros((bsz, max_len, max_len), dtype=np.int64)
        for bi, it in enumerate(sub):
            L = len(it['src_tokens'])
            tok = np.array([remap.get(int(t), int(t)) for t in it['src_tokens']], dtype=np.int64)
            tok_b[bi, :L] = tok
            dist_b[bi, :L, :L] = it['src_distance'].astype(np.float32)
            coord_b[bi, :L, :] = it['src_coord'].astype(np.float32)
            et_b[bi, :L, :L] = tok[:, None] * n_types + tok[None, :]
        with torch.no_grad():
            cv = m(
                torch.from_numpy(tok_b).to(device),
                torch.from_numpy(dist_b).to(device),
                torch.from_numpy(coord_b).to(device),
                torch.from_numpy(et_b).to(device),
                return_repr=True,
                return_atomic_reprs=False,
            )
        arr = cv.detach().cpu().numpy().astype(np.float32)
        out[st:st + bsz] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def stage_unimol(chunk_size: int = 250) -> None:
    import torch
    from unimol_tools import UniMolRepr
    from unimol_tools.data import DataHub

    torch.set_num_threads(24)
    pre = np.load(CACHE_DIR / 'library_mol_features_pre_unimol.npz', allow_pickle=True)
    smis = pre['canonical_smiles'].tolist()
    emb_pre = pre['unimol_512'].astype(np.float32)
    reused = pre['reused_mask'].astype(bool)

    print('[unimol] Initializing UniMolRepr with EXACT mol.dict.txt token remap...', flush=True)
    clf = UniMolRepr(data_type='molecule', remove_hs=False, use_gpu=False)
    m = clf.model
    m.padding_idx = 0
    m.eval()
    device = torch.device('cpu')
    n_types = len(m.dictionary)
    # Fix unimol_tools 0.1.6 Dictionary order mismatch: [CLS]=0->1, [UNK]=1->3, [PAD]=2->0, [SEP]=3->2
    remap = {0: 1, 1: 3, 2: 0, 3: 2}

    # Critical weight-space verification on 5 already-cached drugs!
    reused_idx = np.where(reused)[0]
    chk_idx = reused_idx[:5]
    chk_smis = [smis[i] for i in chk_idx]
    dh_chk = DataHub(data=chk_smis, task='repr', is_train=False, **clf.params)
    chk_res = _unimol_fixed_batch(m, dh_chk.data['unimol_input'], remap, n_types, device, batch_size=5)
    cos_sims = []
    for k, idx in enumerate(chk_idx):
        a, b = emb_pre[idx], chk_res[k]
        cs = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        cos_sims.append(cs)
    print(f'[unimol] Fixed weight-space cosine on 5 cached drugs: {[round(c, 5) for c in cos_sims]} (min={min(cos_sims):.5f})', flush=True)
    print(f'[unimol] Norm check: fixed={np.linalg.norm(chk_res, axis=1).mean():.4f} vs cached={np.linalg.norm(emb_pre[chk_idx], axis=1).mean():.4f}', flush=True)
    assert min(cos_sims) > 0.99, f'Uni-Mol weight-space mismatch! min cosine={min(cos_sims):.5f}'

    # Encode missing compounds with checkpointing every chunk
    need_idx = np.where(~reused)[0]
    ckpt_path = CACHE_DIR / 'unimol_new_ckpt.npz'
    done_emb = np.zeros((len(need_idx), 512), dtype=np.float32)
    done_flag = np.zeros(len(need_idx), dtype=bool)
    if ckpt_path.exists():
        ck = np.load(ckpt_path)
        if len(ck['done_flag']) == len(need_idx):
            done_emb = ck['done_emb'].astype(np.float32)
            done_flag = ck['done_flag'].astype(bool)
            print(f'[unimol] Resumed checkpoint: {done_flag.sum()}/{len(need_idx)} done', flush=True)

    todo = np.where(~done_flag)[0]
    t0 = time.time()
    for start in range(0, len(todo), chunk_size):
        batch_pos = todo[start:start + chunk_size]
        batch_smis = [smis[need_idx[p]] for p in batch_pos]
        try:
            dh = DataHub(data=batch_smis, task='repr', is_train=False, **clf.params)
            items = dh.data['unimol_input']
            assert len(items) == len(batch_pos), f'DataHub len mismatch: {len(items)} vs {len(batch_pos)}'
            cls_repr = _unimol_fixed_batch(m, items, remap, n_types, device, batch_size=32)
            done_emb[batch_pos] = cls_repr
            done_flag[batch_pos] = True
        except Exception as e:
            print(f'  chunk error at {start}: {e} -> per-molecule safe fallback', flush=True)
            for p, smi in zip(batch_pos, batch_smis):
                try:
                    dh1 = DataHub(data=[smi], task='repr', is_train=False, **clf.params)
                    v = _unimol_fixed_batch(m, dh1.data['unimol_input'], remap, n_types, device, batch_size=1)[0]
                    done_emb[p] = v
                except Exception as e2:
                    print(f'    FAIL mol idx={need_idx[p]}: {e2}', flush=True)
                    done_emb[p] = 0.0
                done_flag[p] = True
        np.savez(ckpt_path, need_idx=need_idx, done_emb=done_emb, done_flag=done_flag)
        elapsed = time.time() - t0
        n_done = int(done_flag.sum())
        rate = max(start + len(batch_pos), 1) / max(elapsed, 1e-3)
        eta = (len(need_idx) - n_done) / max(rate, 1e-3)
        norms_c = np.linalg.norm(done_emb[batch_pos], axis=1)
        print(f'  [unimol] {n_done}/{len(need_idx)} done | norm_mean={norms_c[norms_c>0].mean():.2f} | {elapsed:.1f}s elapsed (~{eta:.0f}s ETA)', flush=True)
    print(f'[unimol] COMPLETE in {time.time()-t0:.1f}s', flush=True)


def stage_finalize() -> None:
    lib_df = pd.read_parquet(CACHE_DIR / 'compound_library.parquet')
    pre = np.load(CACHE_DIR / 'library_mol_features_pre_unimol.npz', allow_pickle=True)
    emb_512 = pre['unimol_512'].astype(np.float32).copy()
    reused = pre['reused_mask'].astype(bool)

    ck = np.load(CACHE_DIR / 'unimol_new_ckpt.npz')
    need_idx = ck['need_idx']
    done_emb = ck['done_emb'].astype(np.float32)
    done_flag = ck['done_flag'].astype(bool)
    assert done_flag.all(), f'Not all Uni-Mol embeddings computed: {done_flag.sum()}/{len(done_flag)}'
    emb_512[need_idx] = done_emb

    # Filter out any rare molecule whose newly computed Uni-Mol vector is identically zero
    norms = np.linalg.norm(emb_512, axis=1)
    good = norms > 1e-6
    print(f'[finalize] Valid nonzero Uni-Mol embeddings: {good.sum()}/{len(good)}')
    if not good.all():
        print('  Dropping zero-norm Uni-Mol molecules:', lib_df.loc[~good, 'pert_iname'].tolist()[:10])
        lib_df = lib_df.loc[good].reset_index(drop=True)
        emb_512 = emb_512[good]
        ecfp4 = pre['ecfp4_2048'][good]
        morgan_r3 = pre['morgan_r3_1024'][good]
        rdkit_20 = pre['rdkit_20'][good]
    else:
        ecfp4 = pre['ecfp4_2048']
        morgan_r3 = pre['morgan_r3_1024']
        rdkit_20 = pre['rdkit_20']

    assert np.isfinite(emb_512).all() and np.isfinite(rdkit_20).all()
    assert len(lib_df) >= 6000, f'Library too small: {len(lib_df)}'

    lib_df.to_parquet(CACHE_DIR / 'compound_library.parquet', index=False)
    np.savez_compressed(
        CACHE_DIR / 'library_mol_features.npz',
        inchikey_14=lib_df['inchikey_14'].to_numpy(dtype=object),
        pert_iname=lib_df['pert_iname'].to_numpy(dtype=object),
        unimol_512=emb_512,
        ecfp4_2048=ecfp4,
        morgan_r3_1024=morgan_r3,
        rdkit_20=rdkit_20,
    )
    lib_names = set(lib_df['name_lower'].tolist())
    missing = [a for a in REQUIRED_ANCHORS if a not in lib_names]
    print(f'[finalize] SAVED final library: N={len(lib_df)} compounds, anchors missing={missing}')
    print(f'  clinical_phase breakdown: {lib_df["clinical_phase"].value_counts().to_dict()}')
    print(f'  has_exp_l1000={lib_df["has_exp_l1000"].sum()}, diril_annotated={(lib_df["diril_label"]>=0).sum()}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['build', 'unimol', 'finalize'], required=True)
    ap.add_argument('--chunk_size', type=int, default=250)
    args = ap.parse_args()
    if args.stage == 'build':
        stage_build()
    elif args.stage == 'unimol':
        stage_unimol(args.chunk_size)
    else:
        stage_finalize()
