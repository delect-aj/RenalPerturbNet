#!/usr/bin/env python3
"""Precompute Uni-Mol 512d and ECFP4/FCFP4 for newly added LINCS 2020 24h compounds."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, inchi
RDLogger.DisableLog('rdApp.*')

BASE = Path('/home/dongbiao/RenalPerturbNet')
RAW = BASE / 'data/raw/lincs2020_level3'
CACHE = BASE / 'results/benchmark/cache'

def main():
    t0 = time.time()
    print('[mol_precomp] Loading LINCS 2020 metadata...', flush=True)
    comp = pd.read_csv(RAW / 'compoundinfo_beta.txt', sep='\t', usecols=['pert_id', 'canonical_smiles', 'inchi_key'], low_memory=False)
    comp = comp.dropna(subset=['pert_id', 'canonical_smiles']).drop_duplicates(subset=['pert_id'])
    comp = comp[comp['canonical_smiles'].astype(str).str.strip().isin(['', 'restricted', '-666', 'nan']) == False]

    inst = pd.read_csv(RAW / 'instinfo_beta.txt', sep='\t', usecols=['pert_id', 'cell_iname', 'pert_type', 'pert_time', 'pert_dose', 'pert_dose_unit', 'rna_plate'], low_memory=False)
    ctl_plates = set(zip(inst.loc[inst['pert_type'] == 'ctl_vehicle', 'rna_plate'], inst.loc[inst['pert_type'] == 'ctl_vehicle', 'cell_iname']))
    trt = inst[(inst['pert_type'] == 'trt_cp') & (inst['pert_time'] == 24.0) & (inst['pert_dose'] > 0) & (inst['pert_dose_unit'] == 'uM')]
    trt = trt[trt[['rna_plate', 'cell_iname']].apply(tuple, axis=1).isin(ctl_plates)]
    used_perts = set(trt['pert_id'].dropna().astype(str))
    comp = comp[comp['pert_id'].astype(str).isin(used_perts)].copy()
    print(f'[mol_precomp] Candidate pert_ids in 24h paired trt_cp: {len(comp):,}', flush=True)

    # Canonicalize with RDKit and derive inchikey_14
    ik14_to_smi = {}
    valid_smis = set()
    for smi in comp['canonical_smiles'].astype(str).unique():
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        csmi = Chem.MolToSmiles(mol, canonical=True)
        try:
            ik = inchi.MolToInchiKey(mol)
        except Exception:
            continue
        if not ik or len(ik) < 14:
            continue
        ik14 = ik[:14]
        valid_smis.add(csmi)
        if ik14 not in ik14_to_smi:
            ik14_to_smi[ik14] = csmi

    print(f'[mol_precomp] Valid RDKit unique ik14={len(ik14_to_smi):,}, unique canonical_smiles={len(valid_smis):,}', flush=True)

    # 1. Update fingerprints_cache_v2.npz (ECFP4 2048 + FCFP4 1024)
    fp_old = np.load(CACHE / 'fingerprints_cache.npz', allow_pickle=True)
    old_smis = [str(s) for s in fp_old['smiles'].tolist()]
    old_smi_set = set(old_smis)
    new_smis = sorted(valid_smis - old_smi_set)
    print(f'[mol_precomp] Fingerprints: existing={len(old_smis):,}, new={len(new_smis):,}', flush=True)
    if new_smis:
        new_ecfp = np.zeros((len(new_smis), 2048), dtype=np.uint8)
        new_fcfp = np.zeros((len(new_smis), 1024), dtype=np.uint8)
        for i, s in enumerate(new_smis):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                eb = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                fb = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024, useFeatures=True)
                new_ecfp[i] = np.frombuffer(eb.ToBitString().encode('ascii'), dtype=np.uint8) - ord('0')
                new_fcfp[i] = np.frombuffer(fb.ToBitString().encode('ascii'), dtype=np.uint8) - ord('0')
        all_smis = np.array(old_smis + new_smis)
        all_ecfp = np.concatenate([fp_old['ecfp4'], new_ecfp], axis=0)
        all_fcfp = np.concatenate([fp_old['fcfp4'], new_fcfp], axis=0)
    else:
        all_smis = fp_old['smiles']
        all_ecfp = fp_old['ecfp4']
        all_fcfp = fp_old['fcfp4']
    np.savez_compressed(CACHE / 'fingerprints_cache_v2.npz', smiles=all_smis, ecfp4=all_ecfp, fcfp4=all_fcfp)
    print(f'[mol_precomp] Saved fingerprints_cache_v2.npz ({len(all_smis):,} smiles) at {time.time()-t0:.1f}s', flush=True)

    # 2. Update unimol_512_by_ik14_v2.npz on GPU
    um_old = np.load(CACHE / 'unimol_512_by_ik14.npz', allow_pickle=True)
    old_iks = [str(x) for x in um_old['inchikey_14'].tolist()]
    old_ik_set = set(old_iks)
    new_iks = sorted(set(ik14_to_smi.keys()) - old_ik_set)
    print(f'[mol_precomp] Uni-Mol: existing={len(old_iks):,}, new={len(new_iks):,}', flush=True)
    if new_iks:
        from unimol_tools import UniMolRepr
        clf = UniMolRepr(data_type='molecule', remove_hs=False, use_gpu=True)
        new_smis_for_um = [ik14_to_smi[ik] for ik in new_iks]
        new_embs = np.zeros((len(new_iks), 512), dtype=np.float32)
        bs = 256
        for s in range(0, len(new_iks), bs):
            e = min(s + bs, len(new_iks))
            chunk_smis = new_smis_for_um[s:e]
            try:
                reprs = clf.get_repr(chunk_smis, return_atomic_reprs=False)
                arr = np.asarray(reprs['cls_repr'], dtype=np.float32)
                new_embs[s:e] = arr
            except Exception as ex:
                print(f'  [warn] batch {s}:{e} failed ({ex}), falling back per-molecule', flush=True)
                for j, smi in enumerate(chunk_smis):
                    try:
                        r = clf.get_repr([smi], return_atomic_reprs=False)
                        new_embs[s + j] = np.asarray(r['cls_repr'][0], dtype=np.float32)
                    except Exception:
                        pass
            if (s // bs) % 5 == 0 or e == len(new_iks):
                print(f'  [unimol] {e}/{len(new_iks)} done ({time.time()-t0:.1f}s)', flush=True)
        all_iks = np.array(old_iks + new_iks, dtype=object)
        all_embs = np.concatenate([um_old['emb_512'].astype(np.float32), new_embs], axis=0)
    else:
        all_iks = um_old['inchikey_14']
        all_embs = um_old['emb_512']
    np.savez_compressed(CACHE / 'unimol_512_by_ik14_v2.npz', inchikey_14=all_iks, emb_512=all_embs)
    print(f'[mol_precomp] Saved unimol_512_by_ik14_v2.npz ({len(all_iks):,} ik14) in {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
