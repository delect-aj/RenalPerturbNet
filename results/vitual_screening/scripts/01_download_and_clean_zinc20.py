#!/usr/bin/env python3
"""Step 1: Download & clean large-scale ZINC20 drug-like, clean, in-stock small-molecule library.

Mirrors GPS (Cell 2026) ZINC drug-like in-stock screening, adapted strictly for RenCure:
  - Downloads ZINC20 2D *AA.smi tranches (reactivity A = anodyne/clean, purchasability A = in-stock)
    spanning drug-like MW (C-J: ~250-500 Da) and LogP (B-I: ~0-4.5).
  - Parallel RDKit standardization (salt strip -> largest organic fragment -> canonical SMILES -> InChIKey-14).
  - Lipinski Ro5 + Veber drug-likeness filters (MW 200-500, cLogP -0.5..5.0, HBD<=5, HBA<=10, TPSA<=140, RotB<=10, HA 14-38).
  - Removes PAINS and Brenk reactive/toxic structural alerts.
  - Strict zero-leak novelty exclusion: removes ALL InChIKey-14 overlapping LINCS 2020, RPTEC/TERT1,
    and the 6,611 clinical repurposing library.
  - Computes QED, SA_Score, Fsp3, Bemis-Murcko scaffold, and bit-packed 2048-bit ECFP4 (256 bytes/mol).

Outputs under /public/home/dongb/RenalPerturbNet/results/vitual_screening/:
  - cache/zinc20_clean_meta.parquet
  - cache/zinc20_ecfp4_packed.npy
  - cache/ref_exclusion_ecfp4_packed.npy   (LINCS + RPTEC + Clinical 6,611 for exact GPU Tanimoto novelty!)
  - cache/ref_pos_ecfp4_packed.npy         (CKD/DKD/LN/FSGS positive drugs for Tanimoto novelty!)
  - cache/zinc20_qc_counts.json
"""
from __future__ import annotations

import concurrent.futures
import json
import multiprocessing as mp
import os
import pathlib
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import AllChem, Descriptors, FilterCatalog, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore

ROOT = pathlib.Path("/public/home/dongb/RenalPerturbNet")
VS_DIR = ROOT / "results/vitual_screening"
RAW_DIR = VS_DIR / "data/zinc20"
CACHE_DIR = VS_DIR / "cache"
RAW_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Drug-like ZINC20 tranches: MW C..J (~250-500 Da), LogP B..I (~0-4.5), reactivity A (clean), purchasability A (in-stock)
MW_LETTERS = "CDEFGHIJ"
LP_LETTERS = "BCDEFGHI"
TRANCHES = [f"{m}{l}AA" for m in MW_LETTERS for l in LP_LETTERS]

MAX_RAW_PER_TRANCHE = 60000  # Stratified cap across MW x LogP so library is balanced & <= ~1.5M raw
TARGET_MAX_RAW = 1_500_000

POSITIVES_CKD_DKD = {
    "bi-2536", "vorinostat", "entinostat", "panobinostat", "trichostatin-a",
    "valproic-acid", "belinostat", "romidepsin", "mocetinostat", "pirfenidone",
    "nintedanib", "bardoxolone-methyl", "empagliflozin", "dapagliflozin",
    "canagliflozin", "finerenone", "losartan", "valsartan", "irbesartan",
    "telmisartan", "candesartan", "olmesartan", "captopril", "lisinopril",
    "enalapril", "ramipril", "spironolactone", "eplerenone", "atrasentan",
    "baricitinib", "tofacitinib", "ruxolitinib", "sirolimus", "everolimus",
    "pioglitazone", "rosiglitazone", "fenofibrate", "metformin", "pentoxifylline",
    "dexamethasone", "prednisolone", "prednisone", "methylprednisolone",
    "hydrocortisone", "tacrolimus", "cyclosporin-a", "mycophenolate-mofetil",
    "mycophenolic-acid", "azathioprine", "cyclophosphamide", "hydroxychloroquine",
    "barasertib", "tretinoin", "isotretinoin", "fedratinib", "tranilast",
    "lovastatin", "semaxanib", "palovarotene", "ozagrel", "encorafenib",
    "selexipag", "nelfinavir", "pacritinib", "ursolic-acid",
}


def download_tranche(tr: str) -> Tuple[str, Optional[pathlib.Path], int]:
    t2 = tr[:2]
    out_p = RAW_DIR / f"{tr}.smi"
    if out_p.exists() and out_p.stat().st_size > 200:
        n_lines = sum(1 for _ in open(out_p, "rb")) - 1
        return tr, out_p, max(0, n_lines)
    url = f"https://files.docking.org/2D/{t2}/{tr}.smi"
    tmp_p = RAW_DIR / f".{tr}.smi.tmp"
    try:
        res = subprocess.run(
            ["curl", "-sS", "-f", "--retry", "2", "--connect-timeout", "8", "--max-time", "45", "-o", str(tmp_p), url],
            capture_output=True, text=True, timeout=60,
        )
        if res.returncode == 0 and tmp_p.exists() and tmp_p.stat().st_size > 100:
            # Quick sanity check it's not an HTML 404 page
            with open(tmp_p, "rb") as fh:
                head = fh.read(64)
            if b"<html" in head.lower() or b"<!doc" in head.lower():
                tmp_p.unlink(missing_ok=True)
                return tr, None, 0
            tmp_p.rename(out_p)
            n_lines = sum(1 for _ in open(out_p, "rb")) - 1
            return tr, out_p, max(0, n_lines)
        tmp_p.unlink(missing_ok=True)
        return tr, None, 0
    except Exception:
        tmp_p.unlink(missing_ok=True)
        return tr, None, 0


# Worker globals for fast fork-free / low-overhead multiprocessing
_PAINS_CAT = None
_BRENK_CAT = None
_EXCLUDE_IK = None


def _init_worker(exclude_ik_set: set) -> None:
    global _PAINS_CAT, _BRENK_CAT, _EXCLUDE_IK
    p1 = FilterCatalog.FilterCatalogParams()
    p1.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    _PAINS_CAT = FilterCatalog.FilterCatalog(p1)
    p2 = FilterCatalog.FilterCatalogParams()
    p2.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    _BRENK_CAT = FilterCatalog.FilterCatalog(p2)
    _EXCLUDE_IK = exclude_ik_set


def _process_chunk(args: Tuple[str, List[Tuple[str, str]]]):
    tranche, rows = args
    kept = []
    fp_list = []
    stats = {"n_raw": len(rows), "n_invalid": 0, "n_ro5_veber": 0, "n_pains": 0, "n_brenk": 0, "n_overlap": 0, "n_kept": 0}
    for smi_raw, zid in rows:
        if "." in smi_raw:
            smi_raw = max(smi_raw.split("."), key=len)
        mol = Chem.MolFromSmiles(smi_raw)
        if mol is None:
            stats["n_invalid"] += 1
            continue
        ha = mol.GetNumHeavyAtoms()
        if ha < 14 or ha > 38:
            stats["n_ro5_veber"] += 1
            continue
        # Organic check (only typical medicinal chemistry atoms: H, C, N, O, F, P, S, Cl, Br, I)
        ok_atoms = True
        has_c = False
        for a in mol.GetAtoms():
            z = a.GetAtomicNum()
            if z == 6:
                has_c = True
            elif z not in (7, 8, 9, 15, 16, 17, 35, 53):
                ok_atoms = False
                break
        if not (has_c and ok_atoms):
            stats["n_invalid"] += 1
            continue
        mw = Descriptors.MolWt(mol)
        if mw < 200.0 or mw > 500.0:
            stats["n_ro5_veber"] += 1
            continue
        logp = Descriptors.MolLogP(mol)
        if logp < -0.5 or logp > 5.0:
            stats["n_ro5_veber"] += 1
            continue
        hbd = rdMolDescriptors.CalcNumHBD(mol)
        hba = rdMolDescriptors.CalcNumHBA(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        rotb = rdMolDescriptors.CalcNumRotatableBonds(mol)
        if hbd > 5 or hba > 10 or tpsa > 140.0 or rotb > 10:
            stats["n_ro5_veber"] += 1
            continue
        if _PAINS_CAT.HasMatch(mol):
            stats["n_pains"] += 1
            continue
        if _BRENK_CAT.HasMatch(mol):
            stats["n_brenk"] += 1
            continue
        try:
            ik = Chem.MolToInchiKey(mol)
            if not ik or len(ik) < 14:
                stats["n_invalid"] += 1
                continue
            ik14 = ik[:14]
        except Exception:
            stats["n_invalid"] += 1
            continue
        if ik14 in _EXCLUDE_IK:
            stats["n_overlap"] += 1
            continue
        try:
            can_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            qed_v = float(QED.qed(mol))
            sa_v = float(sascorer.calculateScore(mol))
            fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
            n_rings = int(rdMolDescriptors.CalcNumRings(mol))
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048, useFeatures=False)
            bits = np.frombuffer(bv.ToBitString().encode("ascii"), dtype=np.uint8) - ord("0")
            packed = np.packbits(bits)
        except Exception:
            stats["n_invalid"] += 1
            continue
        kept.append((zid, tranche, can_smi, ik14, scaf, mw, logp, tpsa, hbd, hba, rotb, ha, n_rings, fsp3, qed_v, sa_v))
        fp_list.append(packed)
        stats["n_kept"] += 1
    fp_arr = np.vstack(fp_list) if fp_list else np.empty((0, 256), dtype=np.uint8)
    return kept, fp_arr, stats


def build_exclusion_and_ref_fps() -> Tuple[set, np.ndarray, np.ndarray, dict]:
    print("[1/4] Building strict zero-leak exclusion sets & reference ECFP4 matrices...", flush=True)
    excl_iks = set()
    ref_fps_packed = []
    seen_ref = set()

    def _add_fp_from_bits_or_smi(ik14: str, smi: Optional[str] = None, bits: Optional[np.ndarray] = None) -> None:
        if not ik14 or len(ik14) < 14:
            return
        ik14 = ik14[:14]
        excl_iks.add(ik14)
        if ik14 in seen_ref:
            return
        if bits is not None:
            b = np.asarray(bits, dtype=np.uint8)
            if b.shape == (2048,):
                ref_fps_packed.append(np.packbits(b))
                seen_ref.add(ik14)
                return
        if smi:
            m = Chem.MolFromSmiles(str(smi))
            if m is not None:
                bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useFeatures=False)
                arr = np.frombuffer(bv.ToBitString().encode("ascii"), dtype=np.uint8) - ord("0")
                ref_fps_packed.append(np.packbits(arr))
                seen_ref.add(ik14)

    # A) 6,611 clinical repurposing library (has exact ecfp4_2048!)
    cl = pd.read_parquet(ROOT / "results/drug_repurposing/cache/compound_library.parquet")
    lmf = np.load(ROOT / "results/drug_repurposing/cache/library_mol_features.npz", allow_pickle=True)
    cl_ecfp = lmf["ecfp4_2048"]
    cl_iks = cl["inchikey_14"].astype(str).tolist()
    pos_fps = []
    pos_names = []
    for i, ik in enumerate(cl_iks):
        _add_fp_from_bits_or_smi(ik, bits=cl_ecfp[i])
        if str(cl.loc[i, "name_lower"]).lower() in POSITIVES_CKD_DKD:
            pos_fps.append(np.packbits(np.asarray(cl_ecfp[i], dtype=np.uint8)))
            pos_names.append(str(cl.loc[i, "name_lower"]))
    n_clin = len(seen_ref)

    # B) RPTEC/TERT1 151 compounds
    rp = pd.read_parquet(ROOT / "data/processed/human_kidney_perturb/rptec_obs.parquet")
    ik_col = next((c for c in rp.columns if "inchikey_14" in c.lower()), None)
    if ik_col is None:
        ik_col = next((c for c in rp.columns if "inchikey" in c.lower()), None)
    sm_col = next((c for c in rp.columns if "smiles" in c.lower()), None)
    if ik_col:
        for idx, row in rp.drop_duplicates(subset=[ik_col]).iterrows():
            _add_fp_from_bits_or_smi(str(row[ik_col]), smi=row[sm_col] if sm_col else None)
    n_after_rp = len(seen_ref)

    # C) LINCS 2020 full training compounds (non-kidney + kidney obs + compoundinfo_beta)
    n_lincs_iks = 0
    for pq in [
        ROOT / "data/processed/lincs_clean/lincs_nonkidney_obs.parquet",
        ROOT / "data/processed/lincs_clean/lincs_kidney_obs.parquet",
    ]:
        if pq.exists():
            d = pd.read_parquet(pq)
            ic = next((c for c in d.columns if "inchikey_14" in c.lower() or "inchikey" in c.lower()), None)
            sc = next((c for c in d.columns if "smiles" in c.lower()), None)
            if ic:
                dd = d.drop_duplicates(subset=[ic])
                n_lincs_iks += len(dd)
                for _, r in dd.iterrows():
                    _add_fp_from_bits_or_smi(str(r[ic]), smi=r[sc] if sc else None)
    # Also exclude compoundinfo_beta.txt InChIKey-14 (all LINCS compounds)
    ci_p = ROOT / "data/raw/lincs2020_level3/compoundinfo_beta.txt"
    if ci_p.exists():
        ci = pd.read_csv(ci_p, sep="\t", usecols=lambda c: c in ("inchi_key", "canonical_smiles"))
        ci = ci.dropna(subset=["inchi_key"]).drop_duplicates(subset=["inchi_key"])
        for ik, sm in zip(ci["inchi_key"].astype(str), ci.get("canonical_smiles", [""] * len(ci))):
            _add_fp_from_bits_or_smi(ik[:14], smi=str(sm) if pd.notna(sm) else None)

    ref_arr = np.vstack(ref_fps_packed).astype(np.uint8)
    pos_arr = np.vstack(pos_fps).astype(np.uint8)
    info = {
        "n_excluded_ik14": len(excl_iks),
        "n_ref_unique_fps": int(len(ref_arr)),
        "n_clinical": int(n_clin),
        "n_after_rptec": int(n_after_rp),
        "n_pos_fps": int(len(pos_arr)),
        "pos_names": pos_names,
    }
    print(f"  Exclusion complete: {info['n_excluded_ik14']} unique IK14 | {info['n_ref_unique_fps']} ref FPs | {info['n_pos_fps']} positive FPs", flush=True)
    np.save(CACHE_DIR / "ref_exclusion_ecfp4_packed.npy", ref_arr)
    np.save(CACHE_DIR / "ref_pos_ecfp4_packed.npy", pos_arr)
    return excl_iks, ref_arr, pos_arr, info


def main() -> None:
    t0 = time.time()
    excl_iks, _, _, ref_info = build_exclusion_and_ref_fps()

    print(f"[2/4] Downloading {len(TRANCHES)} ZINC20 drug-like in-stock clean (*AA.smi) tranches (8 threads)...", flush=True)
    downloaded = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for tr, path, n_lines in ex.map(download_tranche, TRANCHES):
            if path is not None and n_lines > 0:
                downloaded.append((tr, path, n_lines))
    total_avail_lines = sum(x[2] for x in downloaded)
    print(f"  Downloaded {len(downloaded)}/{len(TRANCHES)} tranches | total raw lines = {total_avail_lines:,} ({time.time()-t0:.1f}s)", flush=True)
    assert len(downloaded) >= 15 and total_avail_lines >= 200_000, f"Too few ZINC20 molecules downloaded: {total_avail_lines}"

    # Read stratified sample across all downloaded tranches (deterministic seed)
    rng = np.random.default_rng(2026)
    per_tranche_cap = MAX_RAW_PER_TRANCHE
    if total_avail_lines > TARGET_MAX_RAW:
        # Compute proportional-with-floor allocation hitting ~TARGET_MAX_RAW
        weights = np.array([min(x[2], per_tranche_cap) for x in downloaded], dtype=np.float64)
        scale = TARGET_MAX_RAW / weights.sum()
        caps = [max(5000, min(x[2], int(round(min(x[2], per_tranche_cap) * scale)))) for x in downloaded]
    else:
        caps = [x[2] for x in downloaded]

    tasks = []
    total_sampled = 0
    for (tr, p, n_lines), cap in zip(downloaded, caps):
        rows = []
        with open(p, "rt", errors="ignore") as fh:
            hdr = fh.readline()
            for line in fh:
                parts = line.strip().split()
                if len(parts) >= 2:
                    rows.append((parts[0], parts[1]))
        if len(rows) > cap:
            idx = np.sort(rng.choice(len(rows), size=cap, replace=False))
            rows = [rows[i] for i in idx]
        total_sampled += len(rows)
        # Split into chunks of 8,000 for load-balanced multiprocessing
        cs = 8000
        for st in range(0, len(rows), cs):
            tasks.append((tr, rows[st : st + cs]))

    n_workers = min(64, max(8, (os.cpu_count() or 16) - 16))
    print(f"[3/4] RDKit cleaning, PAINS/Brenk, Ro5+Veber, SA, scaffold & ECFP4 on {total_sampled:,} raw mols ({n_workers} workers, {len(tasks)} chunks)...", flush=True)

    agg_stats = {"n_tranches": len(downloaded), "n_raw_available": int(total_avail_lines), "n_raw": 0,
                 "n_invalid": 0, "n_ro5_veber": 0, "n_pains": 0, "n_brenk": 0, "n_overlap": 0, "n_kept_pre_dedup": 0}
    all_rows = []
    all_fps = []
    done_chunks = 0
    t_proc = time.time()
    with mp.Pool(processes=n_workers, initializer=_init_worker, initargs=(excl_iks,)) as pool:
        for kept, fp_arr, st in pool.imap_unordered(_process_chunk, tasks, chunksize=1):
            for k, v in st.items():
                if k == "n_kept":
                    agg_stats["n_kept_pre_dedup"] += v
                else:
                    agg_stats[k] += v
            if kept:
                all_rows.extend(kept)
                all_fps.append(fp_arr)
            done_chunks += 1
            if done_chunks % 20 == 0 or done_chunks == len(tasks):
                rate = agg_stats["n_raw"] / max(time.time() - t_proc, 1e-3)
                print(f"  chunk {done_chunks}/{len(tasks)} | raw={agg_stats['n_raw']:,} | kept={agg_stats['n_kept_pre_dedup']:,} | {rate:,.0f} mol/s", flush=True)

    print("[4/4] Deduplicating by InChIKey-14 & saving parquet + packed ECFP4...", flush=True)
    cols = ["zinc_id", "tranche", "canonical_smiles", "inchikey_14", "scaffold",
            "mw", "logp", "tpsa", "hbd", "hba", "rotb", "heavy_atoms", "n_rings", "fsp3", "qed", "sa_score"]
    df = pd.DataFrame(all_rows, columns=cols)
    fps = np.vstack(all_fps).astype(np.uint8)
    del all_rows, all_fps

    # Deduplicate by InChIKey-14 (keep first occurrence) and also duplicate ZINC IDs
    keep_mask = ~df["inchikey_14"].duplicated(keep="first").to_numpy()
    df = df.loc[keep_mask].reset_index(drop=True)
    fps = fps[keep_mask]

    # Downcast floats for crisp compact storage
    for c in ["mw", "logp", "tpsa", "fsp3", "qed", "sa_score"]:
        df[c] = df[c].astype(np.float32)
    for c in ["hbd", "hba", "rotb", "heavy_atoms", "n_rings"]:
        df[c] = df[c].astype(np.int16)

    agg_stats["n_after_dedup"] = int(len(df))
    agg_stats["n_unique_scaffolds"] = int(df["scaffold"].nunique())
    agg_stats["ref_info"] = ref_info
    agg_stats["elapsed_sec"] = round(time.time() - t0, 1)

    df.to_parquet(CACHE_DIR / "zinc20_clean_meta.parquet", index=False)
    np.save(CACHE_DIR / "zinc20_ecfp4_packed.npy", fps)
    (CACHE_DIR / "zinc20_qc_counts.json").write_text(json.dumps(agg_stats, indent=2))
    print(f"DONE in {time.time()-t0:.1f}s -> N_clean={len(df):,} | unique scaffolds={agg_stats['n_unique_scaffolds']:,}", flush=True)
    print(json.dumps({k: v for k, v in agg_stats.items() if k != "ref_info"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
