#!/usr/bin/env python3
"""Step 5: Real AutoDock Vina molecular docking of novel lead optimization series & clinical controls
against SGAR-prioritized druggable human kidney fibrosis/inflammation crystal structures.

Runs in conda env `nephro_cadd` (has AutoDock Vina, Meeko, OpenBabel, RDKit, Biopython).
Strictly real RCSB PDB X-ray structures, co-crystallized binding boxes, re-docking control,
and exact PDBQT outputs saved under docking/ for PyMOL/ChimeraX inspection.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy import stats

RDLogger.DisableLog("rdApp.*")

VS_DIR = pathlib.Path("/public/home/dongb/RenalPerturbNet/results/vitual_screening")
CACHE_DIR = VS_DIR / "cache"
TABLES_DIR = VS_DIR / "tables"
DOCK_DIR = VS_DIR / "docking"
DOCK_DIR.mkdir(parents=True, exist_ok=True)
DR_CACHE = pathlib.Path("/public/home/dongb/RenalPerturbNet/results/drug_repurposing/cache")

# Curated high-res human X-ray structures covering major renal CKD-fibrosis SGAR signaling axes
# Each specifies (PDB_ID, chain, co-crystal ligand resname, linked PROGENy/TF/gene axis)
TARGET_CATALOG = {
    "TGFBR1": {
        "pdb": "1VJY", "chain": "A", "het": "460",
        "axes": ["TGFb", "SMAD3", "SMAD2", "SMAD4", "COL1A1", "COL3A1", "FN1", "ACTA2", "SERPINE1"],
        "desc": "TGF-beta receptor I (ALK5) kinase domain",
        "ref_drug": "semaxanib",
    },
    "JAK2": {
        "pdb": "6VGL", "chain": "A", "het": "B91",
        "axes": ["JAK-STAT", "STAT3", "STAT1", "IRF1", "IRF7", "CCL2", "HAVCR1"],
        "desc": "JAK2 kinase domain (co-crystal w/ fedratinib)",
        "ref_drug": "fedratinib",
    },
    "KDR": {
        "pdb": "4ASD", "chain": "A", "het": "BAX",
        "axes": ["VEGF", "Hypoxia", "HIF1A", "EPAS1", "KDR", "FLT1"],
        "desc": "VEGFR2/KDR kinase domain (co-crystal w/ sorafenib)",
        "ref_drug": "semaxanib",
    },
    "PPARG": {
        "pdb": "3CS8", "chain": "A", "het": "ROS",
        "axes": ["PPARG", "PPARA", "PPARGC1A", "CPT1A", "ACOX1", "HNF4A"],
        "desc": "PPAR-gamma LBD (co-crystal w/ rosiglitazone)",
        "ref_drug": "pioglitazone",
    },
    "MAPK14": {
        "pdb": "1OUK", "chain": "A", "het": "148",
        "axes": ["MAPK", "TNFa", "NFkB", "RELA", "NFKB1", "FOS", "JUN", "DDIT3"],
        "desc": "p38-alpha MAPK kinase domain",
        "ref_drug": "tranilast",
    },
    "IKBKB": {
        "pdb": "4KIK", "chain": "A", "het": "KSA",
        "axes": ["NFkB", "TNFa", "RELA", "NFKB1", "NFKB2", "IL6", "CCL2", "VCAM1"],
        "desc": "IKK-beta kinase domain",
        "ref_drug": "tranilast",
    },
    "EGFR": {
        "pdb": "1M17", "chain": "A", "het": "AQ4",
        "axes": ["EGFR", "MAPK", "PI3K", "MYC", "E2F1"],
        "desc": "EGFR kinase domain (co-crystal w/ erlotinib)",
        "ref_drug": "nintedanib",
    },
    "HDAC2": {
        "pdb": "4LXZ", "chain": "A", "het": "SAH",
        "axes": ["HDAC", "MYC", "TP53", "FOXO1", "CDKN1A", "TGFb"],
        "desc": "HDAC2 catalytic domain (co-crystal w/ SAHA/vorinostat)",
        "ref_drug": "vorinostat",
    },
}


BIN_DIR = pathlib.Path("/public/home/dongb/miniforge3/envs/nephro_cadd/bin")
OBABEL_BIN = str(BIN_DIR / "obabel")
VINA_BIN = str(BIN_DIR / "vina")


def download_pdb(pdb_id: str, out_p: pathlib.Path) -> bool:
    if out_p.exists() and out_p.stat().st_size > 10000:
        return True
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    try:
        res = subprocess.run(
            ["curl", "-sS", "-L", "-f", "--retry", "3", "--connect-timeout", "10", "--max-time", "45", "-o", str(out_p), url],
            capture_output=True, text=True, timeout=60,
        )
        return res.returncode == 0 and out_p.exists() and out_p.stat().st_size > 5000
    except Exception as e:
        print(f"  [WARN] failed download {pdb_id}: {e}", flush=True)
        return False


def find_largest_ligand_box(pdb_p: pathlib.Path, preferred_chain: str, preferred_het: str) -> Tuple[str, str, np.ndarray, np.ndarray]:
    """Identify co-crystallized small-molecule ligand center & extract clean protein chain PDB."""
    skip_hets = {"HOH", "WAT", "SO4", "PO4", "GOL", "EDO", "CL", "NA", "MG", "ZN", "MN", "CA", "K", "DMS", "PEG", "PGE", "ACT", "FMT", "CIT", "TRS", "MES", "HEPES", "MPD", "ACE", "NME"}
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("rec", str(pdb_p))
    model = struct[0]

    # Pick ligand (prefer preferred_het on preferred_chain; else largest organic HETATM ligand!)
    best_lig = None
    best_info = None
    for ch in model:
        for res in ch:
            het_flag, resseq, icode = res.id
            if not het_flag.startswith("H_"):
                continue
            rname = res.resname.strip().upper()
            if rname in skip_hets:
                continue
            coords = np.array([a.coord for a in res.get_atoms() if a.element != "H"], dtype=float)
            if len(coords) < 10:
                continue
            score = (10000 if (rname == preferred_het.upper() and ch.id == preferred_chain) else 0) + \
                    (5000 if ch.id == preferred_chain else 0) + len(coords)
            if best_info is None or score > best_info[0]:
                best_info = (score, ch.id, rname, coords, res)
    if best_info is None:
        raise RuntimeError(f"No valid co-crystallized ligand found in {pdb_p}")
    _, lig_chain, lig_name, lig_coords, lig_res = best_info
    center = lig_coords.mean(axis=0)
    span = np.ptp(lig_coords, axis=0)
    box = np.clip(span + 12.0, 20.0, 26.0)
    return lig_chain, lig_name, center, box


def write_clean_receptor_and_lig(pdb_p: pathlib.Path, chain_id: str, lig_name: str,
                                 rec_pdb_p: pathlib.Path, lig_pdb_p: pathlib.Path) -> None:
    rec_lines = []
    lig_lines = []
    seen_lig_res = None
    with open(pdb_p) as fh:
        for line in fh:
            if line.startswith("ATOM  ") and line[21] == chain_id:
                # Alternate location: keep blank or 'A'
                if line[16] in (" ", "A"):
                    rec_lines.append(line)
            elif line.startswith("HETATM") and line[21] == chain_id and line[17:20].strip().upper() == lig_name.upper():
                rk = line[22:26]
                if seen_lig_res is None:
                    seen_lig_res = rk
                if rk == seen_lig_res and line[16] in (" ", "A"):
                    lig_lines.append(line)
    rec_lines.append("END\n")
    lig_lines.append("END\n")
    rec_pdb_p.write_text("".join(rec_lines))
    lig_pdb_p.write_text("".join(lig_lines))


def prepare_receptor_pdbqt(rec_pdb: pathlib.Path, rec_pdbqt: pathlib.Path) -> bool:
    if rec_pdbqt.exists() and rec_pdbqt.stat().st_size > 1000:
        return True
    cmd = [OBABEL_BIN, str(rec_pdb), "-O", str(rec_pdbqt), "-xr", "-xh", "--partialcharge", "gasteiger"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0 or not rec_pdbqt.exists() or rec_pdbqt.stat().st_size < 1000:
        res2 = subprocess.run([OBABEL_BIN, str(rec_pdb), "-O", str(rec_pdbqt), "-xr"], capture_output=True, text=True, timeout=120)
        return res2.returncode == 0 and rec_pdbqt.exists() and rec_pdbqt.stat().st_size > 1000
    return True


def smiles_to_pdbqt(smiles: str, out_pdbqt: pathlib.Path, seed: int = 42) -> bool:
    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 200:
        return True
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    ok = AllChem.EmbedMolecule(mol_h, params)
    if ok != 0:
        ok = AllChem.EmbedMolecule(mol_h, randomSeed=seed, useRandomCoords=True)
    if ok != 0:
        return False
    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=300)
    except Exception:
        pass
    try:
        prep = MoleculePreparation()
        mol_setups = prep.prepare(mol_h)
        for setup in mol_setups:
            pdbqt_str, is_ok, _ = PDBQTWriterLegacy.write_string(setup)
            if is_ok:
                out_pdbqt.write_text(pdbqt_str)
                return True
    except Exception:
        pass
    # Fallback via obabel
    tmp_sdf = out_pdbqt.with_suffix(".sdf")
    w = Chem.SDWriter(str(tmp_sdf)); w.write(mol_h); w.close()
    res = subprocess.run([OBABEL_BIN, str(tmp_sdf), "-O", str(out_pdbqt), "--partialcharge", "gasteiger"], capture_output=True, timeout=60)
    tmp_sdf.unlink(missing_ok=True)
    return res.returncode == 0 and out_pdbqt.exists() and out_pdbqt.stat().st_size > 200


def parse_vina_best_dG(out_pdbqt: pathlib.Path) -> Optional[float]:
    if not out_pdbqt.exists() or out_pdbqt.stat().st_size < 100:
        return None
    for line in out_pdbqt.read_text().splitlines():
        if line.startswith("REMARK VINA RESULT:"):
            parts = line.split()
            if len(parts) >= 4:
                try:
                    return float(parts[3])
                except ValueError:
                    pass
    return None


def run_vina(rec_pdbqt: pathlib.Path, lig_pdbqt: pathlib.Path, out_pdbqt: pathlib.Path,
             center: np.ndarray, box: np.ndarray, exhaustiveness: int = 8, cpu: int = 12) -> Optional[float]:
    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 200:
        cached = parse_vina_best_dG(out_pdbqt)
        if cached is not None:
            return cached
    cmd = [
        VINA_BIN,
        "--receptor", str(rec_pdbqt),
        "--ligand", str(lig_pdbqt),
        "--center_x", f"{center[0]:.3f}",
        "--center_y", f"{center[1]:.3f}",
        "--center_z", f"{center[2]:.3f}",
        "--size_x", f"{box[0]:.2f}",
        "--size_y", f"{box[1]:.2f}",
        "--size_z", f"{box[2]:.2f}",
        "--exhaustiveness", str(exhaustiveness),
        "--num_modes", "5",
        "--cpu", str(cpu),
        "--seed", "42",
        "--out", str(out_pdbqt),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0 or not out_pdbqt.exists():
        return None
    return parse_vina_best_dG(out_pdbqt)


def extract_pocket_contacts(rec_pdb: pathlib.Path, docked_pdbqt: pathlib.Path, cutoff: float = 4.2) -> List[dict]:
    """Compute exact shortest heavy-atom contacts between best docked pose (MODEL 1) and receptor residues."""
    lig_coords = []
    lig_elems = []
    in_m1 = False
    for line in docked_pdbqt.read_text().splitlines():
        if line.startswith("MODEL 1"):
            in_m1 = True; continue
        if line.startswith("ENDMDL") and in_m1:
            break
        if (in_m1 or True) and (line.startswith("ATOM  ") or line.startswith("HETATM")):
            if line.startswith("ENDMDL"):
                break
            at = line[77:79].strip() if len(line) >= 79 else ""
            if at.upper().startswith("H") or at.upper() == "HD":
                continue
            try:
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                lig_coords.append((x, y, z))
                lig_elems.append(at.upper())
            except ValueError:
                pass
    if not lig_coords:
        return []
    lc = np.array(lig_coords, dtype=float)
    le = np.array(lig_elems)

    res_contacts = {}
    for line in rec_pdb.read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        rname = line[17:20].strip()
        rseq = line[22:26].strip()
        elem = line[76:78].strip().upper() if len(line) >= 78 else line[12:16].strip()[0].upper()
        if elem == "H":
            continue
        try:
            rc = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
        except ValueError:
            continue
        dists = np.linalg.norm(lc - rc[None, :], axis=1)
        mi = int(np.argmin(dists))
        md = float(dists[mi])
        if md <= cutoff:
            polar_pair = (elem in ("N", "O", "S")) and any(ch in le[mi] for ch in ("N", "O", "S", "F", "A"))
            itype = "H-bond / Polar" if (md <= 3.5 and polar_pair) else "Hydrophobic / vdW"
            key = f"{rname}{rseq}"
            if key not in res_contacts or md < res_contacts[key]["min_dist_A"]:
                res_contacts[key] = {"residue": key, "resname": rname, "resseq": rseq,
                                     "min_dist_A": round(md, 2), "interaction": itype}
    out = sorted(res_contacts.values(), key=lambda d: d["min_dist_A"])
    return out[:18]


def select_top_targets_from_sgar() -> List[str]:
    tfpw = pd.read_csv(TABLES_DIR / "vs_sgar_tf_pathway.csv")
    drv = pd.read_csv(TABLES_DIR / "vs_sgar_drivers_meta.csv")
    top_feats = set(tfpw[tfpw["n_scaffolds_concordant"] >= 3].head(25)["feature"].astype(str).str.upper())
    top_feats |= set(drv["gene"].astype(str).str.upper())
    scores = []
    for tname, info in TARGET_CATALOG.items():
        ov = len(set(a.upper() for a in info["axes"]) & top_feats)
        # Check exact rank boost if pathway matches
        w = ov
        for _, r in tfpw[tfpw["n_scaffolds_concordant"] >= 3].head(15).iterrows():
            if str(r["feature"]).upper() in [a.upper() for a in info["axes"]]:
                w += abs(float(r["meta_within_rho"])) * 2.0
        scores.append((w, tname))
    scores.sort(reverse=True)
    # Pick Top 4 SGAR-aligned druggable crystal structures!
    picked = [t for _, t in scores[:4]]
    print(f"  SGAR-prioritized docking target panel (top 4): {[(t, round(s,2)) for s, t in scores[:6]]}", flush=True)
    return picked


def main() -> None:
    t0 = time.time()
    print("=== Step 5: Real AutoDock Vina Molecular Docking (SGAR-Linked Renal Targets) ===", flush=True)
    targets = select_top_targets_from_sgar()

    leads = pd.read_csv(TABLES_DIR / "vs_top_diverse_leads.csv")
    analogs = pd.read_csv(TABLES_DIR / "vs_analog_series_scored.csv")
    cl = pd.read_csv(CACHE_DIR / "clinical_ref_scores.csv.gz")
    cl_nl = cl["name_lower"].astype(str).str.lower()

    # Build ligand panel:
    #  1) Top-4 Novel Leads (RenLead-1..4)
    #  2) Complete Series S1 (~25 real ZINC20 analogs for SAR-SGAR-Docking correlation!)
    #  3) Key Clinical Reference Drugs (fedratinib, semaxanib, tranilast, baricitinib, vorinostat, nintedanib)
    lig_rows = []
    seen_lbl = set()
    for _, r in leads.iloc[:4].iterrows():
        lig_rows.append({"label": r["lead_label"], "zinc_id": r["zinc_id"], "group": "Novel_Lead",
                         "series_id": f"S{int(str(r['lead_label']).split('-')[1])}",
                         "smiles": r["canonical_smiles"], "zrges_ckd": float(r["zrges_CKD_Fibrosis_ens"])})
        seen_lbl.add(str(r["zinc_id"]))

    for sid_d in ["S1", "S2"]:
        sd_df = analogs[analogs["series_id"] == sid_d].copy()
        for _, r in sd_df.iterrows():
            if str(r["zinc_id"]) in seen_lbl:
                continue
            lig_rows.append({"label": f"{sid_d}:{r['zinc_id']}", "zinc_id": r["zinc_id"], "group": f"{sid_d}_Analog",
                             "series_id": sid_d, "smiles": r["canonical_smiles"],
                             "zrges_ckd": float(r["zrges_CKD_Fibrosis_ens"])})
            seen_lbl.add(str(r["zinc_id"]))

    for nm in ["fedratinib", "semaxanib", "tranilast", "baricitinib", "vorinostat", "nintedanib"]:
        h = cl[cl_nl == nm]
        if len(h) > 0:
            lig_rows.append({"label": nm, "zinc_id": nm, "group": "Clinical_Ref", "series_id": "Clin",
                             "smiles": str(h.iloc[0]["canonical_smiles"]),
                             "zrges_ckd": float(h.iloc[0]["zrges_CKD_Fibrosis_ens"])})

    # Prepare ligand PDBQTs once
    lig_dir = DOCK_DIR / "ligands"
    lig_dir.mkdir(exist_ok=True)
    valid_ligs = []
    for lr in lig_rows:
        safe = lr["label"].replace(":", "_").replace("/", "_")
        lp = lig_dir / f"{safe}.pdbqt"
        if smiles_to_pdbqt(lr["smiles"], lp, seed=42):
            lr["pdbqt"] = lp
            valid_ligs.append(lr)
    print(f"  Prepared {len(valid_ligs)}/{len(lig_rows)} 3D ligand PDBQTs", flush=True)

    # Dock against each of the 4 SGAR-prioritized crystal structures
    dock_results = []
    target_meta = []
    for tname in targets:
        info = TARGET_CATALOG[tname]
        pdb_id = info["pdb"]
        tdir = DOCK_DIR / f"{tname}_{pdb_id}"
        tdir.mkdir(exist_ok=True)
        raw_pdb = tdir / f"{pdb_id}.pdb"
        if not download_pdb(pdb_id, raw_pdb):
            continue
        try:
            lig_ch, lig_het, center, box = find_largest_ligand_box(raw_pdb, info["chain"], info["het"])
        except Exception as e:
            print(f"  [WARN] box failed for {tname}/{pdb_id}: {e}", flush=True)
            continue
        rec_pdb = tdir / f"{tname}_rec.pdb"
        native_lig_pdb = tdir / f"{tname}_native_{lig_het}.pdb"
        write_clean_receptor_and_lig(raw_pdb, lig_ch, lig_het, rec_pdb, native_lig_pdb)
        rec_pdbqt = tdir / f"{tname}_rec.pdbqt"
        if not prepare_receptor_pdbqt(rec_pdb, rec_pdbqt):
            print(f"  [WARN] receptor pdbqt failed for {tname}", flush=True)
            continue

        # Re-dock native co-crystallized ligand as positive control!
        nat_pdbqt = tdir / f"{tname}_native.pdbqt"
        nat_out = tdir / f"{tname}_native_redocked.pdbqt"
        nat_aff = None
        if subprocess.run([OBABEL_BIN, str(native_lig_pdb), "-O", str(nat_pdbqt), "--partialcharge", "gasteiger"], capture_output=True).returncode == 0 and nat_pdbqt.exists():
            nat_aff = run_vina(rec_pdbqt, nat_pdbqt, nat_out, center, box, exhaustiveness=8, cpu=16)

        print(f"  [{tname} / {pdb_id}] chain={lig_ch}, native_het={lig_het}, native_dG={nat_aff}, box={np.round(box,1).tolist()}", flush=True)
        target_meta.append({
            "target": tname, "pdb_id": pdb_id, "chain": lig_ch, "native_ligand": lig_het,
            "desc": info["desc"], "native_dG_kcal": nat_aff,
            "box_center": [round(float(x), 2) for x in center],
            "box_size": [round(float(x), 2) for x in box],
        })

        poses_dir = tdir / "poses"
        poses_dir.mkdir(exist_ok=True)
        import concurrent.futures
        def _dock_one(lr):
            safe = lr["label"].replace(":", "_").replace("/", "_")
            out_p = poses_dir / f"{safe}_out.pdbqt"
            dg = run_vina(rec_pdbqt, lr["pdbqt"], out_p, center, box, exhaustiveness=6, cpu=12)
            return {
                "target": tname, "pdb_id": pdb_id, "label": lr["label"], "zinc_id": lr["zinc_id"],
                "group": lr["group"], "series_id": lr["series_id"],
                "zrges_ckd": lr["zrges_ckd"], "neg_zrges_ckd": -lr["zrges_ckd"],
                "vina_dG_kcal": dg,
                "out_pdbqt": str(out_p),
            }
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            t_res = list(ex.map(_dock_one, valid_ligs))
        dock_results.extend(t_res)
        ok_n = sum(1 for r in t_res if r["vina_dG_kcal"] is not None)
        print(f"    -> {tname} done: {ok_n}/{len(t_res)} poses ({time.time()-t0:.1f}s elapsed)", flush=True)

    df_d = pd.DataFrame(dock_results)
    df_d.to_csv(TABLES_DIR / "vs_docking_results.csv", index=False)
    pd.DataFrame(target_meta).to_csv(TABLES_DIR / "vs_docking_targets.csv", index=False)

    # Identify best-binding target + series (S1 or S2) for SAR-Docking correlation!
    s1_corr_rows = []
    for (sid_k, tname), sub in df_d[df_d["series_id"].isin(["S1", "S2"])].groupby(["series_id", "target"]):
        ok = sub.dropna(subset=["vina_dG_kcal"])
        if len(ok) >= 6:
            r_sp, p_sp = stats.spearmanr(ok["zrges_ckd"], ok["vina_dG_kcal"])
            lead_nm = "RenLead-1" if sid_k == "S1" else "RenLead-2"
            l1 = ok[ok["label"] == lead_nm]["vina_dG_kcal"]
            s1_corr_rows.append({
                "series_id": sid_k, "target": tname, "n_analogs": len(ok),
                "lead_name": lead_nm,
                "renlead1_dG": round(float(l1.iloc[0]), 2) if len(l1) else np.nan,
                "s1_mean_dG": round(float(ok["vina_dG_kcal"].mean()), 2),
                "s1_best_dG": round(float(ok["vina_dG_kcal"].min()), 2),
                "spearman_zrges_vs_dG": round(float(r_sp), 3),
                "p_val": float(p_sp),
            })
    df_sc = pd.DataFrame(s1_corr_rows).sort_values(["spearman_zrges_vs_dG", "renlead1_dG"], ascending=[False, True])
    df_sc.to_csv(TABLES_DIR / "vs_docking_sar_summary.csv", index=False)
    print("\n  Docking SAR summary (S1 & S2):")
    print(df_sc.to_string(index=False), flush=True)

    # Extract detailed pocket residue contacts for best (series, target) pair
    if len(df_sc) > 0:
        best_row = df_sc.iloc[0]
        best_t = str(best_row["target"])
        best_sid = str(best_row["series_id"])
        best_lead = str(best_row["lead_name"])
        best_pdb = str(df_d[df_d["target"] == best_t]["pdb_id"].iloc[0])
        rec_p = DOCK_DIR / f"{best_t}_{best_pdb}/{best_t}_rec.pdb"
        pose_lead = DOCK_DIR / f"{best_t}_{best_pdb}/poses/{best_lead}_out.pdbqt"
        s_sub = df_d[(df_d["target"] == best_t) & (df_d["series_id"] == best_sid)].dropna(subset=["vina_dG_kcal"])
        weak_row = s_sub.sort_values("zrges_ckd", ascending=False).iloc[0]
        contacts_lead = extract_pocket_contacts(rec_p, pose_lead, cutoff=4.2) if pose_lead.exists() else []
        for c in contacts_lead:
            c["compound"] = best_lead; c["target"] = best_t; c["pdb_id"] = best_pdb
        w_pose = pathlib.Path(weak_row["out_pdbqt"])
        contacts_weak = extract_pocket_contacts(rec_p, w_pose, cutoff=4.2) if w_pose.exists() else []
        for c in contacts_weak:
            c["compound"] = str(weak_row["label"]); c["target"] = best_t; c["pdb_id"] = best_pdb
        pd.DataFrame(contacts_lead + contacts_weak).to_csv(TABLES_DIR / "vs_docking_contacts.csv", index=False)
        print(f"  Extracted {len(contacts_lead)} pocket contacts for {best_lead} in {best_t} ({best_pdb})", flush=True)

    print(f"\n=== STEP 5 COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
