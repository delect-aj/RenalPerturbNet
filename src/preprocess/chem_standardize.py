"""Chemical structure standardization, applicability domain filtering, and Butina clustering."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, SaltRemover, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

RDLogger.DisableLog("rdApp.*")

# Standard organic non-metal elements allowed in the organic small-molecule domain
ALLOWED_ORGANIC_ATOMIC_NUMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}
MIN_MOL_WT = 60.0
MAX_MOL_WT = 1500.0
INVALID_TOKENS = {"", "na", "n/a", "nan", "none", "null", "-666", "restricted", "dmso", "vehicle"}


class ChemStandardizer:
    """Thread/process-safe RDKit organic small-molecule standardizer."""

    def __init__(self) -> None:
        self.salt_remover = SaltRemover.SaltRemover()
        self.uncharger = rdMolStandardize.Uncharger()
        params = rdMolStandardize.CleanupParameters()
        params.tautomerRemoveSp3Stereo = False
        params.tautomerRemoveBondStereo = False
        self.tautomer_enum = rdMolStandardize.TautomerEnumerator(params)
        self.morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def standardize_smiles(self, raw_smiles: str) -> Optional[dict]:
        """Standardize one SMILES string and enforce the organic small-molecule domain.

        Returns None if invalid, inorganic, metal-containing, multi-drug mixture, or outside [60, 1500] Da.
        """
        if raw_smiles is None or (isinstance(raw_smiles, float) and np.isnan(raw_smiles)):
            return None
        smi = str(raw_smiles).strip()
        if not smi or smi.lower() in INVALID_TOKENS:
            return None

        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() <= 0:
            return None

        # 1. Strip standard salt counterions; reject multi-component organic mixtures
        stripped = self.salt_remover.StripMol(mol, dontRemoveEverything=True)
        frags = Chem.GetMolFrags(stripped, asMols=True, sanitizeFrags=True)
        if not frags:
            return None
        large_frags = [f for f in frags if f.GetNumHeavyAtoms() >= 5]
        if len(large_frags) > 1:
            # Multi-drug mixture: reject unless fragments are identical
            frag_inks = {Chem.MolToInchiKey(f)[:14] for f in large_frags if Chem.MolToInchiKey(f)}
            if len(frag_inks) > 1:
                return None
        parent = max(frags, key=lambda f: (any(a.GetAtomicNum() == 6 for a in f.GetAtoms()), f.GetNumHeavyAtoms()))

        # 2. Enforce organic carbon + zero metal/inorganic atoms
        atomic_nums = {a.GetAtomicNum() for a in parent.GetAtoms()}
        if 6 not in atomic_nums:
            return None
        if not atomic_nums.issubset(ALLOWED_ORGANIC_ATOMIC_NUMS):
            return None

        # 3. Neutralize charges and canonicalize tautomer preserving sp3 & bond stereo
        try:
            parent = self.uncharger.uncharge(parent)
            Chem.SanitizeMol(parent)
            parent = self.tautomer_enum.Canonicalize(parent)
            Chem.SanitizeMol(parent)
        except Exception:
            return None

        mol_wt = float(Descriptors.MolWt(parent))
        if not (MIN_MOL_WT <= mol_wt <= MAX_MOL_WT):
            return None

        try:
            can_smiles = Chem.MolToSmiles(parent, canonical=True, isomericSmiles=True)
            inchikey = Chem.MolToInchiKey(parent)
        except Exception:
            return None

        if not inchikey or len(inchikey) < 14:
            return None
        inchikey_14 = inchikey[:14]

        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=parent)
            if not scaffold:
                scaffold = f"ACYCLIC_{inchikey_14}"
        except Exception:
            scaffold = f"ACYCLIC_{inchikey_14}"

        try:
            qed_val = float(QED.qed(parent))
        except Exception:
            qed_val = np.nan

        return {
            "canonical_smiles": can_smiles,
            "inchikey": inchikey,
            "inchikey_14": inchikey_14,
            "murcko_scaffold": scaffold,
            "mol_wt": mol_wt,
            "mol_logp": float(Descriptors.MolLogP(parent)),
            "tpsa": float(Descriptors.TPSA(parent)),
            "hbd": int(Descriptors.NumHDonors(parent)),
            "hba": int(Descriptors.NumHAcceptors(parent)),
            "rot_bonds": int(Descriptors.NumRotatableBonds(parent)),
            "ring_count": int(Descriptors.RingCount(parent)),
            "aromatic_rings": int(Descriptors.NumAromaticRings(parent)),
            "fraction_csp3": float(Descriptors.FractionCSP3(parent)),
            "heavy_atoms": int(parent.GetNumHeavyAtoms()),
            "qed": qed_val,
        }

    def ecfp4_bitvect(self, canonical_smiles: str):
        mol = Chem.MolFromSmiles(canonical_smiles)
        if mol is None:
            return None
        return self.morgan_gen.GetFingerprint(mol)


def assign_butina_clusters(
    unique_smiles_df: pd.DataFrame,
    smiles_col: str = "canonical_smiles",
    key_col: str = "inchikey_14",
    tanimoto_cutoff: float = 0.4,
) -> pd.DataFrame:
    """Cluster unique compounds (deduplicated by inchikey_14) via Taylor-Butina on ECFP4 (2048-bit, r=2).

    tanimoto_cutoff=0.4 uses distance threshold 1 - 0.4 = 0.6 so compounds in different
    clusters have centroid Tanimoto <= 0.4 (preventing scaffold/analog leakage).
    """
    std = ChemStandardizer()
    dedup = (
        unique_smiles_df[[key_col, smiles_col]]
        .dropna()
        .drop_duplicates(subset=[key_col])
        .sort_values(key_col)
        .reset_index(drop=True)
    )
    fps = []
    keep_idx = []
    for i, smi in enumerate(dedup[smiles_col].tolist()):
        fp = std.ecfp4_bitvect(smi)
        if fp is not None:
            fps.append(fp)
            keep_idx.append(i)

    dedup = dedup.iloc[keep_idx].reset_index(drop=True)
    n = len(fps)
    if n == 0:
        dedup["butina_cluster"] = pd.Series(dtype=str)
        return dedup

    # Compute lower-triangular Tanimoto distance matrix efficiently using BulkTanimotoSimilarity
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend([1.0 - s for s in sims])

    dist_thresh = 1.0 - float(tanimoto_cutoff)
    clusters = Butina.ClusterData(dists, n, dist_thresh, isDistData=True)
    cluster_ids = [""] * n
    for cid, members in enumerate(clusters):
        label = f"BUTINA_04_{cid:05d}"
        for m_idx in members:
            cluster_ids[m_idx] = label

    dedup["butina_cluster"] = cluster_ids
    return dedup


_UNIT_RE = re.compile(r"\s+")


def convert_dose_to_uM(dose_val: float, unit: str, mol_wt: float) -> tuple[float, float]:
    """Convert concentration value + unit into (dose_uM, log10_dose). Returns (nan, nan) if unconvertible."""
    if dose_val is None or unit is None:
        return (np.nan, np.nan)
    try:
        val = float(dose_val)
    except Exception:
        return (np.nan, np.nan)
    if not np.isfinite(val) or val <= 0:
        return (np.nan, np.nan)

    u = _UNIT_RE.sub("", str(unit).strip().lower()).replace("μ", "u").replace("µ", "u")
    factor_uM = {
        "um": 1.0,
        "umol/l": 1.0,
        "micromolar": 1.0,
        "nm": 1e-3,
        "nmol/l": 1e-3,
        "nanomolar": 1e-3,
        "pm": 1e-6,
        "pmol/l": 1e-6,
        "picomolar": 1e-6,
        "mm": 1e3,
        "mmol/l": 1e3,
        "millimolar": 1e3,
        "m": 1e6,
        "mol/l": 1e6,
        "molar": 1e6,
    }
    if u in factor_uM:
        dose_uM = val * factor_uM[u]
    elif u in {"ng/ml", "ug/l"}:
        if not (mol_wt and np.isfinite(mol_wt) and mol_wt > 0):
            return (np.nan, np.nan)
        dose_uM = val / float(mol_wt)
    elif u in {"ug/ml", "mg/l"}:
        if not (mol_wt and np.isfinite(mol_wt) and mol_wt > 0):
            return (np.nan, np.nan)
        dose_uM = (val * 1e3) / float(mol_wt)
    elif u in {"mg/ml", "g/l"}:
        if not (mol_wt and np.isfinite(mol_wt) and mol_wt > 0):
            return (np.nan, np.nan)
        dose_uM = (val * 1e6) / float(mol_wt)
    else:
        return (np.nan, np.nan)

    if not np.isfinite(dose_uM) or dose_uM <= 0:
        return (np.nan, np.nan)
    return (float(dose_uM), float(np.log10(dose_uM + 1e-4)))


def parse_dose_string(dose_str: str, mol_wt: float) -> tuple[float, float]:
    """Parse combined strings like '10 uM', '100 nM', '5 ug/mL'."""
    if not dose_str or pd.isna(dose_str):
        return (np.nan, np.nan)
    m = re.match(r"^\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*([a-zA-Zμµ/]+)\s*$", str(dose_str))
    if not m:
        return (np.nan, np.nan)
    return convert_dose_to_uM(float(m.group(1)), m.group(2), mol_wt)
