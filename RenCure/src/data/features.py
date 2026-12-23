"""Feature loading, P0 ULM computation, RDKit descriptors, and within-cell plate debiasing."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, QED, rdMolDescriptors

UPSTREAM_ROOT = Path("/home/dongbiao/RenalPerturbNet")
RENCURE_ROOT = UPSTREAM_ROOT / "RenCure"
LINCS_DIR = UPSTREAM_ROOT / "data/processed/lincs_clean"
UPSTREAM_SPLITS_DIR = UPSTREAM_ROOT / "data/splits"
UPSTREAM_CACHE_DIR = UPSTREAM_ROOT / "results/benchmark/cache"
RENCURE_CACHE_DIR = RENCURE_ROOT / "cache"
RENCURE_SPLITS_DIR = RENCURE_ROOT / "splits"

LANDMARK_DIM = 978
CORE_DIM = 2113

RDKIT_DESC_NAMES = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "NumAromaticRings",
    "NumAliphaticRings",
    "FractionCSP3",
    "HeavyAtomCount",
    "RingCount",
    "LabuteASA",
    "MolMR",
    "QED",
    "BertzCT",
    "NumHeteroatoms",
    "NumValenceElectrons",
    "Chi0v",
    "Kappa1",
    "HallKierAlpha",
]


def load_core_gene_space() -> pd.DataFrame:
    df = pd.read_parquet(LINCS_DIR / "core_gene_space.parquet")
    assert len(df) == CORE_DIM
    assert df.iloc[:LANDMARK_DIM]["is_l1000_landmark"].all()
    return df


def build_progeny_matrix(core_df: Optional[pd.DataFrame] = None) -> Tuple[np.ndarray, List[str]]:
    if core_df is None:
        core_df = load_core_gene_space()
    lm_genes = core_df.iloc[:LANDMARK_DIM]["gene_symbol"].astype(str).tolist()
    g2i = {g: i for i, g in enumerate(lm_genes)}
    prog = pd.read_parquet(LINCS_DIR / "decoupler_progeny.parquet")
    pathways = sorted(prog["source"].unique().tolist())
    p2j = {p: j for j, p in enumerate(pathways)}
    W = np.zeros((LANDMARK_DIM, len(pathways)), dtype=np.float32)
    for _, row in prog.iterrows():
        gi = g2i.get(str(row["target"]))
        pj = p2j.get(str(row["source"]))
        if gi is not None and pj is not None:
            W[gi, pj] = float(row["weight"])
    return W, pathways


def build_collectri_matrix(
    collectri_tsv: Path = RENCURE_CACHE_DIR / "collectri_human.tsv",
    core_df: Optional[pd.DataFrame] = None,
    min_targets: int = 5,
    max_tfs: int = 300,
) -> Tuple[np.ndarray, List[str]]:
    if core_df is None:
        core_df = load_core_gene_space()
    lm_genes = core_df.iloc[:LANDMARK_DIM]["gene_symbol"].astype(str).tolist()
    g2i = {g: i for i, g in enumerate(lm_genes)}

    df = pd.read_csv(collectri_tsv, sep="\t", low_memory=False)
    df = df[df["target_genesymbol"].astype(str).isin(g2i)].copy()

    stim = df["is_stimulation"].fillna(False).astype(bool) | df["consensus_stimulation"].fillna(False).astype(bool)
    inhib = df["is_inhibition"].fillna(False).astype(bool) | df["consensus_inhibition"].fillna(False).astype(bool)
    sign = np.where(stim & (~inhib), 1.0, np.where(inhib & (~stim), -1.0, 0.0))
    df["sign"] = sign
    df = df[df["sign"] != 0.0].copy()

    agg = df.groupby(["source_genesymbol", "target_genesymbol"], as_index=False)["sign"].mean()
    agg = agg[agg["sign"].abs() > 1e-6].copy()

    counts = agg.groupby("source_genesymbol")["target_genesymbol"].nunique()
    valid_tfs = counts[counts >= min_targets].sort_values(ascending=False)
    if len(valid_tfs) > max_tfs:
        valid_tfs = valid_tfs.iloc[:max_tfs]
    tfs = sorted(valid_tfs.index.astype(str).tolist())
    tf2j = {tf: j for j, tf in enumerate(tfs)}

    W = np.zeros((LANDMARK_DIM, len(tfs)), dtype=np.float32)
    for _, row in agg.iterrows():
        gi = g2i.get(str(row["target_genesymbol"]))
        tj = tf2j.get(str(row["source_genesymbol"]))
        if gi is not None and tj is not None:
            W[gi, tj] = float(row["sign"])
    return W, tfs


def compute_ulm_tstats(X_978: np.ndarray, W: np.ndarray, batch_size: int = 16384) -> np.ndarray:
    """Vectorized ULM t-statistic computation matching benchmark metrics.py."""
    X = np.asarray(X_978, dtype=np.float32)
    Wf = np.asarray(W, dtype=np.float32)
    G = float(X.shape[1])
    Wc = Wf - Wf.mean(axis=0, keepdims=True)
    W_norm = np.maximum(np.linalg.norm(Wc, axis=0, keepdims=True), 1e-12)

    out = np.zeros((X.shape[0], Wf.shape[1]), dtype=np.float32)
    for start in range(0, X.shape[0], batch_size):
        end = min(start + batch_size, X.shape[0])
        Xb = X[start:end]
        Xc = Xb - Xb.mean(axis=1, keepdims=True)
        X_norm = np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
        r = (Xc @ Wc) / (X_norm @ W_norm)
        r = np.clip(r, -0.999999, 0.999999)
        t_stats = r * np.sqrt((G - 2.0) / np.maximum(1.0 - r ** 2, 1e-12))
        t_stats = np.where(np.isfinite(t_stats), t_stats, 0.0)
        out[start:end] = t_stats.astype(np.float32)
    return out


def compute_rdkit_desc_20(smiles_list: List[str]) -> np.ndarray:
    out = np.zeros((len(smiles_list), len(RDKIT_DESC_NAMES)), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        vals = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            rdMolDescriptors.CalcTPSA(mol),
            rdMolDescriptors.CalcNumHBD(mol),
            rdMolDescriptors.CalcNumHBA(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol),
            rdMolDescriptors.CalcNumAliphaticRings(mol),
            rdMolDescriptors.CalcFractionCSP3(mol),
            mol.GetNumHeavyAtoms(),
            rdMolDescriptors.CalcNumRings(mol),
            rdMolDescriptors.CalcLabuteASA(mol),
            Descriptors.MolMR(mol),
            QED.qed(mol),
            Descriptors.BertzCT(mol),
            rdMolDescriptors.CalcNumHeteroatoms(mol),
            Descriptors.NumValenceElectrons(mol),
            Descriptors.Chi0v(mol),
            Descriptors.Kappa1(mol),
            Descriptors.HallKierAlpha(mol),
        ]
        arr = np.asarray(vals, dtype=np.float32)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        out[i] = arr
    return out


def compute_plate_debiased_deltaX(
    deltaX: np.ndarray,
    control_ids: np.ndarray,
    cell_ids: Optional[np.ndarray] = None,
    train_mask: Optional[np.ndarray] = None,
    shrink_k: float = 10.0,
) -> np.ndarray:
    """Within-cell shrinkage plate DMSO debiasing preserving biological cell mean."""
    dx = np.asarray(deltaX, dtype=np.float32)
    cids = np.asarray(control_ids).astype(str)
    if train_mask is None:
        ref_idx = np.arange(len(dx))
    else:
        ref_idx = np.where(train_mask)[0]

    mu_global = dx[ref_idx].mean(axis=0, dtype=np.float64).astype(np.float32)

    if cell_ids is not None:
        cells = np.asarray(cell_ids).astype(str)
        df_c = pd.DataFrame({"cell": cells[ref_idx], "pos": ref_idx})
        cell_stats: Dict[str, np.ndarray] = {}
        for cell_id, grp in df_c.groupby("cell"):
            pos = grp["pos"].to_numpy()
            n_c = float(len(pos))
            mean_c = dx[pos].mean(axis=0, dtype=np.float64).astype(np.float32)
            w_c = n_c / (n_c + shrink_k)
            cell_stats[cell_id] = w_c * mean_c + (1.0 - w_c) * mu_global

        df_ref = pd.DataFrame({"cid": cids[ref_idx], "cell": cells[ref_idx], "pos": ref_idx})
        plate_stats: Dict[str, np.ndarray] = {}
        plate_anchor: Dict[str, np.ndarray] = {}
        for cid, grp in df_ref.groupby("cid"):
            pos = grp["pos"].to_numpy()
            cell_id = str(grp["cell"].iloc[0])
            anchor = cell_stats.get(cell_id, mu_global)
            n_p = float(len(pos))
            mean_p = dx[pos].mean(axis=0, dtype=np.float64).astype(np.float32)
            w_p = n_p / (n_p + shrink_k)
            plate_stats[cid] = w_p * mean_p + (1.0 - w_p) * anchor
            plate_anchor[cid] = anchor

        out = dx.copy()
        all_df = pd.DataFrame({"cid": cids, "cell": cells, "row": np.arange(len(dx))})
        for cid, grp in all_df.groupby("cid"):
            rows = grp["row"].to_numpy()
            cell_id = str(grp["cell"].iloc[0])
            anchor = plate_anchor.get(cid, cell_stats.get(cell_id, mu_global))
            mu_p = plate_stats.get(cid, anchor)
            out[rows] = dx[rows] - mu_p + anchor
        return out

    # Fallback: global shrinkage if cell_ids not supplied
    df_ref = pd.DataFrame({"cid": cids[ref_idx], "pos": ref_idx})
    plate_stats = {}
    for cid, grp in df_ref.groupby("cid"):
        pos = grp["pos"].to_numpy()
        n_p = float(len(pos))
        mean_p = dx[pos].mean(axis=0, dtype=np.float64).astype(np.float32)
        w_p = n_p / (n_p + shrink_k)
        plate_stats[cid] = w_p * mean_p + (1.0 - w_p) * mu_global

    out = dx.copy()
    all_df = pd.DataFrame({"cid": cids, "row": np.arange(len(dx))})
    for cid, grp in all_df.groupby("cid"):
        rows = grp["row"].to_numpy()
        mu_p = plate_stats.get(cid, mu_global)
        out[rows] = dx[rows] - mu_p + mu_global
    return out
