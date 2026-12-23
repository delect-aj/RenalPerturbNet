"""Fast feature/data store and cross-cell paired batch samplers for Stage A."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from src.data.features import (
    RENCURE_CACHE_DIR,
    UPSTREAM_CACHE_DIR,
    compute_plate_debiased_deltaX,
)


class MolFeatureStore:
    """Lookup tables for Uni-Mol (512d), ECFP4 (2048d), and RDKit descriptors (20d)."""

    def __init__(self, device: torch.device):
        u = np.load(UPSTREAM_CACHE_DIR / "unimol_512_by_ik14.npz", allow_pickle=True)
        fp = np.load(UPSTREAM_CACHE_DIR / "fingerprints_cache.npz", allow_pickle=True)
        rd = np.load(RENCURE_CACHE_DIR / "rdkit_desc_cache.npz", allow_pickle=True)

        self.ik_list = u["inchikey_14"].astype(str).tolist()
        self.ik_to_idx: Dict[str, int] = {k: i for i, k in enumerate(self.ik_list)}
        self.unimol_table = torch.from_numpy(u["emb_512"].astype(np.float32)).to(device)

        self.smi_list = fp["smiles"].astype(str).tolist()
        self.smi_to_idx: Dict[str, int] = {s: i for i, s in enumerate(self.smi_list)}
        self.ecfp4_table = torch.from_numpy(fp["ecfp4"].astype(np.uint8)).to(device)

        rd_smis = rd["smiles"].astype(str).tolist()
        assert rd_smis == self.smi_list
        self.rdkit_table = torch.from_numpy(rd["desc_z"].astype(np.float32)).to(device)

        p0 = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
        self.W_progeny = torch.from_numpy(p0["W_progeny"].astype(np.float32)).to(device)
        self.p0_dim = int(p0["nk_p0"].shape[1])

    def map_obs(self, obs_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ik_idx = np.array([self.ik_to_idx[str(x)] for x in obs_df["inchikey_14"]], dtype=np.int64)
        smi_idx = np.array([self.smi_to_idx[str(x)] for x in obs_df["canonical_smiles"]], dtype=np.int64)
        dose = obs_df["dose_uM"].to_numpy(dtype=np.float32)
        time_h = obs_df["time_h"].to_numpy(dtype=np.float32)
        return ik_idx, smi_idx, dose, time_h


@dataclass
class SplitTensors:
    x0: np.ndarray
    p0: np.ndarray
    dx_target: np.ndarray
    dx_raw: np.ndarray
    ik_idx: np.ndarray
    smi_idx: np.ndarray
    dose: np.ndarray
    time_h: np.ndarray
    sample_weight: np.ndarray
    cell_ids: np.ndarray
    h_gtex: Optional[np.ndarray] = None
    is_cancer: Optional[np.ndarray] = None


def compute_x0_norm_stats(x0_all: np.ndarray, train_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = np.asarray(x0_all[train_idx], dtype=np.float32)
    mean = ref.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(ref.std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)
    return mean, std


def standardize_x0(x0: np.ndarray, x0_mean: np.ndarray, x0_std: np.ndarray) -> np.ndarray:
    z = (np.asarray(x0, dtype=np.float32) - x0_mean) / x0_std
    return np.clip(z, -10.0, 10.0).astype(np.float32)


def compute_cell_centroids(x0: np.ndarray, cell_ids: np.ndarray) -> np.ndarray:
    """Compute per-cell mean standardized X0 centroids for OOD distance estimation."""
    s = pd.Series(cell_ids)
    cents = [x0[list(idxs)].mean(axis=0) for _, idxs in s.groupby(s).groups.items()]
    return np.vstack(cents).astype(np.float32)


def build_split_tensors(
    obs_df: pd.DataFrame,
    x0_all: np.ndarray,
    p0_all: np.ndarray,
    dx_all: np.ndarray,
    indices: np.ndarray,
    store: MolFeatureStore,
    x0_mean: Optional[np.ndarray] = None,
    x0_std: Optional[np.ndarray] = None,
    use_pdeb: bool = True,
    noncancer_weight: float = 2.5,
    plate_ref_mask: Optional[np.ndarray] = None,
    h_gtex_all: Optional[np.ndarray] = None,
) -> SplitTensors:
    """Slice arrays by indices, gene-center X0 if stats provided, and apply train-only plate debiasing."""
    sub_obs = obs_df.iloc[indices].reset_index(drop=True)
    x0 = np.asarray(x0_all[indices], dtype=np.float32)
    if x0_mean is not None and x0_std is not None:
        x0 = standardize_x0(x0, x0_mean, x0_std)
    p0 = np.asarray(p0_all[indices], dtype=np.float32)
    dx_raw = np.asarray(dx_all[indices], dtype=np.float32)

    if use_pdeb:
        cids = sub_obs["control_sample_id"].astype(str).to_numpy()
        cell_arr = sub_obs["cell_id"].astype(str).to_numpy()
        dx_target = compute_plate_debiased_deltaX(
            dx_raw, cids, cell_ids=cell_arr, train_mask=plate_ref_mask, shrink_k=10.0
        )
    else:
        dx_target = dx_raw.copy()

    ik_idx, smi_idx, dose, time_h = store.map_obs(sub_obs)
    qc = np.clip(sub_obs["qc_replicate_corr"].to_numpy(dtype=np.float32), 0.1, 1.0)
    is_cancer = sub_obs["is_cancer"].to_numpy(dtype=bool)
    sw = np.where(~is_cancer, noncancer_weight, 1.0).astype(np.float32) * qc
    sw = sw / np.maximum(sw.mean(), 1e-6)
    cell_ids = sub_obs["cell_id"].astype(str).to_numpy()
    h_gtex = np.asarray(h_gtex_all[indices], dtype=np.float32) if h_gtex_all is not None else None
    return SplitTensors(
        x0=x0,
        p0=p0,
        dx_target=dx_target,
        dx_raw=dx_raw,
        ik_idx=ik_idx,
        smi_idx=smi_idx,
        dose=dose,
        time_h=time_h,
        sample_weight=sw,
        cell_ids=cell_ids,
        h_gtex=h_gtex,
        is_cancer=is_cancer,
    )


def compute_drug_mean_table(
    ik_idx: np.ndarray,
    dx_target: np.ndarray,
    n_total_iks: int,
    device: torch.device,
    min_count: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-inchikey_14 mean deltaX strictly on training split."""
    sums = np.zeros((n_total_iks, dx_target.shape[1]), dtype=np.float64)
    counts = np.zeros(n_total_iks, dtype=np.int64)
    np.add.at(sums, ik_idx, dx_target)
    np.add.at(counts, ik_idx, 1)

    has_mu = counts >= min_count
    mu = np.zeros_like(sums, dtype=np.float32)
    mu[has_mu] = (sums[has_mu] / counts[has_mu, None]).astype(np.float32)
    return torch.from_numpy(mu).to(device), torch.from_numpy(has_mu).to(device)


class CrossCellPairIndex:
    """Sampler for same-(drug, dose, time) different-cell pairs within a training split."""

    def __init__(self, ik_idx: np.ndarray, dose: np.ndarray, time_h: np.ndarray, cell_ids: np.ndarray):
        d_rnd = np.round(np.log10(np.clip(dose, 1e-4, 100.0) + 1e-4), 1)
        df = pd.DataFrame({
            "ik": ik_idx,
            "d": d_rnd,
            "t": time_h,
            "cell": cell_ids,
            "pos": np.arange(len(ik_idx)),
        })
        self.pair_keys: List[Tuple[int, float, float]] = []
        self.key_cell_pos: Dict[Tuple[int, float, float], List[np.ndarray]] = {}
        for key, grp in df.groupby(["ik", "d", "t"]):
            cells = grp.groupby("cell")["pos"].apply(np.asarray).tolist()
            if len(cells) >= 2:
                k_tup = (int(key[0]), float(key[1]), float(key[2]))
                self.pair_keys.append(k_tup)
                self.key_cell_pos[k_tup] = cells
        self.n_keys = len(self.pair_keys)

    def sample_pairs(self, n_pairs: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        chosen = rng.integers(0, self.n_keys, size=n_pairs)
        idx_a = np.empty(n_pairs, dtype=np.int64)
        idx_b = np.empty(n_pairs, dtype=np.int64)
        for i, ki in enumerate(chosen):
            cell_lists = self.key_cell_pos[self.pair_keys[int(ki)]]
            c1, c2 = rng.choice(len(cell_lists), size=2, replace=False)
            la, lb = cell_lists[c1], cell_lists[c2]
            idx_a[i] = la[int(rng.integers(0, len(la)))]
            idx_b[i] = lb[int(rng.integers(0, len(lb)))]
        return idx_a, idx_b


class KidneyNonKidneyPairIndex:
    """Pairs each kidney row with a same-(drug, dose, time) non-kidney anchor row when available."""

    def __init__(
        self,
        k_ik_idx: np.ndarray,
        k_dose: np.ndarray,
        k_time: np.ndarray,
        nk_ik_idx: np.ndarray,
        nk_dose: np.ndarray,
        nk_time: np.ndarray,
    ):
        self.nk_len = len(nk_ik_idx)
        nk_dr = np.round(np.log10(np.clip(nk_dose, 1e-4, 100.0) + 1e-4), 1)
        df_exact = pd.DataFrame({"ik": nk_ik_idx, "d": nk_dr, "t": nk_time, "pos": np.arange(self.nk_len)})
        self.nk_by_exact: Dict[Tuple[int, float, float], np.ndarray] = {
            (int(k[0]), float(k[1]), float(k[2])): grp["pos"].to_numpy(dtype=np.int64)
            for k, grp in df_exact.groupby(["ik", "d", "t"])
        }
        self.nk_by_ik: Dict[int, np.ndarray] = {
            int(ik): grp["pos"].to_numpy(dtype=np.int64) for ik, grp in df_exact.groupby("ik")
        }
        self.k_ik_idx = k_ik_idx
        self.k_dr = np.round(np.log10(np.clip(k_dose, 1e-4, 100.0) + 1e-4), 1)
        self.k_time = k_time

    def match_nk(self, k_batch_rows: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        nk_rows = np.empty(len(k_batch_rows), dtype=np.int64)
        valid_pair = np.zeros(len(k_batch_rows), dtype=bool)
        for i, kr in enumerate(k_batch_rows):
            r = int(kr)
            key = (int(self.k_ik_idx[r]), float(self.k_dr[r]), float(self.k_time[r]))
            cand = self.nk_by_exact.get(key)
            if cand is not None and len(cand) > 0:
                nk_rows[i] = cand[int(rng.integers(0, len(cand)))]
                valid_pair[i] = True
            else:
                cand2 = self.nk_by_ik.get(int(self.k_ik_idx[r]))
                if cand2 is not None and len(cand2) > 0:
                    nk_rows[i] = cand2[int(rng.integers(0, len(cand2)))]
                    valid_pair[i] = False
                else:
                    nk_rows[i] = int(rng.integers(0, self.nk_len))
                    valid_pair[i] = False
        return nk_rows, valid_pair


class CrossDomainAnchorIndex:
    """Pairs query rows with same-(drug, dose, time) anchor rows from a DIFFERENT cell_id."""

    def __init__(
        self,
        q_ik: np.ndarray,
        q_dose: np.ndarray,
        q_time: np.ndarray,
        q_cells: np.ndarray,
        a_ik: np.ndarray,
        a_dose: np.ndarray,
        a_time: np.ndarray,
        a_cells: np.ndarray,
    ):
        self.a_len = len(a_ik)
        a_dr = np.round(np.log10(np.clip(a_dose, 1e-4, 100.0) + 1e-4), 1)
        df_a = pd.DataFrame({
            "ik": a_ik, "d": a_dr, "t": a_time, "cell": a_cells, "pos": np.arange(self.a_len)
        })
        self.a_by_exact: Dict[Tuple[int, float, float], Tuple[np.ndarray, np.ndarray]] = {}
        for k, grp in df_a.groupby(["ik", "d", "t"]):
            self.a_by_exact[(int(k[0]), float(k[1]), float(k[2]))] = (
                grp["pos"].to_numpy(dtype=np.int64),
                grp["cell"].to_numpy(),
            )
        self.a_by_ik: Dict[int, np.ndarray] = {
            int(ik): grp["pos"].to_numpy(dtype=np.int64) for ik, grp in df_a.groupby("ik")
        }
        self.q_ik = q_ik
        self.q_dr = np.round(np.log10(np.clip(q_dose, 1e-4, 100.0) + 1e-4), 1)
        self.q_time = q_time
        self.q_cells = q_cells

    def match(self, q_rows: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        a_rows = np.empty(len(q_rows), dtype=np.int64)
        valid = np.zeros(len(q_rows), dtype=bool)
        for i, qr in enumerate(q_rows):
            r = int(qr)
            key = (int(self.q_ik[r]), float(self.q_dr[r]), float(self.q_time[r]))
            cand = self.a_by_exact.get(key)
            if cand is not None:
                pos_arr, cell_arr = cand
                diff_mask = cell_arr != self.q_cells[r]
                if np.any(diff_mask):
                    sub = pos_arr[diff_mask]
                    a_rows[i] = sub[int(rng.integers(0, len(sub)))]
                    valid[i] = True
                    continue
            cand2 = self.a_by_ik.get(int(self.q_ik[r]))
            if cand2 is not None and len(cand2) > 0:
                a_rows[i] = cand2[int(rng.integers(0, len(cand2)))]
            else:
                a_rows[i] = int(rng.integers(0, self.a_len))
        return a_rows, valid
