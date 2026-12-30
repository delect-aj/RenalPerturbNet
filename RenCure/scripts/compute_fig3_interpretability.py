#!/usr/bin/env python3
"""Mechanistic interpretability precomputation for Figure 3 & Supplementary Figure S3.

Updated for the fine-tuned RenCure pipeline on /public/home/dongb/RenalPerturbNet:
  - Stage 1: stage1_fulllincs_seed42..46.pt
  - Stage 2: 0.8 * stage2_v2_seed42..46.pt + 0.2 * stage2_holdout_seed42..46.pt (lam=0.2)
  - Stage B MoE: stageB_gse92743_b1b2_seed42..46.pt
  - Stage 3: stage3_pt_transfer_swiglu_5seed.pt (972 LM -> 1,613 measured Scheme-B Non-LM, 2,585 total)

Supports --phase torch (uses glycolipid env with CUDA PyTorch), --phase post (uses renalperturb
env with RDKit/UMAP/statsmodels), and --phase all (default, orchestrates both automatically).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path("/public/home/dongb/RenalPerturbNet")
TORCH_PYTHON = Path("/public/home/dongb/miniforge3/envs/glycolipid/bin/python")
POST_PYTHON = Path("/public/home/dongb/miniforge3/envs/renalperturb/bin/python")
LANDMARK_DIM = 978
SEEDS = (42, 43, 44, 45, 46)
SOUP_LAMBDA = 0.2


def load_module(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def row_pearson_mask(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = yt[:, mask].astype(np.float64)
    b = yp[:, mask].astype(np.float64)
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((ac * ac).sum(axis=1) * (bc * bc).sum(axis=1))
    out = np.full(a.shape[0], np.nan, dtype=np.float64)
    ok = den > 1e-12
    out[ok] = (ac[ok] * bc[ok]).sum(axis=1) / den[ok]
    return out


def col_pearson(yt: np.ndarray, yp: np.ndarray) -> np.ndarray:
    a = yt.astype(np.float64)
    b = yp.astype(np.float64)
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    den = np.sqrt((ac * ac).sum(axis=0) * (bc * bc).sum(axis=0))
    out = np.full(a.shape[1], np.nan, dtype=np.float64)
    ok = den > 1e-12
    out[ok] = (ac[:, ok] * bc[:, ok]).sum(axis=0) / den[ok]
    return out


def ulm_tstats_np(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    df = float(X.shape[1] - 2)
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=1, keepdims=True)
    Wc = W.astype(np.float64) - W.astype(np.float64).mean(axis=0, keepdims=True)
    Xn = np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    Wn = np.maximum(np.linalg.norm(Wc, axis=0, keepdims=True), 1e-12)
    r = np.clip((Xc @ Wc) / (Xn @ Wn), -0.999999, 0.999999)
    return (r * np.sqrt(df / (1.0 - r * r))).astype(np.float32)


def safe_spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
        return 0.0, 1.0
    res = stats.spearmanr(x[ok], y[ok])
    return float(res.statistic), float(res.pvalue)


def safe_pearson(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
        return 0.0, 1.0
    r, p = stats.pearsonr(x[ok], y[ok])
    return float(r), float(p)


def build_lincs79_active_drugs(root: Path) -> Tuple[pd.DataFrame, np.ndarray]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    lobs = pd.read_parquet(root / "data/processed/lincs_clean/lincs_nonkidney_obs.parquet")
    rep = pd.read_csv(root / "data/raw/annotations/repurposing_drugs.txt", sep="\t", comment="!")
    rsamp = pd.read_csv(root / "data/raw/annotations/repurposing_samples.txt", sep="\t", comment="!")
    rsamp["ik14"] = rsamp["InChIKey"].astype(str).str[:14]
    ik_to_iname = rsamp.dropna(subset=["ik14", "pert_iname"]).drop_duplicates("ik14").set_index("ik14")["pert_iname"].to_dict()
    iname_to_moa = rep.dropna(subset=["pert_iname", "moa"]).drop_duplicates("pert_iname").set_index("pert_iname")["moa"].to_dict()

    l_drugs = lobs.groupby("inchikey_14", as_index=False).agg(
        canonical_smiles=("canonical_smiles", "first"),
        mean_tas=("tas", "mean"),
        n_obs=("tas", "size"),
    )
    l_drugs["pert_iname"] = l_drugs["inchikey_14"].map(ik_to_iname)
    l_drugs["moa"] = l_drugs["pert_iname"].map(iname_to_moa)
    act = l_drugs[
        (l_drugs["mean_tas"] >= 0.25)
        & l_drugs["moa"].notna()
        & (~l_drugs["moa"].str.contains(r"\|", regex=True, na=False))
    ].copy()
    vc = act["moa"].value_counts()
    act = act[act["moa"].isin(vc[vc >= 10].index)].sort_values(["moa", "pert_iname"]).reset_index(drop=True)

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ecfp = np.stack(
        [gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(np.float32) for s in act["canonical_smiles"]],
        axis=0,
    )
    return act, ecfp


def run_torch_phase(root: Path, out_dir: Path) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    sys.path.insert(0, str(root / "RenCure"))
    from scripts import model as sm
    from scripts.model import (
        GTExCellStateEncoder,
        RenalPerturbNetCore,
        RenalTransferModelV2,
        ReversePlatformCalibrator,
        StageAConfig,
    )

    mod_s2 = load_module("train_s2_v2_fig3", root / "RenCure/scripts/13_train_stage2_v2.py")

    class SwiGLURes(nn.Module):
        def __init__(self, in_d: int, out_d: int) -> None:
            super().__init__()
            self.alpha = nn.Parameter(torch.tensor(0.0))
            self.norm_in = nn.LayerNorm(in_d)
            self.fc1 = nn.Linear(in_d, 1536)
            self.fc2 = nn.Linear(768, 192)
            self.norm_mid = nn.LayerNorm(192)
            self.fc_out = nn.Linear(192, out_d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm_in(x)
            a, b = self.fc1(h).chunk(2, dim=-1)
            h = F.silu(a) * b
            h = F.silu(self.norm_mid(self.fc2(h)))
            return self.alpha * self.fc_out(h)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[fig3-torch] Device: {device}", flush=True)

    ckpt_dir = root / "RenCure/outputs/checkpoints"
    rptec_dir = root / "data/processed/human_kidney_perturb"
    proc_gtex_dir = root / "data/processed/gse92743_gtex_paired"
    cache_dir = root / "RenCure/cache"

    obs = pd.read_parquet(rptec_dir / "rptec_obs.parquet")
    split = json.loads((rptec_dir / "rptec_train_val_test_split.json").read_text())
    te_idx = np.array(split["test_idx"], dtype=np.int64)
    x0_978 = np.load(rptec_dir / "rptec_X0_978.npy").astype(np.float32)
    dx_978 = np.load(rptec_dir / "rptec_dX_978.npy").astype(np.float32)
    mask_978 = np.load(rptec_dir / "measured_mask_978.npy").astype(bool)
    dx_nl_sb = np.load(rptec_dir / "rptec_dX_nonlm_scheme_b.npy").astype(np.float32)
    mask_nl_sb = np.load(rptec_dir / "measured_mask_nonlm_scheme_b.npy").astype(bool)

    y_2585_all = np.concatenate([dx_978[:, mask_978], dx_nl_sb[:, mask_nl_sb]], axis=1)
    obs_tmp = obs[["inchikey_14"]].copy()
    obs_tmp["l2"] = np.linalg.norm(y_2585_all, axis=1)
    max_rows_151 = obs_tmp.groupby("inchikey_14", sort=True)["l2"].idxmax().to_numpy(dtype=np.int64).copy()

    mol_rptec = dict(np.load(cache_dir / "rptec_mol_features.npz", allow_pickle=True))
    p0_cache = dict(np.load(cache_dir / "p0_shared978_cache.npz", allow_pickle=True))
    df_g = np.load(proc_gtex_dir / "gse92743_gtex_aligned.npz")
    gtex_kid_mean = df_g["Y_gtex_v8_2113"][df_g["tissues"].astype(str) == "Kidney - Cortex", :978].mean(axis=0).astype(np.float32)

    gck = torch.load(ckpt_dir / "gtex_cell_state_encoder.pt", map_location="cpu", weights_only=False)
    gtex_enc = GTExCellStateEncoder(in_dim=978, hidden_dim=384, latent_dim=128).to(device)
    gtex_enc.load_state_dict(gck["state_dict"])
    gtex_enc.eval()

    rck = torch.load(ckpt_dir / "reverse_platform_calibrator.pt", map_location="cpu", weights_only=False)
    rev_cal = ReversePlatformCalibrator(dim=978, hidden_dim=512).to(device)
    rev_cal.load_state_dict(rck["state_dict"])
    rev_cal.eval()

    ik_map = {str(k): i for i, k in enumerate(mol_rptec["inchikey_14"])}
    smi_map = {str(s): i for i, s in enumerate(mol_rptec["smiles"])}
    ik_idx = np.array([ik_map[str(k)] for k in obs["inchikey_14"]], dtype=np.int64)
    smi_idx = np.array([smi_map[str(s)] for s in obs["canonical_smiles"]], dtype=np.int64)
    dose = obs["dose_uM"].to_numpy(dtype=np.float32)
    time_h = obs["time_h"].to_numpy(dtype=np.float32)

    u_all = torch.from_numpy(mol_rptec["emb_512"].astype(np.float32)).to(device)[torch.from_numpy(ik_idx).to(device)]
    e_all = torch.from_numpy(mol_rptec["ecfp4"].astype(np.float32)).to(device)[torch.from_numpy(smi_idx).to(device)]
    r_all = torch.from_numpy(mol_rptec["rdkit_z"].astype(np.float32)).to(device)[torch.from_numpy(smi_idx).to(device)]
    d_all = torch.from_numpy(dose).to(device)
    t_all = torch.from_numpy(time_h).to(device)

    u_151 = u_all[max_rows_151]
    e_151 = e_all[max_rows_151]
    r_151 = r_all[max_rows_151]
    d_151 = d_all[max_rows_151]
    t_151 = t_all[max_rows_151]

    # Synthetic 8-dose grid for 31 unseen test drugs (for Panel S3b monotonicity)
    te_obs = obs.iloc[te_idx].copy()
    te_obs["orig_idx"] = te_idx
    te_obs["l2_2585"] = np.linalg.norm(y_2585_all[te_idx], axis=1)
    te_max_rows = te_obs.sort_values("l2_2585", ascending=False).drop_duplicates("inchikey_14")["orig_idx"].to_numpy(dtype=np.int64).copy()
    te_max_iks = te_obs.sort_values("l2_2585", ascending=False).drop_duplicates("inchikey_14")["inchikey_14"].astype(str).to_numpy()
    synth_doses = np.array([0.001, 0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0], dtype=np.float32)
    n_te_drugs = len(te_max_rows)
    n_g = len(synth_doses)
    synth_rows = np.repeat(te_max_rows, n_g)
    synth_doses_arr = np.tile(synth_doses, n_te_drugs)
    synth_times_arr = np.full(n_te_drugs * n_g, 24.0, dtype=np.float32)
    u_syn = u_all[synth_rows]
    e_syn = e_all[synth_rows]
    r_syn = r_all[synth_rows]
    d_syn = torch.from_numpy(synth_doses_arr).to(device)
    t_syn = torch.from_numpy(synth_times_arr).to(device)

    l79_meta = dict(np.load(out_dir / "_lincs79_ecfp.npz", allow_pickle=True))
    x_ecfp79 = torch.from_numpy(l79_meta["x_ecfp"].astype(np.float32)).to(device)

    ho_cls = getattr(sm, "RenalTransferModel", RenalTransferModelV2)
    n_all = len(obs)

    p_s1_all = np.zeros((n_all, LANDMARK_DIM), dtype=np.float64)
    p_s2_v2_all = np.zeros((n_all, LANDMARK_DIM), dtype=np.float64)
    p_s2_ho_all = np.zeros((n_all, LANDMARK_DIM), dtype=np.float64)
    p_s1_fx_te = np.zeros((len(te_idx), LANDMARK_DIM), dtype=np.float64)
    p_s2_v2_fx_te = np.zeros((len(te_idx), LANDMARK_DIM), dtype=np.float64)
    p_s2_ho_fx_te = np.zeros((len(te_idx), LANDMARK_DIM), dtype=np.float64)
    p_s2_v2_syn = np.zeros((n_te_drugs * n_g, LANDMARK_DIM), dtype=np.float64)
    p_s2_ho_syn = np.zeros((n_te_drugs * n_g, LANDMARK_DIM), dtype=np.float64)
    grn_act_v2_all = np.zeros((n_all, 296), dtype=np.float64)
    grn_act_ho_all = np.zeros((n_all, 296), dtype=np.float64)

    zi_v2_seeds, zi_ho_seeds = [], []
    zp_v2_seeds, zp_ho_seeds = [], []
    zd79_v2_seeds, zd79_ho_seeds = [], []

    for s in SEEDS:
        ck1 = torch.load(ckpt_dir / f"stage1_fulllincs_seed{s}.pt", map_location="cpu", weights_only=False)
        cb = torch.load(ckpt_dir / f"stageB_gse92743_b1b2_seed{s}.pt", map_location="cpu", weights_only=False)
        ck2 = torch.load(ckpt_dir / f"stage2_v2_seed{s}.pt", map_location="cpu", weights_only=False)
        ck_ho = torch.load(ckpt_dir / f"stage2_holdout_seed{s}.pt", map_location="cpu", weights_only=False)
        al = mod_s2.build_aligned_rptec_inputs(x0_978, mask_978, ck1, cb, gtex_kid_mean, gtex_enc, rev_cal, p0_cache, device)

        m1 = RenalPerturbNetCore(
            StageAConfig(**ck1["cfg"]),
            cell_centroids=ck1["cell_centroids"],
            coexpr_basis=ck1["state_dict"]["coexpr_basis"].numpy(),
            grn_prior=ck1["state_dict"]["grn_prior"].numpy(),
        ).to(device)
        m1.load_state_dict(ck1["state_dict"], strict=True)
        m1.eval()

        c2 = RenalPerturbNetCore(
            StageAConfig(**ck2["cfg"]),
            cell_centroids=ck2["cell_centroids"],
            coexpr_basis=ck2["state_dict"]["core.coexpr_basis"].numpy(),
            grn_prior=ck2["state_dict"]["core.grn_prior"].numpy(),
        ).to(device)
        m2 = RenalTransferModelV2(c2, adapter_rank=int(ck2["adapter_rank"]), adapter_dropout=0.15, freeze_tier0=True).to(device)
        m2.load_state_dict(ck2["state_dict"], strict=True)
        m2.eval()

        cho = RenalPerturbNetCore(
            StageAConfig(**ck_ho["cfg"]),
            cell_centroids=ck_ho["cell_centroids"],
            coexpr_basis=ck_ho["state_dict"]["core.coexpr_basis"].numpy(),
            grn_prior=ck_ho["state_dict"]["core.grn_prior"].numpy(),
        ).to(device)
        mho = ho_cls(cho, adapter_rank=int(ck_ho.get("adapter_rank", 32))).to(device)
        mho.load_state_dict(ck_ho["state_dict"], strict=True)
        mho.eval()

        x0_t = torch.from_numpy(al["x0_norm"]).to(device)
        p0_t = torch.from_numpy(al["p0"]).to(device)
        hg_t = torch.from_numpy(al["h_gtex"]).to(device)

        x0_fx = torch.tensor(np.repeat(al["x0_norm"][te_idx].mean(axis=0, keepdims=True), len(te_idx), axis=0), device=device)
        p0_fx = torch.tensor(np.repeat(al["p0"][te_idx].mean(axis=0, keepdims=True), len(te_idx), axis=0), device=device)
        hg_fx = torch.tensor(np.repeat(al["h_gtex"][te_idx].mean(axis=0, keepdims=True), len(te_idx), axis=0), device=device)

        with torch.no_grad():
            p_s1_all += m1(u_all, e_all, r_all, d_all, t_all, x0_t, p0_t, h_gtex=hg_t)["dx_hat"].cpu().numpy() / len(SEEDS)
            p_s2_v2_all += m2(u_all, e_all, r_all, d_all, t_all, x0_t, p0_t, h_gtex=hg_t)["dx_hat"].cpu().numpy() / len(SEEDS)
            p_s2_ho_all += mho(u_all, e_all, r_all, d_all, t_all, x0_t, p0_t, h_gtex=hg_t)["dx_hat"].cpu().numpy() / len(SEEDS)

            p_s1_fx_te += m1(u_all[te_idx], e_all[te_idx], r_all[te_idx], d_all[te_idx], t_all[te_idx], x0_fx, p0_fx, h_gtex=hg_fx)["dx_hat"].cpu().numpy() / len(SEEDS)
            p_s2_v2_fx_te += m2(u_all[te_idx], e_all[te_idx], r_all[te_idx], d_all[te_idx], t_all[te_idx], x0_fx, p0_fx, h_gtex=hg_fx)["dx_hat"].cpu().numpy() / len(SEEDS)
            p_s2_ho_fx_te += mho(u_all[te_idx], e_all[te_idx], r_all[te_idx], d_all[te_idx], t_all[te_idx], x0_fx, p0_fx, h_gtex=hg_fx)["dx_hat"].cpu().numpy() / len(SEEDS)

            p_s2_v2_syn += m2(u_syn, e_syn, r_syn, d_syn, t_syn, x0_t[synth_rows], p0_t[synth_rows], h_gtex=hg_t[synth_rows])["dx_hat"].cpu().numpy() / len(SEEDS)
            p_s2_ho_syn += mho(u_syn, e_syn, r_syn, d_syn, t_syn, x0_t[synth_rows], p0_t[synth_rows], h_gtex=hg_t[synth_rows])["dx_hat"].cpu().numpy() / len(SEEDS)

            for core, grn_acc in [(m2.core, grn_act_v2_all), (mho.core, grn_act_ho_all)]:
                zp_all, gd_all, _, _ = core.encode_pert(u_all, e_all, r_all, d_all, t_all)
                hc_all, _, _, _, _, _ = core.encode_cell(x0_t, p0_t, hg_t)
                grn_acc += (core.grn_head(torch.cat([zp_all, hc_all], dim=-1)) * gd_all).cpu().numpy() / len(SEEDS)

            def extract_fused(core, x0_d, p0_d, hg_d):
                zp, gd, _, _ = core.encode_pert(u_151, e_151, r_151, d_151, t_151)
                _, cell_gate, _, _, _, _ = core.encode_cell(x0_d, p0_d, hg_d)
                z_p_g = zp * gd
                zi = (z_p_g - core.mu_ema.unsqueeze(0)) * cell_gate
                return z_p_g.cpu().numpy(), zi.cpu().numpy()

            zp2, zi2 = extract_fused(m2.core, x0_t[max_rows_151], p0_t[max_rows_151], hg_t[max_rows_151])
            zph, zih = extract_fused(mho.core, x0_t[max_rows_151], p0_t[max_rows_151], hg_t[max_rows_151])
            zp_v2_seeds.append(zp2)
            zi_v2_seeds.append(zi2)
            zp_ho_seeds.append(zph)
            zi_ho_seeds.append(zih)

            h2 = m2.core.ecfp_branch(x_ecfp79)
            zd79_v2_seeds.append(m2.core.drug_ln(h2 + m2.core.drug_res(h2)).cpu().numpy())
            hh = mho.core.ecfp_branch(x_ecfp79)
            zd79_ho_seeds.append(mho.core.drug_ln(hh + mho.core.drug_res(hh)).cpu().numpy())

    p_s2_soup_all = ((1.0 - SOUP_LAMBDA) * p_s2_v2_all + SOUP_LAMBDA * p_s2_ho_all).astype(np.float32)
    p_s2_soup_fx_te = ((1.0 - SOUP_LAMBDA) * p_s2_v2_fx_te + SOUP_LAMBDA * p_s2_ho_fx_te).astype(np.float32)
    p_s2_soup_syn = ((1.0 - SOUP_LAMBDA) * p_s2_v2_syn + SOUP_LAMBDA * p_s2_ho_syn).astype(np.float32)
    grn_act_soup_all = ((1.0 - SOUP_LAMBDA) * grn_act_v2_all + SOUP_LAMBDA * grn_act_ho_all).astype(np.float32)

    # Stage 3 PT-Transfer SwiGLU 5-seed
    ck3 = torch.load(ckpt_dir / "stage3_pt_transfer_swiglu_5seed.pt", map_location="cpu", weights_only=False)

    def infer_s3_pt(p_978: np.ndarray) -> np.ndarray:
        x972 = p_978[:, mask_978].astype(np.float32)
        base = x972 @ ck3["reg_res_coef"].T + ck3["reg_res_intercept"]
        xt = torch.from_numpy(x972).to(device)
        res_acc = np.zeros_like(base, dtype=np.float64)
        for sd in ck3["res_nets"]:
            net = SwiGLURes(972, int(ck3["mask_nl"].sum())).to(device)
            net.load_state_dict(sd, strict=True)
            net.eval()
            with torch.no_grad():
                res_acc += net(xt).cpu().numpy() / len(ck3["res_nets"])
        return (base + res_acc).astype(np.float32)

    p_s3_soup_all = infer_s3_pt(p_s2_soup_all)
    p_s3_soup_syn = infer_s3_pt(p_s2_soup_syn)
    p_s3_oracle_te = infer_s3_pt(dx_978[te_idx])
    p_s3_s1_all = infer_s3_pt(p_s1_all.astype(np.float32))

    # Stage 3 PT-Transfer gene output weight magnitude (Ridge L2 + 5-seed SwiGLU L2)
    w_ridge_norm = np.linalg.norm(ck3["reg_res_coef"], axis=1).astype(np.float32)
    w_swiglu_norm = np.mean(
        [np.linalg.norm(sd["fc_out.weight"].cpu().numpy(), axis=1) * abs(float(sd["alpha"].item())) for sd in ck3["res_nets"]],
        axis=0,
    ).astype(np.float32)
    w_stage3_comb = (w_ridge_norm + w_swiglu_norm).astype(np.float32)

    # Sanity verification against expected Stage 2 (0.243+) & Stage 3 PT-Transfer (0.662+)
    r_s2_chk = float(np.nanmean(row_pearson_mask(dx_978[te_idx], p_s2_soup_all[te_idx], mask_978)))
    r_s3_chk = float(np.nanmean(row_pearson_mask(dx_nl_sb[te_idx][:, mask_nl_sb], p_s3_oracle_te, np.ones(p_s3_oracle_te.shape[1], dtype=bool))))
    print(f"[fig3-torch] Sanity Stage2(lam=0.2) all972 r={r_s2_chk:.4f}, Stage3(PT-Transfer oracle) nonlm1613 r={r_s3_chk:.4f}", flush=True)
    assert r_s2_chk > 0.22, f"Stage 2 reproduction unexpected: {r_s2_chk}"
    assert r_s3_chk > 0.64, f"Stage 3 PT-Transfer reproduction unexpected: {r_s3_chk}"

    # Stage B MoE Kidney Expert E5 weights (for Supp Fig S3c)
    ckb42 = torch.load(ckpt_dir / "stageB_gse92743_b1b2_seed42.pt", map_location="cpu", weights_only=False)
    sdb = ckb42["state_dict"]
    al_gtex = np.load(proc_gtex_dir / "gse92743_gtex_aligned.npz", allow_pickle=True)
    gtex_y = al_gtex["Y_gtex_v8_2113"].astype(np.float32)
    gtex_tis = al_gtex["tissues"].astype(str)
    kid_m = gtex_tis == "Kidney - Cortex"
    rm_b = ckb42["rna_mean"].ravel().astype(np.float32)
    rs_b = ckb42["rna_std"].ravel().astype(np.float32)
    lv_b = ckb42["lm_valid"].ravel().astype(bool)
    xz_kid = np.clip((gtex_y[kid_m, :LANDMARK_DIM] - rm_b) / np.maximum(rs_b, 1e-6), -10.0, 10.0) * lv_b
    with torch.no_grad():
        t_in = torch.tensor(xz_kid, dtype=torch.float32)
        h_rt = F.gelu(
            F.linear(
                F.layer_norm(t_in, (LANDMARK_DIM,), sdb["core.moe.router.0.weight"], sdb["core.moe.router.0.bias"]),
                sdb["core.moe.router.1.weight"],
                sdb["core.moe.router.1.bias"],
            )
        )
        kid_probs = F.softmax(F.linear(h_rt, sdb["core.moe.router.4.weight"], sdb["core.moe.router.4.bias"]), dim=-1).numpy().mean(axis=0)
    kid_exp = int(np.argmax(kid_probs))
    u_moe = sdb["core.moe.U"].numpy()
    v_moe = sdb["core.moe.V"].numpy()
    w_exp_norms = np.array([np.linalg.norm(v_moe[e] @ u_moe[e], axis=0) for e in range(u_moe.shape[0])])
    moe_e_ratio = (w_exp_norms[kid_exp] / np.maximum(np.delete(w_exp_norms, kid_exp, axis=0).mean(axis=0), 1e-8)).astype(np.float32)

    np.savez(
        out_dir / "_torch_cache.npz",
        p_s1_all=p_s1_all.astype(np.float32),
        p_s2_soup_all=p_s2_soup_all,
        p_s1_fx_te=p_s1_fx_te.astype(np.float32),
        p_s2_soup_fx_te=p_s2_soup_fx_te,
        p_s3_soup_all=p_s3_soup_all,
        p_s3_s1_all=p_s3_s1_all,
        p_s2_soup_syn=p_s2_soup_syn,
        p_s3_soup_syn=p_s3_soup_syn,
        te_max_iks=te_max_iks,
        synth_doses=synth_doses,
        grn_act_soup_all=grn_act_soup_all,
        zi_soup=((1.0 - SOUP_LAMBDA) * np.stack(zi_v2_seeds) + SOUP_LAMBDA * np.stack(zi_ho_seeds)).astype(np.float32),
        zp_soup=((1.0 - SOUP_LAMBDA) * np.stack(zp_v2_seeds) + SOUP_LAMBDA * np.stack(zp_ho_seeds)).astype(np.float32),
        zd79_soup=((1.0 - SOUP_LAMBDA) * np.stack(zd79_v2_seeds) + SOUP_LAMBDA * np.stack(zd79_ho_seeds)).astype(np.float32),
        max_rows_151=max_rows_151,
        w_ridge_norm=w_ridge_norm,
        w_swiglu_norm=w_swiglu_norm,
        w_stage3_comb=w_stage3_comb,
        stageb_tgt_idx=np.asarray(ckb42["tgt_idx"], dtype=np.int64),
        moe_kid_exp=np.int64(kid_exp),
        moe_kid_prob=np.float32(kid_probs[kid_exp]),
        moe_e_ratio=moe_e_ratio,
        sanity_s2_r=np.float32(r_s2_chk),
        sanity_s3_r=np.float32(r_s3_chk),
    )
    print(f"[fig3-torch] Saved {out_dir / '_torch_cache.npz'}", flush=True)


def run_post_phase(root: Path, out_dir: Path) -> None:
    import umap
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from sklearn.linear_model import Ridge
    from statsmodels.stats.multitest import multipletests

    RDLogger.DisableLog("rdApp.*")
    tc = dict(np.load(out_dir / "_torch_cache.npz", allow_pickle=True))
    l79_meta = dict(np.load(out_dir / "_lincs79_ecfp.npz", allow_pickle=True))

    rptec_dir = root / "data/processed/human_kidney_perturb"
    lincs_dir = root / "data/processed/lincs_clean"
    proc_gtex_dir = root / "data/processed/gse92743_gtex_paired"
    cache_dir = root / "RenCure/cache"

    obs = pd.read_parquet(rptec_dir / "rptec_obs.parquet")
    split = json.loads((rptec_dir / "rptec_train_val_test_split.json").read_text())
    train_idx = np.array(split["train_idx"], dtype=np.int64)
    test_idx = np.array(split["test_idx"], dtype=np.int64)

    x0_978 = np.load(rptec_dir / "rptec_X0_978.npy").astype(np.float32)
    dx_978 = np.load(rptec_dir / "rptec_dX_978.npy").astype(np.float32)
    mask_978 = np.load(rptec_dir / "measured_mask_978.npy").astype(bool)
    x0_nl = np.load(rptec_dir / "rptec_X0_nonlm_scheme_b.npy").astype(np.float32)
    dx_nl = np.load(rptec_dir / "rptec_dX_nonlm_scheme_b.npy").astype(np.float32)
    mask_nl = np.load(rptec_dir / "measured_mask_nonlm_scheme_b.npy").astype(bool)

    genes_sb = pd.read_parquet(lincs_dir / "core_gene_space_scheme_b.parquet")
    lm_m_sb = genes_sb["is_l1000_landmark"].to_numpy(bool)
    syms_972 = genes_sb.loc[lm_m_sb, "gene_symbol"].astype(str).to_numpy()[mask_978]
    syms_1613 = genes_sb.loc[~lm_m_sb, "gene_symbol"].astype(str).to_numpy()[mask_nl]
    syms_2585 = np.concatenate([syms_972, syms_1613])

    y_972_all = dx_978[:, mask_978]
    y_1613_all = dx_nl[:, mask_nl]
    y_2585_all = np.concatenate([y_972_all, y_1613_all], axis=1)

    p_s1_972_all = tc["p_s1_all"][:, mask_978]
    p_s2_972_all = tc["p_s2_soup_all"][:, mask_978]
    p_s3_1613_all = tc["p_s3_soup_all"]
    p_2585_all = np.concatenate([p_s2_972_all, p_s3_1613_all], axis=1)
    p_s1_2585_all = np.concatenate([p_s1_972_all, tc["p_s3_s1_all"]], axis=1)

    # Kidney Ridge baseline on 972 -> 1,613 for S3b comparison
    ms = np.load(root / "data/processed/kidney_multistate_v3/multistate_kidney_scheme_b.npz", allow_pickle=True)
    ridge_kid = Ridge(alpha=250.0)
    ridge_kid.fit(ms["X_lm"][:, mask_978], ms["Y_nonlm"][:, mask_nl])
    p_ridge_s2_nl = ridge_kid.predict(p_s2_972_all).astype(np.float32)
    p_ridge_2585_all = np.concatenate([p_s2_972_all, p_ridge_s2_nl], axis=1)

    # Drug annotations (keep 151 unique drugs mapped to current 2,585 norms & r)
    drug_df = pd.read_csv(out_dir / "drug_annotations_151.csv")
    max_rows_151 = tc["max_rows_151"].astype(np.int64)
    ik_to_maxrow = {str(obs.iloc[r]["inchikey_14"]): int(r) for r in max_rows_151}
    r_972_all = row_pearson_mask(dx_978, tc["p_s2_soup_all"], mask_978)
    r_2585_all = row_pearson_mask(y_2585_all, p_2585_all, np.ones(y_2585_all.shape[1], dtype=bool))
    for i, row in drug_df.iterrows():
        mr = ik_to_maxrow[str(row["inchikey_14"])]
        drug_df.loc[i, "max_dose_row_idx"] = mr
        drug_df.loc[i, "max_norm_978"] = float(np.linalg.norm(y_972_all[mr]))
        drug_df.loc[i, "max_norm_1134"] = float(np.linalg.norm(y_1613_all[mr]))
        drug_df.loc[i, "max_norm_2070"] = float(np.linalg.norm(y_2585_all[mr]))
        drug_df.loc[i, "pred_max_norm_2070"] = float(np.linalg.norm(p_2585_all[mr]))
        drug_df.loc[i, "max_dose_r_978"] = float(r_972_all[mr])
        drug_df.loc[i, "max_dose_r_2070"] = float(r_2585_all[mr])
    drug_df.to_csv(out_dir / "drug_annotations_151.csv", index=False)

    # ------------------------------------------------------------------
    # 1. Panels 3a, 3b, S3a: Drug Encoder z_drug MoA Space
    # ------------------------------------------------------------------
    x_ecfp79 = l79_meta["x_ecfp"].astype(np.float32)
    zd_seeds = tc["zd79_soup"]
    z_norm_list = []
    for s_idx in range(zd_seeds.shape[0]):
        z = zd_seeds[s_idx]
        zn = z - z.mean(axis=0, keepdims=True)
        zn = zn / np.maximum(np.linalg.norm(zn, axis=1, keepdims=True), 1e-12)
        z_norm_list.append(zn)
    z_concat = np.concatenate(z_norm_list, axis=1)

    def ccos(mat: np.ndarray) -> np.ndarray:
        mc = mat - mat.mean(axis=0, keepdims=True)
        mn = mc / np.maximum(np.linalg.norm(mc, axis=1, keepdims=True), 1e-12)
        return mn @ mn.T

    inter79 = x_ecfp79 @ x_ecfp79.T
    bits79 = x_ecfp79.sum(axis=1, keepdims=True)
    t_mat79 = inter79 / np.maximum(bits79 + bits79.T - inter79, 1e-12)
    s_ecfp79 = ccos(x_ecfp79)
    s_zdrug79 = ccos(z_concat)

    moas79 = l79_meta["moa"].astype(str)
    iu79 = np.triu_indices(len(moas79), k=1)
    same79 = (moas79[iu79[0]] == moas79[iu79[1]]).astype(int)
    hop79 = t_mat79[iu79] < 0.25

    u_zdrug = umap.UMAP(n_neighbors=12, min_dist=0.25, metric="cosine", random_state=42).fit_transform(z_concat)
    u_ecfp = umap.UMAP(n_neighbors=12, min_dist=0.25, metric="cosine", random_state=42).fit_transform(x_ecfp79)
    sil_umap_z = float(silhouette_score(u_zdrug, moas79))
    sil_umap_e = float(silhouette_score(u_ecfp, moas79))
    sil_cos_z = float(silhouette_score(np.clip(1.0 - s_zdrug79, 0.0, 2.0), moas79, metric="precomputed"))
    sil_cos_e = float(silhouette_score(np.clip(1.0 - s_ecfp79, 0.0, 2.0), moas79, metric="precomputed"))

    te_iks = set(drug_df.loc[drug_df["split"] == "test", "inchikey_14"].astype(str))
    umap_3a_df = pd.DataFrame({
        "inchikey_14": l79_meta["ik14"].astype(str),
        "pert_iname": l79_meta["iname"].astype(str),
        "moa": moas79,
        "mean_tas": l79_meta["mean_tas"].astype(float),
        "n_obs": l79_meta["n_obs"].astype(int),
        "is_rptec_test": [ik in te_iks for ik in l79_meta["ik14"].astype(str)],
        "umap_z_1": u_zdrug[:, 0],
        "umap_z_2": u_zdrug[:, 1],
        "umap_ecfp_1": u_ecfp[:, 0],
        "umap_ecfp_2": u_ecfp[:, 1],
        "sil_umap_zdrug": sil_umap_z,
        "sil_umap_ecfp4": sil_umap_e,
        "sil_cos_zdrug": sil_cos_z,
        "sil_cos_ecfp4": sil_cos_e,
    })
    umap_3a_df.to_csv(out_dir / "panel_a_zdrug_umap.csv", index=False)

    auroc_rows = [{
        "moa": "Overall (6 MoAs)",
        "n_drugs": int(len(moas79)),
        "n_same_pairs_all": int(same79.sum()),
        "n_same_pairs_hop": int(same79[hop79].sum()),
        "auroc_all_ecfp4": float(roc_auc_score(same79, s_ecfp79[iu79])),
        "auroc_all_zdrug": float(roc_auc_score(same79, s_zdrug79[iu79])),
        "auroc_hop_ecfp4": float(roc_auc_score(same79[hop79], s_ecfp79[iu79][hop79])),
        "auroc_hop_zdrug": float(roc_auc_score(same79[hop79], s_zdrug79[iu79][hop79])),
        "delta_hop": float(roc_auc_score(same79[hop79], s_zdrug79[iu79][hop79]) - roc_auc_score(same79[hop79], s_ecfp79[iu79][hop79])),
    }]
    for moa in sorted(np.unique(moas79)):
        in_m = (moas79[iu79[0]] == moa) & (moas79[iu79[1]] == moa)
        out_m = (moas79[iu79[0]] != moa) & (moas79[iu79[1]] != moa)
        sub_all = in_m | out_m
        sub_hop = sub_all & hop79
        ae_a = float(roc_auc_score(in_m[sub_all].astype(int), s_ecfp79[iu79][sub_all]))
        az_a = float(roc_auc_score(in_m[sub_all].astype(int), s_zdrug79[iu79][sub_all]))
        ae_h = float(roc_auc_score(in_m[sub_hop].astype(int), s_ecfp79[iu79][sub_hop]))
        az_h = float(roc_auc_score(in_m[sub_hop].astype(int), s_zdrug79[iu79][sub_hop]))
        auroc_rows.append({
            "moa": str(moa),
            "n_drugs": int((moas79 == moa).sum()),
            "n_same_pairs_all": int(in_m.sum()),
            "n_same_pairs_hop": int((in_m & hop79).sum()),
            "auroc_all_ecfp4": ae_a,
            "auroc_all_zdrug": az_a,
            "auroc_hop_ecfp4": ae_h,
            "auroc_hop_zdrug": az_h,
            "delta_hop": az_h - ae_h,
        })
    auroc_3b_df = pd.DataFrame(auroc_rows)
    auroc_3b_df.to_csv(out_dir / "panel_b_scaffold_hopping_auroc.csv", index=False)

    roc_s3a_rows = []
    for cid, lbl, scores, msk in [
        ("zdrug_all", "RenCure drug embedding — all pairs", s_zdrug79[iu79], np.ones_like(same79, dtype=bool)),
        ("zdrug_hop", "RenCure drug embedding — scaffold-distinct (T<0.25)", s_zdrug79[iu79], hop79),
        ("ecfp4_all", "Raw ECFP4 — all pairs", s_ecfp79[iu79], np.ones_like(same79, dtype=bool)),
        ("ecfp4_hop", "Raw ECFP4 — scaffold-distinct (T<0.25)", s_ecfp79[iu79], hop79),
    ]:
        yv = same79[msk]
        sv = scores[msk]
        auc_v = float(roc_auc_score(yv, sv))
        fpr, tpr, _ = roc_curve(yv, sv)
        for f_v, t_v in zip(fpr, tpr):
            roc_s3a_rows.append({"curve_id": cid, "label": lbl, "fpr": float(f_v), "tpr": float(t_v), "auroc": auc_v})
    pd.DataFrame(roc_s3a_rows).to_csv(out_dir / "panel_S3a_drug_embedding_roc.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Panel 3c & S3e support: Cancer-to-kidney gene rewiring + 1613 std r
    # ------------------------------------------------------------------
    prev_sig_df = pd.read_csv(out_dir / "panel_d_signature_gene_rewiring.csv").set_index("gene_symbol")

    def zstd(mat: np.ndarray) -> np.ndarray:
        s = mat.std(axis=0)
        return (s - s.mean()) / (s.std() + 1e-12)

    y_te_972 = y_972_all[test_idx]
    p_s1_te_972 = p_s1_972_all[test_idx]
    p_s2_te_972 = p_s2_972_all[test_idx]
    p_s1_fx_972 = tc["p_s1_fx_te"][:, mask_978]
    p_s2_fx_972 = tc["p_s2_soup_fx_te"][:, mask_978]

    z_te = zstd(y_te_972)
    z_s1 = zstd(p_s1_te_972)
    z_s1_fx = zstd(p_s1_fx_972)
    z_s2 = zstd(p_s2_te_972)
    z_s2_fx = zstd(p_s2_fx_972)

    awakened = ["PAX8", "CCL2", "IGFBP3", "TERT", "KIF2C", "HMOX1"]
    silenced = ["TLR4", "IL1B", "PTGS2", "PLA2G4A", "IKZF1", "MEF2C"]
    sym2i = {g: i for i, g in enumerate(syms_972)}
    sig_rows = []
    for g in awakened + silenced:
        i = sym2i[g]
        sig_rows.append({
            "gene_symbol": g,
            "direction_group": "renal_awakened" if g in awakened else "nonrenal_silenced",
            "z_lincs_cancer": float(prev_sig_df.loc[g, "z_lincs_cancer"]),
            "z_stage1": float(z_s1[i]),
            "z_stage1_fixed_x0": float(z_s1_fx[i]),
            "z_rencure_s2": float(z_s2[i]),
            "z_rencure_fixed_x0": float(z_s2_fx[i]),
            "z_true_rptec": float(z_te[i]),
        })
    pd.DataFrame(sig_rows).to_csv(out_dir / "panel_d_signature_gene_rewiring.csv", index=False)

    r_1613_std, _ = safe_pearson(y_1613_all[test_idx].std(axis=0), p_s3_1613_all[test_idx].std(axis=0))

    # ------------------------------------------------------------------
    # 3. Panel 3d & S3c: Stage 3 PT-Transfer weights (1,613) + Stage B MoE (1,134)
    # ------------------------------------------------------------------
    x0_1613 = x0_nl.mean(axis=0)[mask_nl]
    w_comb = tc["w_stage3_comb"]
    pt_markers = {"HAVCR1", "LCN2", "NQO1", "GCLM", "HSPA5", "DDIT3", "NDRG1", "SLC7A5", "CPT1A", "GCLC", "PPARA", "ATF3", "STC2", "GDF15", "SERPINE1"}
    non_pt_markers = {"NPHS1", "NPHS2", "PODXL", "WT1", "UMOD", "AQP2", "SLC12A1", "SLC12A3", "SCNN1A", "SCNN1B", "SCNN1G", "CLCNKB", "KCNJ1", "AVPR2"}
    nephron_grp = np.array([
        "pt_active_markers" if g in pt_markers else ("non_pt_nephron" if g in non_pt_markers else "other")
        for g in syms_1613
    ])
    rho_w3, p_w3 = stats.spearmanr(w_comb, x0_1613)
    m_pt = nephron_grp == "pt_active_markers"
    m_npt = nephron_grp == "non_pt_nephron"
    _, p_mwu_w3 = stats.mannwhitneyu(w_comb[m_pt], w_comb[m_npt])

    gamma_df = pd.DataFrame({
        "gene_symbol": syms_1613,
        "x0_rptec": x0_1613,
        "gamma_out_5seed": w_comb,
        "ridge_norm": tc["w_ridge_norm"],
        "swiglu_norm": tc["w_swiglu_norm"],
        "nephron_group": nephron_grp,
        "spearman_rho": float(rho_w3),
        "spearman_p": float(p_w3),
        "mwu_p_pt_vs_nonpt": float(p_mwu_w3),
    })
    gamma_df.to_csv(out_dir / "panel_d_renal_gamma_out_weights.csv", index=False)

    core_2113 = pd.read_parquet(lincs_dir / "core_gene_space.parquet")
    tgt_idx_b = tc["stageb_tgt_idx"].astype(np.int64)
    exp_genes_b = core_2113.iloc[tgt_idx_b].reset_index(drop=True)
    al_gtex = np.load(proc_gtex_dir / "gse92743_gtex_aligned.npz", allow_pickle=True)
    gtex_y = al_gtex["Y_gtex_v8_2113"].astype(np.float32)
    kid_m = al_gtex["tissues"].astype(str) == "Kidney - Cortex"
    gtex_kid_spec = (
        gtex_y[kid_m, :][:, tgt_idx_b].mean(axis=0) - gtex_y[~kid_m, :][:, tgt_idx_b].mean(axis=0)
    ) / np.maximum(gtex_y[~kid_m, :][:, tgt_idx_b].std(axis=0), 1e-4)
    moe_ratio = tc["moe_e_ratio"]
    rho_e5, p_e5 = stats.spearmanr(moe_ratio, gtex_kid_spec)
    moe_df = pd.DataFrame({
        "gene_symbol": exp_genes_b["gene_symbol"].to_numpy(),
        "gtex_kidney_spec": gtex_kid_spec,
        "expert_e5_ratio": moe_ratio,
        "is_renal_panel": exp_genes_b["is_renal_panel"].to_numpy(bool),
        "is_kpmp_marker": exp_genes_b["is_kpmp_marker"].to_numpy(bool),
        "spearman_rho": float(rho_e5),
        "spearman_p": float(p_e5),
        "kidney_router_prob": float(tc["moe_kid_prob"]),
        "kidney_expert_idx": int(tc["moe_kid_exp"]),
    })
    moe_df.to_csv(out_dir / "panel_S3c_moe_kidney_expert_weights.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Panels 3e & 3f: Raw 256-d Fused Vector UMAP & Cosine ROC
    # ------------------------------------------------------------------
    d151 = obs.iloc[max_rows_151].copy().reset_index(drop=True)
    te_set = set(test_idx.tolist())
    d151["split"] = ["test" if int(r) in te_set else "train" for r in max_rows_151]
    d151["drug_name"] = d151["inchikey_14"].map(dict(zip(drug_df["inchikey_14"], drug_df["drug_name"])))
    d151["moa_primary"] = d151["inchikey_14"].map(dict(zip(drug_df["inchikey_14"], drug_df["moa_primary"])))

    y_151 = y_2585_all[max_rows_151].astype(np.float64)
    l2_drug = np.linalg.norm(y_151, axis=1)
    sym2i_2585 = {g: i for i, g in enumerate(syms_2585)}
    mit_idx = [sym2i_2585[g] for g in ("TOP2A", "MKI67", "CDK1", "CCNB1", "AURKB", "BIRC5") if g in sym2i_2585]
    inj_idx = [sym2i_2585[g] for g in ("HAVCR1", "LCN2", "GDF15", "ATF3", "CDKN1A", "HMOX1", "NQO1") if g in sym2i_2585]
    mit_scores = y_151[:, mit_idx].mean(axis=1)
    inj_scores = y_151[:, inj_idx].mean(axis=1)

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ecfp_151 = np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(np.float64) for s in d151["canonical_smiles"]], axis=0)

    zi_list = tc["zi_soup"]
    zp_list = tc["zp_soup"]
    sim_256 = np.mean([cosine_similarity(zi_list[s]) for s in range(zi_list.shape[0])], axis=0)
    dist_256 = np.clip(1.0 - sim_256, 0.0, 2.0)
    np.fill_diagonal(dist_256, 0.0)
    emb = umap.UMAP(n_neighbors=18, min_dist=0.35, metric="precomputed", random_state=42).fit_transform(dist_256)

    is_active = mit_scores <= -0.50
    tiers = np.where(is_active, "Active arrest", "Neutral / weak")
    if stats.spearmanr(emb[:, 0], mit_scores).statistic > 0.0:
        emb[:, 0] = -emb[:, 0]
    if float(np.median(emb[~is_active, 1])) < float(np.median(emb[is_active, 1])):
        emb[:, 1] = -emb[:, 1]

    te_mask151 = (d151["split"] == "test").to_numpy()
    y_bin151 = is_active.astype(int)
    rho_u1_mit, p_u1_mit = stats.spearmanr(emb[:, 0], mit_scores)
    auc_u1_all = float(roc_auc_score(y_bin151, emb[:, 0]))
    auc_u1_unseen = float(roc_auc_score(y_bin151[te_mask151], emb[te_mask151, 0]))
    mwu_u1_p = float(stats.mannwhitneyu(emb[is_active, 0], emb[~is_active, 0]).pvalue)
    sil_bin = float(silhouette_score(emb, y_bin151))

    pd.DataFrame({
        "drug_name": d151["drug_name"].astype(str).to_numpy(),
        "split": d151["split"].astype(str).to_numpy(),
        "moa_primary": d151["moa_primary"].astype(str).to_numpy(),
        "umap_1": emb[:, 0],
        "umap_2": emb[:, 1],
        "mitosis_log2fc": mit_scores,
        "injury_log2fc": inj_scores,
        "l2_2070": l2_drug,
        "response_tier": tiers,
        "umap1_mitosis_rho": float(rho_u1_mit),
        "umap1_mitosis_p": float(p_u1_mit),
        "umap1_auroc_all": auc_u1_all,
        "umap1_auroc_unseen": auc_u1_unseen,
        "umap1_mwu_p": mwu_u1_p,
        "sil_binary": sil_bin,
    }).to_csv(out_dir / "panel_e_raw_fused_umap.csv", index=False)

    idx_top50 = np.argsort(l2_drug)[-50:]
    iu50 = np.triu_indices(len(idx_top50), k=1)
    y_sim50 = cosine_similarity(y_151[idx_top50])[iu50]
    pos50 = y_sim50 >= 0.30
    neg50 = y_sim50 <= 0.05
    sel50 = pos50 | neg50
    yb50 = pos50[sel50].astype(np.int64)
    ec_top = ecfp_151[idx_top50]
    inter50 = ec_top @ ec_top.T
    cnt50 = ec_top.sum(axis=1)
    tani50 = (inter50 / np.maximum(cnt50[:, None] + cnt50[None, :] - inter50, 1e-8))[iu50]
    scaf50 = sel50 & (tani50 < 0.25)
    yb50_scaf = pos50[scaf50].astype(np.int64)

    roc_3f_rows = []
    roc_3f_summary = {}
    for rep_name, vlist in [
        ("Drug × kidney fused", [zi_list[s] for s in range(zi_list.shape[0])]),
        ("Chemical structure", [ecfp_151]),
        ("Drug vector alone", [zp_list[s] for s in range(zp_list.shape[0])]),
    ]:
        sim_v = np.mean([cosine_similarity(v[idx_top50]) for v in vlist], axis=0)[iu50]
        rho_rsa, p_rsa = stats.spearmanr(sim_v, y_sim50)
        auc_a = float(roc_auc_score(yb50, sim_v[sel50]))
        auc_s = float(roc_auc_score(yb50_scaf, sim_v[scaf50]))
        fpr, tpr, _ = roc_curve(yb50, sim_v[sel50])
        roc_3f_summary[rep_name] = {"auroc": auc_a, "auroc_scaffold": auc_s, "rsa_rho": float(rho_rsa), "rsa_p": float(p_rsa)}
        for f_v, t_v in zip(fpr, tpr):
            roc_3f_rows.append({
                "representation": rep_name,
                "fpr": float(f_v),
                "tpr": float(t_v),
                "auroc": auc_a,
                "auroc_scaffold": auc_s,
                "rsa_rho": float(rho_rsa),
                "rsa_p": float(p_rsa),
                "n_drugs": int(len(idx_top50)),
                "n_pairs": int(len(y_sim50)),
                "n_pos": int(pos50.sum()),
                "n_neg": int(neg50.sum()),
                "n_pos_scaffold": int((pos50 & (tani50 < 0.25)).sum()),
                "n_neg_scaffold": int((neg50 & (tani50 < 0.25)).sum()),
            })
    pd.DataFrame(roc_3f_rows).to_csv(out_dir / "panel_f_raw_fused_cosine_roc.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Panel S3b: Dose-response trajectories (2,585 measured genes)
    # ------------------------------------------------------------------
    name_map = dict(zip(drug_df["inchikey_14"], drug_df["drug_name"]))
    moa_map = dict(zip(drug_df["inchikey_14"], drug_df["moa_primary"]))
    te_obs = obs.iloc[test_idx].copy().reset_index(drop=True)
    y_te_2585 = y_2585_all[test_idx]
    p_te_2585 = p_2585_all[test_idx]
    p_s1_te_2585 = p_s1_2585_all[test_idx]
    p_rg_te_2585 = p_ridge_2585_all[test_idx]

    true_l2_2585 = np.linalg.norm(y_te_2585, axis=1)
    pred_l2_2585 = np.linalg.norm(p_te_2585, axis=1)
    s1_l2_2585 = np.linalg.norm(p_s1_te_2585, axis=1)
    ridge_l2_2585 = np.linalg.norm(p_rg_te_2585, axis=1)
    true_l2_972 = np.linalg.norm(y_te_972, axis=1)
    pred_l2_972 = np.linalg.norm(p_s2_te_972, axis=1)
    r_te_2585 = row_pearson_mask(y_te_2585, p_te_2585, np.ones(y_te_2585.shape[1], dtype=bool))
    r_te_972 = row_pearson_mask(y_te_972, p_s2_te_972, np.ones(y_te_972.shape[1], dtype=bool))

    proj_true = np.zeros(len(te_obs), dtype=np.float64)
    proj_pred = np.zeros(len(te_obs), dtype=np.float64)
    for _, grp in te_obs.groupby("inchikey_14"):
        pos = grp.index.to_numpy()
        p_max = pos[int(np.argmax(true_l2_2585[pos]))]
        v = y_te_2585[p_max].astype(np.float64)
        u = v / max(np.linalg.norm(v), 1e-12)
        proj_true[pos] = y_te_2585[pos] @ u
        proj_pred[pos] = p_te_2585[pos] @ u

    traj_df = pd.DataFrame({
        "orig_idx": test_idx,
        "condition_id": te_obs["condition_id"],
        "study": te_obs["study"],
        "inchikey_14": te_obs["inchikey_14"],
        "drug_name": te_obs["inchikey_14"].map(name_map),
        "moa_primary": te_obs["inchikey_14"].map(moa_map),
        "dose_uM": te_obs["dose_uM"],
        "log10_dose": np.log10(np.clip(te_obs["dose_uM"].to_numpy(), 1e-6, None)),
        "qc_replicate_corr_978": te_obs["qc_replicate_corr_978"],
        "true_l2_2070": true_l2_2585,
        "pred_l2_2070": pred_l2_2585,
        "stage1_l2_2070": s1_l2_2585,
        "ridge_l2_2070": ridge_l2_2585,
        "true_l2_972": true_l2_972,
        "pred_l2_972": pred_l2_972,
        "pearson_r_2070": r_te_2585,
        "pearson_r_972": r_te_972,
        "proj_true_2070": proj_true,
        "proj_pred_2070": proj_pred,
    })
    traj_df.to_csv(out_dir / "panel_b_trajectories_test.csv", index=False)

    synth_doses = tc["synth_doses"]
    log_syn = np.log10(synth_doses)
    syn_972 = tc["p_s2_soup_syn"][:, mask_978]
    syn_2585 = np.concatenate([syn_972, tc["p_s3_soup_syn"]], axis=1)
    ik_syn_map = {str(ik): i for i, ik in enumerate(tc["te_max_iks"].astype(str))}
    n_g = len(synth_doses)
    mono_rows = []
    for _, dr in drug_df[drug_df["split"] == "test"].reset_index(drop=True).iterrows():
        ik = str(dr["inchikey_14"])
        sub = traj_df[traj_df["inchikey_14"] == ik].sort_values("dose_uM")
        ld = sub["log10_dose"].to_numpy()
        rho_true, _ = safe_spearman(ld, sub["true_l2_2070"].to_numpy())
        rho_p2585, _ = safe_spearman(ld, sub["pred_l2_2070"].to_numpy())
        rho_p972, _ = safe_spearman(ld, sub["pred_l2_972"].to_numpy())
        rho_rg, _ = safe_spearman(ld, sub["ridge_l2_2070"].to_numpy())
        rho_ag, _ = safe_spearman(sub["true_l2_2070"].to_numpy(), sub["pred_l2_2070"].to_numpy())
        r_ag, _ = safe_pearson(sub["true_l2_2070"].to_numpy(), sub["pred_l2_2070"].to_numpy())
        r_proj, _ = safe_pearson(sub["proj_true_2070"].to_numpy(), sub["proj_pred_2070"].to_numpy())
        gi = ik_syn_map[ik]
        sl = slice(gi * n_g, (gi + 1) * n_g)
        rho_sg_2585, _ = safe_spearman(log_syn, np.linalg.norm(syn_2585[sl], axis=1))
        rho_sg_972, _ = safe_spearman(log_syn, np.linalg.norm(syn_972[sl], axis=1))
        mono_rows.append({
            "inchikey_14": ik,
            "drug_name": dr["drug_name"],
            "moa_primary": dr["moa_primary"],
            "n_conds": int(len(sub)),
            "max_rc_978": float(sub["qc_replicate_corr_978"].max()),
            "max_true_l2_2070": float(sub["true_l2_2070"].max()),
            "spearman_dose_true_2070": rho_true,
            "spearman_dose_pred_2070": rho_p2585,
            "spearman_dose_pred_972": rho_p972,
            "spearman_dose_ridge_2070": rho_rg,
            "spearman_true_vs_pred_l2": rho_ag,
            "pearson_true_vs_pred_l2": r_ag,
            "pearson_true_vs_pred_proj": r_proj,
            "synth_grid_spearman_2070": rho_sg_2585,
            "synth_grid_spearman_972": rho_sg_972,
        })
    mono_df = pd.DataFrame(mono_rows)
    mono_df.to_csv(out_dir / "panel_b_drug_monotonicity.csv", index=False)

    # ------------------------------------------------------------------
    # 6. Panel S3d: Cancer wet-lab vs RenCure (23 overlapping test drugs)
    # ------------------------------------------------------------------
    s3d_prev = pd.read_csv(out_dir / "panel_c_cancer_vs_kidney_drugs.csv")
    y_t_ov, m_s1_ov, m_s2_ov = [], [], []
    for _, row in s3d_prev.iterrows():
        ik = str(row["inchikey_14"])
        r_idx = np.where(te_obs["inchikey_14"].astype(str).values == ik)[0]
        r_doses = te_obs.iloc[r_idx]["dose_uM"].to_numpy(dtype=np.float64)
        best_r = int(r_idx[np.argmin(np.abs(np.log10(np.maximum(r_doses, 1e-6)) - np.log10(10.0)))])
        y_t_ov.append(y_te_972[best_r])
        m_s1_ov.append(p_s1_te_972[best_r])
        m_s2_ov.append(p_s2_te_972[best_r])

    n_ov = len(s3d_prev)
    y_t_ov = np.asarray(y_t_ov, dtype=np.float64)
    y_t_ctr = y_t_ov - y_t_ov.mean(axis=0, keepdims=True)
    m_s1_ov = np.asarray(m_s1_ov, dtype=np.float64)
    m_s2_ov = np.asarray(m_s2_ov, dtype=np.float64)
    m_s1_ctr = m_s1_ov - m_s1_ov.mean(axis=0, keepdims=True)
    m_s2_ctr = m_s2_ov - m_s2_ov.mean(axis=0, keepdims=True)

    r_raw_ov = {
        "rencure": np.array([safe_pearson(y_t_ov[i], m_s2_ov[i])[0] for i in range(n_ov)]),
    }
    r_ctr_ov = {
        "cancer_wetlab": s3d_prev["r_ctr_cancer_wetlab"].to_numpy(dtype=np.float64),
        "stage1": np.array([safe_pearson(y_t_ctr[i], m_s1_ctr[i])[0] for i in range(n_ov)]),
        "rencure": np.array([safe_pearson(y_t_ctr[i], m_s2_ctr[i])[0] for i in range(n_ov)]),
    }
    s3d_drugs_df = s3d_prev.copy()
    s3d_drugs_df["r_raw_rencure"] = r_raw_ov["rencure"]
    s3d_drugs_df["r_ctr_stage1"] = r_ctr_ov["stage1"]
    s3d_drugs_df["r_ctr_rencure"] = r_ctr_ov["rencure"]
    s3d_drugs_df["delta_r_ctr_rencure_vs_cancer"] = s3d_drugs_df["r_ctr_rencure"] - s3d_drugs_df["r_ctr_cancer_wetlab"]
    s3d_drugs_df = s3d_drugs_df.sort_values("r_ctr_rencure", ascending=False).reset_index(drop=True)
    s3d_drugs_df.to_csv(out_dir / "panel_c_cancer_vs_kidney_drugs.csv", index=False)

    s3d_sum_prev = pd.read_csv(out_dir / "panel_c_cancer_vs_kidney_summary.csv")
    ref_ren = r_ctr_ov["rencure"]
    s3d_sum_rows = []
    col_map_prev = {
        "RPTEC Train Mean": "r_ctr_rptec_train_mean",
        "UniCure": "r_ctr_unicure",
        "LINCS Kidney Wet-Lab": "r_ctr_lincs_kidney_wetlab",
        "From-Scratch (RPTEC)": "r_ctr_from_scratch",
        "LINCS Cancer Wet-Lab": "r_ctr_cancer_wetlab",
        "PRnet": "r_ctr_prnet",
    }
    for _, srow in s3d_sum_prev.iterrows():
        comp = str(srow["comparator"])
        row_d = srow.to_dict()
        if comp == "RenCure Transfer":
            vc = ref_ren
            row_d["mean_r_ctr"] = float(vc.mean())
            row_d["median_r_ctr"] = float(np.median(vc))
            row_d["std_r_ctr"] = float(vc.std(ddof=1))
            row_d["mean_r_raw"] = float(r_raw_ov["rencure"].mean())
            gr = col_pearson(y_t_ov, m_s2_ov)
            row_d["mean_gene_r_across23"] = float(gr[np.isfinite(gr)].mean())
        elif comp == "Stage 1 (No Transfer)":
            vc = r_ctr_ov["stage1"]
            row_d["mean_r_ctr"] = float(vc.mean())
            row_d["median_r_ctr"] = float(np.median(vc))
            row_d["std_r_ctr"] = float(vc.std(ddof=1))
            row_d["wilcoxon_p_rencure_gt"] = float(stats.wilcoxon(ref_ren, vc, alternative="greater").pvalue)
            row_d["n_wins_rencure_gt"] = int((ref_ren > vc).sum())
        else:
            cname = col_map_prev[comp]
            vals = s3d_drugs_df[cname].to_numpy(dtype=np.float64)
            ok = np.isfinite(vals)
            row_d["wilcoxon_p_rencure_gt"] = float(stats.wilcoxon(ref_ren[ok], vals[ok], alternative="greater").pvalue)
            row_d["n_wins_rencure_gt"] = int((ref_ren[ok] > vals[ok]).sum())
        s3d_sum_rows.append(row_d)
    pd.DataFrame(s3d_sum_rows).to_csv(out_dir / "panel_c_cancer_vs_kidney_summary.csv", index=False)

    # ------------------------------------------------------------------
    # 7. Panel S3e: 972 -> 2,585 pathway & TF recovery gain
    # ------------------------------------------------------------------
    prog_df = pd.read_parquet(lincs_dir / "decoupler_progeny.parquet")
    collectri_df = pd.read_csv(cache_dir / "collectri_human.tsv", sep="\t")
    lm_set = set(syms_972.tolist())
    all_set = set(syms_2585.tolist())
    g2585_idx = {g: i for i, g in enumerate(syms_2585)}
    lm_bool = np.arange(len(syms_2585)) < len(syms_972)
    p972_padded = p_te_2585.copy()
    p972_padded[:, ~lm_bool] = 0.0

    renal_panel_syms = set(core_2113.loc[core_2113["is_renal_panel"].astype(bool), "gene_symbol"].astype(str))
    modules = {
        "PT_Transporters": sorted(all_set & {
            "SLC5A2", "SLC5A1", "SLC2A2", "LRP2", "CUBN", "AQP1", "SLC22A6", "SLC22A8",
            "SLC22A2", "SLC47A1", "ABCB1", "ABCG2", "ABCC2", "ABCC4", "SLC13A1", "SLC13A3",
            "SLC34A1", "SLC34A3", "SLC9A3", "SLC1A1", "SLC7A7", "SLC7A9", "SLC3A1", "SLC4A4",
            "ATP1A1", "ATP1B1", "ATP6V1B1", "SLC16A1", "SLC16A4", "SLC22A1", "SLC22A4", "SLC22A5",
            "SLC22A11", "SLC22A12", "SLC12A1", "SLC12A3", "SLC17A1", "SLC17A3", "AQP2", "AQP3",
        }),
        "Tubular_Injury_Fibrosis": sorted(all_set & {
            "HAVCR1", "LCN2", "CLU", "TIMP1", "TIMP2", "MMP2", "MMP7", "MMP9", "FN1", "COL1A1",
            "COL1A2", "COL3A1", "COL4A1", "ACTA2", "TGFB1", "TGFBR1", "TGFBR2", "SMAD2", "SMAD3",
            "SMAD7", "SERPINE1", "CTGF", "CCN2", "VIM", "CDH2", "SPP1", "ICAM1", "VCAM1", "CCL2",
            "CXCL8", "CXCL1", "IL6", "IL1B", "TNF", "NFKB1", "RELA", "STAT3", "CDKN1A", "TP53",
            "GDF15", "CYR61", "CCN1", "SOX9", "PAX2", "PAX8", "KRT18", "KRT19", "CST3", "B2M",
        }),
        "Renal_Metabolism_FAO": sorted(all_set & {
            "PPARA", "PPARGC1A", "CPT1A", "CPT2", "ACOX1", "ACADM", "ACADSB", "HADHA", "ECHS1",
            "PCK1", "PCK2", "FBP1", "G6PC", "PDK4", "HMGCS2", "NR1H4", "RXRA", "ESRRA",
        }),
        "All_Renal_Panel_112": sorted(all_set & renal_panel_syms),
    }

    ct = collectri_df.copy()
    ct["sign"] = np.where(ct["is_inhibition"].astype(bool) & ~ct["is_stimulation"].astype(bool), -1.0, 1.0)
    ct_2585 = ct[ct["target_genesymbol"].isin(all_set)]

    gain_rows = []
    for min_k in (3, 5, 10):
        n_tf_972, n_tf_2585 = 0, 0
        t_972, t_2585 = [], []
        for _, grp in ct_2585.groupby("source_genesymbol"):
            tset = set(grp["target_genesymbol"])
            c_all, c_lm = len(tset), len(tset & lm_set)
            t_2585.append(c_all)
            t_972.append(c_lm)
            if c_all >= min_k:
                n_tf_2585 += 1
            if c_lm >= min_k:
                n_tf_972 += 1
        gain_rows.append({
            "category": "coverage_collectri",
            "name": f"TFs_min_{min_k}_targets",
            "n_targets_972": int(n_tf_972),
            "n_targets_2070": int(n_tf_2585),
            "mean_targets_972": float(np.mean(t_972)),
            "mean_targets_2070": float(np.mean(t_2585)),
            "r_972_vs_true2070": float("nan"),
            "r_2070_vs_true2070": float("nan"),
            "auroc_972_q75": float("nan"),
            "auroc_2070_q75": float("nan"),
            "gain_r": float("nan"),
            "gain_targets": int(n_tf_2585 - n_tf_972),
        })

    for mod_name, mgenes in modules.items():
        idxs = np.array([g2585_idx[g] for g in mgenes], dtype=np.int64)
        idxs_lm = np.array([g2585_idx[g] for g in mgenes if g in lm_set], dtype=np.int64)
        gt_s = y_te_2585[:, idxs].mean(axis=1)
        p2585_s = p_te_2585[:, idxs].mean(axis=1)
        p972_s = p972_padded[:, idxs_lm].mean(axis=1) if len(idxs_lm) > 0 else np.zeros(len(gt_s))
        r_972, _ = safe_pearson(gt_s, p972_s)
        r_2585, _ = safe_pearson(gt_s, p2585_s)
        thr = float(np.percentile(np.abs(gt_s), 75))
        y_bin = (np.abs(gt_s) >= thr).astype(int)
        auc_972 = float(roc_auc_score(y_bin, np.abs(p972_s))) if np.std(p972_s) > 1e-12 else 0.5
        auc_2585 = float(roc_auc_score(y_bin, np.abs(p2585_s))) if np.std(p2585_s) > 1e-12 else 0.5
        gain_rows.append({
            "category": "renal_module",
            "name": mod_name,
            "n_targets_972": int(len(idxs_lm)),
            "n_targets_2070": int(len(idxs)),
            "mean_targets_972": float(len(idxs_lm)),
            "mean_targets_2070": float(len(idxs)),
            "r_972_vs_true2070": r_972,
            "r_2070_vs_true2070": r_2585,
            "auroc_972_q75": auc_972,
            "auroc_2070_q75": auc_2585,
            "gain_r": r_2585 - r_972,
            "gain_targets": int(len(idxs) - len(idxs_lm)),
        })

    for p_name, grp in prog_df.groupby("source"):
        w_all = np.zeros(len(syms_2585), dtype=np.float32)
        w_lm = np.zeros(len(syms_2585), dtype=np.float32)
        n_l, n_a = 0, 0
        for _, rr in grp.iterrows():
            tgt = str(rr["target"])
            if tgt in g2585_idx:
                ii = g2585_idx[tgt]
                w_all[ii] = float(rr["weight"])
                n_a += 1
                if tgt in lm_set:
                    w_lm[ii] = float(rr["weight"])
                    n_l += 1
        if n_a < 5:
            continue
        gt_p = ulm_tstats_np(y_te_2585, w_all[:, None]).ravel()
        p2585_p = ulm_tstats_np(p_te_2585, w_all[:, None]).ravel()
        p972_p = ulm_tstats_np(p972_padded, w_lm[:, None]).ravel() if n_l >= 3 else np.zeros(len(gt_p))
        r_972, _ = safe_pearson(gt_p, p972_p)
        r_2585, _ = safe_pearson(gt_p, p2585_p)
        thr = float(np.percentile(np.abs(gt_p), 75))
        y_bin = (np.abs(gt_p) >= thr).astype(int)
        gain_rows.append({
            "category": "progeny_pathway",
            "name": str(p_name),
            "n_targets_972": int(n_l),
            "n_targets_2070": int(n_a),
            "mean_targets_972": float(n_l),
            "mean_targets_2070": float(n_a),
            "r_972_vs_true2070": r_972,
            "r_2070_vs_true2070": r_2585,
            "auroc_972_q75": float(roc_auc_score(y_bin, np.abs(p972_p))) if np.std(p972_p) > 1e-12 else 0.5,
            "auroc_2070_q75": float(roc_auc_score(y_bin, np.abs(p2585_p))) if np.std(p2585_p) > 1e-12 else 0.5,
            "gain_r": r_2585 - r_972,
            "gain_targets": int(n_a - n_l),
        })

    for tf in ("NFE2L2", "ATF4", "TP53", "HIF1A", "HNF4A", "PPARA", "NR1H4", "SMAD3", "NFKB1", "RELA", "STAT3", "DDIT3", "XBP1", "AHR"):
        grp = ct_2585[ct_2585["source_genesymbol"] == tf]
        if len(grp) < 5:
            continue
        w_all = np.zeros(len(syms_2585), dtype=np.float32)
        w_lm = np.zeros(len(syms_2585), dtype=np.float32)
        n_l, n_a = 0, 0
        for _, rr in grp.iterrows():
            tgt = str(rr["target_genesymbol"])
            ii = g2585_idx[tgt]
            w_all[ii] = float(rr["sign"])
            n_a += 1
            if tgt in lm_set:
                w_lm[ii] = float(rr["sign"])
                n_l += 1
        gt_t = ulm_tstats_np(y_te_2585, w_all[:, None]).ravel()
        p2585_t = ulm_tstats_np(p_te_2585, w_all[:, None]).ravel()
        p972_t = ulm_tstats_np(p972_padded, w_lm[:, None]).ravel() if n_l >= 3 else np.zeros(len(gt_t))
        r_972, _ = safe_pearson(gt_t, p972_t)
        r_2585, _ = safe_pearson(gt_t, p2585_t)
        thr = float(np.percentile(np.abs(gt_t), 75))
        y_bin = (np.abs(gt_t) >= thr).astype(int)
        gain_rows.append({
            "category": "collectri_tf",
            "name": tf,
            "n_targets_972": int(n_l),
            "n_targets_2070": int(n_a),
            "mean_targets_972": float(n_l),
            "mean_targets_2070": float(n_a),
            "r_972_vs_true2070": r_972,
            "r_2070_vs_true2070": r_2585,
            "auroc_972_q75": float(roc_auc_score(y_bin, np.abs(p972_t))) if np.std(p972_t) > 1e-12 else 0.5,
            "auroc_2070_q75": float(roc_auc_score(y_bin, np.abs(p2585_t))) if np.std(p2585_t) > 1e-12 else 0.5,
            "gain_r": r_2585 - r_972,
            "gain_targets": int(n_a - n_l),
        })
    gain_df = pd.DataFrame(gain_rows)
    gain_df.to_csv(out_dir / "panel_d_978_vs_2070_gain.csv", index=False)

    # ------------------------------------------------------------------
    # 8. Panel S3f: AZD8055 (30 uM) Hallmark Down ORA (2,585 genes)
    # ------------------------------------------------------------------
    hallmark_sets = {}
    for line in (cache_dir / "MSigDB_Hallmark_2020.gmt").read_text().splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            gs = set(parts[2:]) & all_set
            if len(gs) >= 5:
                hallmark_sets[parts[0]] = gs

    azd_ik = str(drug_df.loc[drug_df["drug_name"] == "AZD8055", "inchikey_14"].iloc[0])
    azd_idxs = te_obs[te_obs["inchikey_14"].astype(str) == azd_ik].index.to_numpy(dtype=np.int64)
    azd_best = int(azd_idxs[np.argmax(np.linalg.norm(y_te_2585[azd_idxs], axis=1))])
    azd_dose = float(te_obs.loc[azd_best, "dose_uM"])

    def _run_ora(q_syms: np.ndarray) -> pd.DataFrame:
        qs = set(q_syms) & all_set
        n_bg, n_q = len(all_set), len(qs)
        rows = []
        for term, gs in hallmark_sets.items():
            m = len(gs)
            k = len(qs & gs)
            pv = float(stats.hypergeom.sf(k - 1, n_bg, m, n_q)) if k > 0 else 1.0
            rows.append({"term": term, "k_overlap": int(k), "set_size": int(m), "pvalue": pv})
        odf = pd.DataFrame(rows).set_index("term")
        odf["padj"] = multipletests(odf["pvalue"].to_numpy(), method="fdr_bh")[1]
        odf["mlog10_padj"] = -np.log10(np.maximum(odf["padj"].to_numpy(), 1e-300))
        return odf

    o_true = _run_ora(syms_2585[np.argsort(-y_te_2585[azd_best])[-150:]])
    o_pred = _run_ora(syms_2585[np.argsort(-p_te_2585[azd_best])[-150:]])
    azd_ora = o_true[["k_overlap", "set_size", "pvalue", "padj", "mlog10_padj"]].join(
        o_pred[["k_overlap", "pvalue", "padj", "mlog10_padj"]],
        lsuffix="_true",
        rsuffix="_pred",
    ).reset_index()
    azd_ora.insert(0, "library", "MSigDB_Hallmark_2020")
    azd_ora.insert(0, "direction", "DOWN")
    azd_ora.insert(0, "dose_uM", azd_dose)
    azd_ora.insert(0, "drug_name", "AZD8055")
    azd_ora = azd_ora.sort_values("mlog10_padj_true", ascending=False).reset_index(drop=True)
    azd_ora.to_csv(out_dir / "panel_f_azd8055_hallmark_ora.csv", index=False)
    r_azd_ora, _ = safe_pearson(azd_ora["mlog10_padj_true"].to_numpy(), azd_ora["mlog10_padj_pred"].to_numpy())

    # ------------------------------------------------------------------
    # Summary JSON
    # ------------------------------------------------------------------
    summary = {
        "model_version": "Stage2(0.8*v2+0.2*holdout) + Stage3(PT-Transfer SwiGLU 5-seed) [Scheme-B 2,585 genes]",
        "sanity": {
            "stage2_lam02_all972_r": float(tc["sanity_s2_r"]),
            "stage3_pt_oracle_nonlm1613_r": float(tc["sanity_s3_r"]),
            "n_total_conds": int(len(obs)),
            "n_total_drugs": int(len(drug_df)),
            "n_test_conds": int(len(test_idx)),
            "n_test_drugs": int((drug_df["split"] == "test").sum()),
            "n_measured_lm": int(mask_978.sum()),
            "n_measured_exp": int(mask_nl.sum()),
            "n_measured_total": int(len(syms_2585)),
        },
        "drug_encoder_3a_3b": {
            "n_drugs": int(len(moas79)),
            "sil_umap_zdrug": sil_umap_z,
            "sil_umap_ecfp4": sil_umap_e,
            "sil_cos_zdrug": sil_cos_z,
            "sil_cos_ecfp4": sil_cos_e,
            "overall_auroc_all": float(auroc_3b_df.iloc[0]["auroc_all_zdrug"]),
            "overall_auroc_hop": float(auroc_3b_df.iloc[0]["auroc_hop_zdrug"]),
            "overall_auroc_ecfp4_hop": float(auroc_3b_df.iloc[0]["auroc_hop_ecfp4"]),
        },
        "dual_pillar_cell_expression": {
            "stage3_1098_gene_std_r": {
                "e2e_tr_1134": float(r_1613_std),
                "n_nonlm_measured": int(mask_nl.sum()),
            },
            "sig_genes": sig_rows,
        },
        "stage3_pt_weights_3d": {
            "n_genes": int(len(syms_1613)),
            "spearman_rho_x0": float(rho_w3),
            "spearman_p": float(p_w3),
            "mwu_p_pt_vs_nonpt": float(p_mwu_w3),
            "pt_mean": float(w_comb[m_pt].mean()),
            "nonpt_mean": float(w_comb[m_npt].mean()),
        },
        "moe_kidney_expert_S3c": {
            "kidney_expert_idx": int(tc["moe_kid_exp"]),
            "kidney_router_prob": float(tc["moe_kid_prob"]),
            "spearman_rho_gtex": float(rho_e5),
            "spearman_p_gtex": float(p_e5),
        },
        "raw_fused_vector_analysis": {
            "n_unique_drugs_umap": int(len(d151)),
            "n_active_arrest": int(is_active.sum()),
            "n_neutral_weak": int((~is_active).sum()),
            "umap1_mitosis_rho": float(rho_u1_mit),
            "umap1_mitosis_p": float(p_u1_mit),
            "umap1_auroc_all": auc_u1_all,
            "umap1_auroc_unseen": auc_u1_unseen,
            "umap1_mwu_p": mwu_u1_p,
            "sil_binary": sil_bin,
            "roc_summary": roc_3f_summary,
        },
        "dose_response_S3b": {
            "median_proj_pearson_test": float(mono_df["pearson_true_vs_pred_proj"].median()),
            "median_spearman_dose_pred_2585": float(mono_df["spearman_dose_pred_2070"].median()),
            "pct_synth_strict_mono_2585": float(100.0 * (mono_df["synth_grid_spearman_2070"] >= 0.999).mean()),
            "azd8055_proj_r": float(mono_df.loc[mono_df["drug_name"] == "AZD8055", "pearson_true_vs_pred_proj"].iloc[0]),
            "cddome_proj_r": float(mono_df.loc[mono_df["drug_name"] == "bardoxolone-methyl", "pearson_true_vs_pred_proj"].iloc[0]),
            "irinotecan_proj_r": float(mono_df.loc[mono_df["drug_name"] == "irinotecan", "pearson_true_vs_pred_proj"].iloc[0]),
        },
        "cancer_vs_kidney_S3d": {
            "n_drugs": int(n_ov),
            "mean_r_ctr_cancer": float(r_ctr_ov["cancer_wetlab"].mean()),
            "mean_r_ctr_rencure": float(r_ctr_ov["rencure"].mean()),
            "wins_rencure_vs_cancer": int((r_ctr_ov["rencure"] > r_ctr_ov["cancer_wetlab"]).sum()),
            "wilcoxon_p": float(stats.wilcoxon(r_ctr_ov["rencure"], r_ctr_ov["cancer_wetlab"], alternative="greater").pvalue),
        },
        "azd8055_ora_S3f": {
            "dose_uM": azd_dose,
            "true_fdr05": int((azd_ora["padj_true"] < 0.05).sum()),
            "pred_fdr05": int((azd_ora["padj_pred"] < 0.05).sum()),
            "both_fdr05": int(((azd_ora["padj_true"] < 0.05) & (azd_ora["padj_pred"] < 0.05)).sum()),
            "pearson_r_mlog10_padj": float(r_azd_ora),
        },
    }
    (out_dir / "fig3_signal_check_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "torch", "post"], default="all")
    args = parser.parse_args()

    out_dir = ROOT / "results/rencure_evaluation/tables/fig3"
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()

    if args.phase == "torch":
        run_torch_phase(ROOT, out_dir)
    elif args.phase == "post":
        run_post_phase(ROOT, out_dir)
    else:
        act79, ecfp79 = build_lincs79_active_drugs(ROOT) if sys.executable == str(POST_PYTHON) else (None, None)
        if act79 is None:
            subprocess.run(
                [str(POST_PYTHON), "-c",
                 f"import sys; sys.path.insert(0, '{script_path.parent}'); "
                 f"from compute_fig3_interpretability import build_lincs79_active_drugs; "
                 f"import numpy as np; from pathlib import Path; "
                 f"a, e = build_lincs79_active_drugs(Path('{ROOT}')); "
                 f"np.savez('{out_dir / '_lincs79_ecfp.npz'}', x_ecfp=e, ik14=a['inchikey_14'].to_numpy(), iname=a['pert_iname'].to_numpy(), moa=a['moa'].to_numpy(), mean_tas=a['mean_tas'].to_numpy(), n_obs=a['n_obs'].to_numpy())"],
                check=True,
            )
        else:
            np.savez(
                out_dir / "_lincs79_ecfp.npz",
                x_ecfp=ecfp79,
                ik14=act79["inchikey_14"].to_numpy(),
                iname=act79["pert_iname"].to_numpy(),
                moa=act79["moa"].to_numpy(),
                mean_tas=act79["mean_tas"].to_numpy(),
                n_obs=act79["n_obs"].to_numpy(),
            )
        subprocess.run([str(TORCH_PYTHON), str(script_path), "--phase", "torch"], check=True)
        subprocess.run([str(POST_PYTHON), str(script_path), "--phase", "post"], check=True)


if __name__ == "__main__":
    main()
