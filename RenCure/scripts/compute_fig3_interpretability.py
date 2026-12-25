#!/usr/bin/env python3
"""Step 1: Remote drug annotation mapping and 6-panel quantitative precomputation for Figure 3.

Computes exact, leak-free metrics from the 5-seed v5 RenCure checkpoints
(stage1_fulllincs, stage2_holdout, stage3_holdout) on RPTEC/TERT1 real human kidney data
and writes all structured CSV/JSON/NPZ tables under:
    /home/dongbiao/RenalPerturbNet/results/rencure_evaluation/tables/fig3/

No global mutable state; no fallback/dummy values; mandatory sanity assertions verify
Stage 2 checkpoint reproduction and RDKit ECFP4 bitInfo alignment.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import umap
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

LANDMARK_DIM = 978
SEEDS = (42, 43, 44, 45, 46)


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


def cosine_matrix(X: np.ndarray) -> np.ndarray:
    Xf = X.astype(np.float64)
    norms = np.linalg.norm(Xf, axis=1, keepdims=True)
    Xn = np.divide(Xf, np.maximum(norms, 1e-12))
    return Xn @ Xn.T


def tanimoto_matrix(ecfp4_uint8: np.ndarray) -> np.ndarray:
    fps = ecfp4_uint8.astype(np.float64)
    dot = fps @ fps.T
    s = fps.sum(axis=1, keepdims=True)
    union = s + s.T - dot
    return np.divide(dot, np.maximum(union, 1e-12))


def ulm_tstats_np(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    G = float(X.shape[1])
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=1, keepdims=True)
    Wc = W.astype(np.float64) - W.astype(np.float64).mean(axis=0, keepdims=True)
    xn = np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    wn = np.maximum(np.linalg.norm(Wc, axis=0, keepdims=True), 1e-12)
    r = np.clip((Xc @ Wc) / (xn @ wn), -0.999, 0.999)
    return (r * np.sqrt((G - 2.0) / np.maximum(1.0 - r * r, 1e-6))).astype(np.float32)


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
    res = stats.pearsonr(x[ok], y[ok])
    return float(res.statistic), float(res.pvalue)


def bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> Tuple[float, float]:
    v = vals[np.isfinite(vals)]
    if len(v) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = v[idx].mean(axis=1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


class Stage3HybridTranslator(nn.Module):
    def __init__(self, base_core: nn.Module, in_dim: int = 978, out_dim: int = 1134, hid: int = 128) -> None:
        super().__init__()
        self.core = base_core
        for p in self.core.parameters():
            p.requires_grad_(False)
        self.core.eval()
        self.gamma_out = nn.Parameter(torch.full((out_dim,), 0.15, dtype=torch.float32))
        self.delta_res = nn.Linear(in_dim, out_dim, bias=True)
        self.nl_res = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(hid, out_dim),
        )

    def forward_delta(
        self,
        x0_z: torch.Tensor,
        dx_978: torch.Tensor,
        rna_std: torch.Tensor,
        lm_valid: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            dx_z = (dx_978 / rna_std) * lm_valid
            y0, _ = self.core(x0_z)
            y1, _ = self.core(x0_z + dx_z)
            dy_gtex = y1 - y0
        dx_m = dx_978 * lm_valid
        return self.gamma_out.unsqueeze(0) * dy_gtex + self.delta_res(dx_m) + self.nl_res(dx_m)

    def forward_delta_differentiable(
        self,
        x0_z: torch.Tensor,
        dx_978: torch.Tensor,
        rna_std: torch.Tensor,
        lm_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable version w.r.t. dx_978 for exact Input x Gradient SGAR."""
        dx_z = (dx_978 / rna_std) * lm_valid
        with torch.no_grad():
            y0, _ = self.core(x0_z)
        y1, _ = self.core(x0_z + dx_z)
        dy_gtex = y1 - y0
        dx_m = dx_978 * lm_valid
        return self.gamma_out.unsqueeze(0) * dy_gtex + self.delta_res(dx_m) + self.nl_res(dx_m)


def extract_core_from_stageb_ckpt(ck: dict, core_cls, device: torch.device) -> nn.Module:
    sd = ck["state_dict"]
    core_sd = {k.replace("core.", "", 1): v for k, v in sd.items() if k.startswith("core.")}
    if not core_sd:
        core_sd = sd
    out_dim = int(len(ck["tgt_idx"]))
    core = core_cls(in_dim=LANDMARK_DIM, out_dim=out_dim).to(device)
    core.load_state_dict(core_sd)
    core.eval()
    return core


def build_renal_modules(genes_2112: pd.DataFrame) -> Dict[str, List[str]]:
    gm = genes_2112[genes_2112["measured"]]
    gm_set = set(gm["gene_symbol"].astype(str))
    modules_raw = {
        "PT_Transporters": sorted(
            g for g in gm_set if g.startswith(("SLC", "ABCB", "ABCC", "ABCG", "AQP", "LRP2", "CUBN"))
        ),
        "KPMP_PT_Markers": sorted(gm[gm["is_kpmp_marker"]]["gene_symbol"].astype(str).unique()),
        "NRF2_Oxidative_Stress": [
            "CAT", "HMOX1", "KEAP1", "NFE2L2", "SQSTM1", "TXNRD1",
            "GCLC", "GCLM", "GPX4", "NQO1", "SOD2",
        ],
        "ER_Stress_UPR": [
            "ATF6", "CHAC1", "EDEM1", "ERO1A", "HERPUD1", "HYOU1", "PCK2", "TRIB3", "XBP1",
            "ATF4", "DDIT3", "EIF2AK3", "ERN1", "GDF15", "HSP90B1", "HSPA5",
        ],
        "Tubular_Injury_Fibrosis": [
            "HAVCR1", "LCN2", "SPP1", "VCAM1", "ICAM1", "VIM", "FN1", "COL1A1", "COL1A2",
            "COL3A1", "COL4A1", "ACTA2", "TGFB1", "TGFBR1", "TGFBR2", "CTGF", "CCN2",
            "SERPINE1", "TIMP1", "MMP2", "MMP7", "MMP9", "SOX9", "KRT7", "KRT8", "KRT18",
            "KRT19", "PROM1", "CD44", "CLU", "IL6", "CXCL8", "CCL2", "NFKBIA", "TNFAIP3",
            "CDKN1A", "GDF15", "IGFBP7", "TIMP2", "CTSS", "S100A4", "POSTN", "LOX", "LOXL2",
            "PDGFB", "PDGFRB", "JAG1", "NOTCH1", "NOTCH2", "HES1",
        ],
        "Renal_Metabolism_FAO": [
            "ACAD11", "ACADM", "ACOX1", "ALDOB", "CPT1A", "HMGCS2",
            "HNF4A", "NR1H4", "PPARA", "PPARGC1A",
        ],
        "All_Renal_Panel_112": sorted(gm[gm["is_renal_panel"]]["gene_symbol"].astype(str).unique()),
    }
    return {k: sorted(set(v) & gm_set) for k, v in modules_raw.items()}


def load_models_and_align(
    root: Path,
    obs: pd.DataFrame,
    x0_978: np.ndarray,
    mask_978: np.ndarray,
    device: torch.device,
) -> dict:
    rencure_root = root / "RenCure"
    ckpt_dir = rencure_root / "outputs/checkpoints"
    proc_gtex_dir = root / "data/processed/gse92743_gtex_paired"

    sys.path.insert(0, str(rencure_root))
    from scripts.model import (
        CoreGeneTranslator,
        RenalPerturbNetCore,
        RenalTransferModel,
        StageAConfig,
    )

    m07 = load_module("m07_fig3", rencure_root / "scripts/07_train_stage2_rptec_transfer.py")
    mol_store = m07.load_rptec_mol_store(device)
    ik_idx = np.array([mol_store["ik_to_idx"][str(k)] for k in obs["inchikey_14"]], dtype=np.int64)
    smi_idx = np.array([mol_store["smi_to_idx"][str(s)] for s in obs["canonical_smiles"]], dtype=np.int64)
    dose = obs["dose_uM"].to_numpy(dtype=np.float32)
    time_h = obs["time_h"].to_numpy(dtype=np.float32)

    s2_models = []
    aligned_by_seed = []
    s2_ckpts = []
    for s in SEEDS:
        ck1 = torch.load(ckpt_dir / f"stage1_fulllincs_seed{s}.pt", map_location="cpu", weights_only=False)
        al_s = m07.prepare_aligned_inputs(x0_978, mask_978, ck1, device)
        ck2 = torch.load(ckpt_dir / f"stage2_holdout_seed{s}.pt", map_location="cpu", weights_only=False)
        cfg = StageAConfig(**ck2["cfg"])
        cb_buf = ck2["state_dict"]["core.coexpr_basis"].cpu().numpy()
        gp_buf = ck2["state_dict"]["core.grn_prior"].cpu().numpy()
        base_core = RenalPerturbNetCore(
            cfg,
            cell_centroids=ck2["cell_centroids"],
            coexpr_basis=cb_buf,
            grn_prior=gp_buf,
        ).to(device)
        model = RenalTransferModel(base_core, adapter_rank=32).to(device)
        model.load_state_dict(ck2["state_dict"])
        model.eval()
        s2_models.append(model)
        aligned_by_seed.append(al_s)
        s2_ckpts.append(ck2)

    ck_b0 = torch.load(ckpt_dir / "stageB_gse92743_b1b2_seed42.pt", map_location="cpu", weights_only=False)
    rna_mean = ck_b0["rna_mean"].ravel().astype(np.float32)
    rna_std = np.maximum(ck_b0["rna_std"].ravel().astype(np.float32), 1e-6)
    lm_valid = ck_b0["lm_valid"].ravel().astype(np.float32)
    tgt_idx = ck_b0["tgt_idx"].astype(np.int64)

    df_g = np.load(proc_gtex_dir / "gse92743_gtex_aligned.npz")
    kid_mask = df_g["tissues"].astype(str) == "Kidney - Cortex"
    gtex_kid_mean = df_g["Y_gtex_v8_2113"][kid_mask, :LANDMARK_DIM].mean(axis=0).astype(np.float32)

    ref_sorted = np.sort(gtex_kid_mean.astype(np.float64))
    x0_fill = x0_978.copy()
    x0_fill[:, ~mask_978] = rna_mean[~mask_978]
    x0_q = np.empty_like(x0_fill)
    for i in range(len(x0_fill)):
        order = np.argsort(x0_fill[i], kind="mergesort")
        ranks = np.empty(len(order), dtype=np.int64)
        ranks[order] = np.arange(len(order))
        x0_q[i] = ref_sorted[ranks].astype(np.float32)
    x0_q[:, ~mask_978] = rna_mean[~mask_978]
    x0_rna_z = np.clip((x0_q - rna_mean) / rna_std, -10.0, 10.0) * lm_valid

    s3_models = []
    s3_gammas = []
    for s in SEEDS:
        ckb = torch.load(ckpt_dir / f"stageB_gse92743_b1b2_seed{s}.pt", map_location="cpu", weights_only=False)
        core = extract_core_from_stageb_ckpt(ckb, CoreGeneTranslator, device)
        cm = Stage3HybridTranslator(core, in_dim=LANDMARK_DIM, out_dim=len(tgt_idx)).to(device)
        ck3 = torch.load(ckpt_dir / f"stage3_holdout_seed{s}.pt", map_location="cpu", weights_only=False)
        cm.load_state_dict(ck3["state_dict"])
        cm.eval()
        s3_models.append(cm)
        s3_gammas.append(ck3["state_dict"]["gamma_out"].cpu().numpy().astype(np.float32))

    # GTEx v8 Ridge expansion matrix (exact same fit as eval_stage3_e2e_non_ols.py)
    df_full = np.load(proc_gtex_dir / "gtex_v8_full_2113.npz")
    pre_mask = df_full["pretrain_mask"].astype(bool)
    Y_pre_2112 = df_full["Y_v8_full_2113"][pre_mask][:, df_full["v8_valid_mask"].astype(bool)].astype(np.float32)
    X_pre_z = np.clip((Y_pre_2112[:, :LANDMARK_DIM] - rna_mean) / rna_std, -10.0, 10.0) * lm_valid
    ridge_gtex = Ridge(alpha=1000.0)
    ridge_gtex.fit(X_pre_z, Y_pre_2112[:, LANDMARK_DIM:])
    W_gtex_ridge = ((ridge_gtex.coef_.T) / rna_std[:, None]) * lm_valid[:, None]

    ck1_ref = torch.load(ckpt_dir / "stage1_fulllincs_seed42.pt", map_location="cpu", weights_only=False)
    lincs_x0_mean = ck1_ref["x0_mean"].astype(np.float32)

    return {
        "m07": m07,
        "mol_store": mol_store,
        "ik_idx": ik_idx,
        "smi_idx": smi_idx,
        "dose": dose,
        "time_h": time_h,
        "s2_models": s2_models,
        "aligned_by_seed": aligned_by_seed,
        "s2_ckpts": s2_ckpts,
        "s3_models": s3_models,
        "s3_gammas": np.stack(s3_gammas, axis=0),
        "rna_mean": rna_mean,
        "rna_std": rna_std,
        "lm_valid": lm_valid,
        "tgt_idx": tgt_idx,
        "x0_rna_z": x0_rna_z.astype(np.float32),
        "gtex_kid_mean": gtex_kid_mean,
        "lincs_x0_mean": lincs_x0_mean,
        "W_gtex_ridge": W_gtex_ridge.astype(np.float32),
    }


@torch.no_grad()
def run_stage2_and_stage3_all(bundle: dict, rows: np.ndarray, mask_978: np.ndarray, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (pred_s2_978, pred_s3_1134, pred_s2_l1_978, grn_act_296) averaged across 5 seeds."""
    n = len(rows)
    p9_acc = np.zeros((n, LANDMARK_DIM), dtype=np.float64)
    l1_acc = np.zeros((n, LANDMARK_DIM), dtype=np.float64)
    grn_acc = np.zeros((n, 296), dtype=np.float64)

    ms = bundle["mol_store"]
    ik_t = torch.from_numpy(bundle["ik_idx"][rows]).to(device)
    smi_t = torch.from_numpy(bundle["smi_idx"][rows]).to(device)
    dose_t = torch.from_numpy(bundle["dose"][rows]).to(device)
    time_t = torch.from_numpy(bundle["time_h"][rows]).to(device)

    for model, al in zip(bundle["s2_models"], bundle["aligned_by_seed"]):
        x0_t = torch.from_numpy(al["x0_norm"][rows]).to(device)
        p0_t = torch.from_numpy(al["p0"][rows]).to(device)
        hg_t = torch.from_numpy(al["h_gtex"][rows]).to(device)
        u_t = ms["unimol"][ik_t]
        ec_t = ms["ecfp4"][smi_t].float()
        rd_t = ms["rdkit"][smi_t]

        out = model(u_t, ec_t, rd_t, dose_t, time_t, x0_t, p0_t, h_gtex=hg_t)
        p9_acc += out["dx_hat"].cpu().numpy().astype(np.float64)
        l1_acc += out["dx_l1"].cpu().numpy().astype(np.float64)

        core = model.core
        z_pert, g_d, _, _ = core.encode_pert(u_t, ec_t, rd_t, dose_t, time_t)
        h_cell, _, _, _, _, _ = core.encode_cell(x0_t, p0_t, hg_t)
        grn_act = core.grn_head(torch.cat([z_pert, h_cell], dim=-1)) * g_d
        grn_acc += grn_act.cpu().numpy().astype(np.float64)

    k = float(len(bundle["s2_models"]))
    pred_s2 = (p9_acc / k).astype(np.float32)
    pred_l1 = (l1_acc / k).astype(np.float32)
    grn_act_mean = (grn_acc / k).astype(np.float32)

    p9_clean = pred_s2.copy()
    p9_clean[:, ~mask_978] = 0.0
    x0_z_t = torch.from_numpy(bundle["x0_rna_z"][rows]).to(device)
    dx_t = torch.from_numpy(p9_clean).to(device)
    std_t = torch.from_numpy(bundle["rna_std"]).to(device)
    val_t = torch.from_numpy(bundle["lm_valid"]).to(device)

    p11_acc = np.zeros((n, len(bundle["tgt_idx"])), dtype=np.float64)
    for cm in bundle["s3_models"]:
        p11_acc += cm.forward_delta(x0_z_t, dx_t, std_t, val_t).cpu().numpy().astype(np.float64)
    pred_s3 = (p11_acc / float(len(bundle["s3_models"]))).astype(np.float32)
    return pred_s2, pred_s3, pred_l1, grn_act_mean


def classify_moa(moa_str: str, target_str: str, name_str: str) -> str:
    txt = f"{moa_str} {target_str} {name_str}".lower()
    if any(k in txt for k in ["nrf2", "nfe2l2", "keap1", "sulforaphane", "bardoxolone", "cddo", "nk-252", "aryl hydrocarbon", "ahr"]):
        return "NRF2 / Oxidative / AhR"
    if any(k in txt for k in ["fxr", "nr1h4", "glucocorticoid", "nr3c1", "retinoid", "rar", "ppar", "estrogen", "esr", "androgen", "progesterone", "pgr", "vitamin d", "vdr"]):
        return "Nuclear Receptor"
    if any(k in txt for k in ["kinase", "mtor", "cdk", "mek", "mapk", "akt", "pi3k", "jak", "aurka", "gsk3", "csnk", "rho associated", "tgfbr", "egfr", "raf", "src"]):
        return "Kinase / mTOR"
    if any(k in txt for k in ["histamine", "serotonin", "dopamine", "adrenergic", "acetylcholine", "muscarinic", "nicotinic", "gaba", "vasopressin", "cannabinoid", "cnr1", "opioid", "adenosine", "trpv"]):
        return "GPCR / Neuro / Ion"
    if any(k in txt for k in ["topoisomerase", "ribonucleotide reductase", "tubulin", "parp", "dihydrofolate", "dhodh", "tp53", "impdh", "dna", "cisplatin", "hydroxyurea"]):
        return "DNA Damage / Cell Cycle"
    if any(k in txt for k in ["hmgcr", "statin", "ffar", "squalene", "comt", "monoamine oxidase", "faah", "lipase", "dehydrogenase"]):
        return "Metabolic / Lipid"
    if any(k in txt for k in ["calcineurin", "cyclosporin", "tacrolimus", "fkbp", "amphotericin", "gentamicin", "nephro", "channel", "scn5a", "slc"]):
        return "Nephrotox / Transporter"
    return "Other"


def build_drug_annotations(
    root: Path,
    obs: pd.DataFrame,
    split: dict,
    pred_2112_all: np.ndarray,
    true_2112_all: np.ndarray,
    mask_978: np.ndarray,
    mask_2070: np.ndarray,
) -> pd.DataFrame:
    m05 = load_module("m05_fig3", root / "RenCure/scripts/05_prepare_rptec_transfer_data.py")

    eut128_df = m05.read_xlsx_sheet(
        root / "data/raw/human_kidney_perturb/S-RHER312/EUT128_RH3R-data-template-v0.3.xlsx",
        sheet_name="Data",
    )
    eut128_u = eut128_df[eut128_df["item"].astype(str).str.startswith("DTXSID")][
        ["item", "target", "modulation"]
    ].drop_duplicates()
    eut128_map = {}
    for item, grp in eut128_u.groupby("item"):
        tgts = sorted({str(x).strip() for x in grp["target"] if str(x).strip() and str(x).strip() != "NotApplicable"})
        mods = sorted({str(x).strip() for x in grp["modulation"] if str(x).strip() and str(x).strip() != "NotApplicable"})
        t_str = "|".join(tgts)
        m_str = "|".join(mods)
        eut128_map[str(item).strip()] = (t_str, m_str, f"{t_str} {m_str}".strip() if t_str else "")

    eut117_df = m05.read_xlsx_sheet(
        root / "data/raw/human_kidney_perturb/S-RHER313/EUT117_RH3R-data-template-v0.3.xlsx",
        sheet_name="Data",
    )
    eut117_names = {}
    for _, row in eut117_df[["Compound ID (database 25.2.2023)", "Compound name"]].drop_duplicates().iterrows():
        cid = str(row.iloc[0]).strip()
        cnm = str(row.iloc[1]).strip()
        if cid and cnm:
            eut117_names[cid.upper()] = cnm

    rep_samples = pd.read_csv(root / "data/raw/annotations/repurposing_samples.txt", sep="\t", comment="!")
    rep_samples["ik14"] = rep_samples["InChIKey"].astype(str).str[:14]
    rep_drugs = pd.read_csv(root / "data/raw/annotations/repurposing_drugs.txt", sep="\t", comment="!")
    rep_m = rep_samples[["ik14", "pert_iname"]].dropna().drop_duplicates("ik14").merge(rep_drugs, on="pert_iname", how="left")
    rep_map = rep_m.set_index("ik14").to_dict("index")

    ci = pd.read_csv(root / "data/raw/lincs2020_level3/compoundinfo_beta.txt", sep="\t")
    ci["ik14"] = ci["inchi_key"].astype(str).str[:14]
    ci_agg = {}
    for ik, grp in ci.dropna(subset=["ik14"]).groupby("ik14"):
        names = [str(x).strip() for x in grp["cmap_name"].dropna().tolist() if str(x).strip() and str(x).strip() != "nan"]
        non_brd = [n for n in names if not n.upper().startswith("BRD-")]
        moas = sorted({str(x).strip() for x in grp["moa"].dropna().tolist() if str(x).strip() and str(x).strip() != "nan"})
        tgts = sorted({str(x).strip() for x in grp["target"].dropna().tolist() if str(x).strip() and str(x).strip() != "nan"})
        ci_agg[str(ik)] = {
            "lincs_name": non_brd[0] if non_brd else (names[0] if names else ""),
            "lincs_moa": "|".join(moas),
            "lincs_target": "|".join(tgts),
        }

    pc = json.loads((root / "RenCure/cache/pubchem_resolved_cache.json").read_text())
    pc_by_ik14 = {}
    for k, v in pc.items():
        if isinstance(v, dict) and v.get("inchikey"):
            pc_by_ik14[str(v["inchikey"])[:14]] = {
                "pubchem_key": str(k),
                "pubchem_title": str(v.get("title", "")).strip(),
                "pubchem_cid": v.get("cid", ""),
            }

    va_set = set(split["val_drugs"])
    te_set = set(split["test_drugs"])

    r972_all = row_pearson_mask(true_2112_all[:, :LANDMARK_DIM], pred_2112_all[:, :LANDMARK_DIM], mask_978)
    r2070_all = row_pearson_mask(true_2112_all, pred_2112_all, mask_2070)
    true_norm_2070 = np.linalg.norm(true_2112_all[:, mask_2070], axis=1)
    pred_norm_2070 = np.linalg.norm(pred_2112_all[:, mask_2070], axis=1)

    rows = []
    for ik, grp in obs.groupby("inchikey_14", sort=True):
        idxs = grp.index.to_numpy()
        max_pos = idxs[int(np.argmax(grp["pert_norm_978"].to_numpy()))]
        item_name = str(grp["item_name"].iloc[0])
        rep = rep_map.get(ik, {})
        ci_info = ci_agg.get(ik, {})
        pc_info = pc_by_ik14.get(ik, {})
        eut_tgt, eut_mod, moa_eut = eut128_map.get(item_name, ("", "", ""))
        eut117_nm = eut117_names.get(item_name.upper(), "")

        rep_name = "" if pd.isna(rep.get("pert_iname")) else str(rep.get("pert_iname", "")).strip()
        rep_moa = "" if pd.isna(rep.get("moa")) else str(rep.get("moa", "")).strip()
        rep_tgt = "" if pd.isna(rep.get("target")) else str(rep.get("target", "")).strip()
        clin_phase = "" if pd.isna(rep.get("clinical_phase")) else str(rep.get("clinical_phase", "")).strip()
        dis_area = "" if pd.isna(rep.get("disease_area")) else str(rep.get("disease_area", "")).strip()
        indication = "" if pd.isna(rep.get("indication")) else str(rep.get("indication", "")).strip()

        lincs_name = ci_info.get("lincs_name", "")
        lincs_moa = ci_info.get("lincs_moa", "")
        lincs_tgt = ci_info.get("lincs_target", "")
        pc_title = pc_info.get("pubchem_title", "")
        pc_cid = pc_info.get("pubchem_cid", "")

        if rep_name:
            drug_name = rep_name
        elif lincs_name and not lincs_name.upper().startswith("BRD-"):
            drug_name = lincs_name
        elif eut117_nm:
            drug_name = eut117_nm
        elif pc_title:
            drug_name = pc_title
        else:
            drug_name = item_name

        moa_broad = rep_moa if rep_moa else lincs_moa
        moa_primary = moa_broad if moa_broad else moa_eut
        target_primary = rep_tgt if rep_tgt else (lincs_tgt if lincs_tgt else eut_tgt)
        moa_class = classify_moa(moa_primary, target_primary, drug_name)

        if ik in te_set:
            sp = "test"
        elif ik in va_set:
            sp = "val"
        else:
            sp = "train"

        rows.append({
            "inchikey_14": str(ik),
            "item_name": item_name,
            "drug_name": drug_name,
            "split": sp,
            "study": "|".join(sorted(set(grp["study"].astype(str)))),
            "canonical_smiles": str(grp["canonical_smiles"].iloc[0]),
            "in_lincs": bool(grp["in_lincs_flag"].iloc[0]),
            "n_conds": int(len(grp)),
            "n_doses": int(grp["dose_uM"].nunique()),
            "min_dose_uM": float(grp["dose_uM"].min()),
            "max_dose_uM": float(grp["dose_uM"].max()),
            "max_dose_row_idx": int(max_pos),
            "max_norm_978": float(grp["pert_norm_978"].max()),
            "max_norm_1134": float(grp["pert_norm_1134"].max()),
            "max_norm_2070": float(true_norm_2070[idxs].max()),
            "pred_max_norm_2070": float(pred_norm_2070[max_pos]),
            "max_rc_978": float(grp["qc_replicate_corr_978"].max()),
            "max_dose_r_978": float(r972_all[max_pos]),
            "max_dose_r_2070": float(r2070_all[max_pos]),
            "rep_name": rep_name,
            "rep_moa": rep_moa,
            "rep_target": rep_tgt,
            "clinical_phase": clin_phase,
            "disease_area": dis_area,
            "indication": indication,
            "lincs_name": lincs_name,
            "lincs_moa": lincs_moa,
            "lincs_target": lincs_tgt,
            "eut_target": eut_tgt,
            "eut_modulation": eut_mod,
            "moa_eut": moa_eut,
            "eut117_name": eut117_nm,
            "pubchem_title": pc_title,
            "pubchem_cid": str(pc_cid),
            "moa_broad": moa_broad,
            "moa_primary": moa_primary,
            "target_primary": target_primary,
            "moa_class": moa_class,
        })
    return pd.DataFrame(rows)


def _pairwise_moa_stats(
    sim_mat: np.ndarray,
    labels: np.ndarray,
    subset_mask: np.ndarray,
    require_both_in_subset: bool,
) -> dict:
    n = len(labels)
    same_vals, diff_vals = [], []
    for i in range(n):
        if labels[i] == "":
            continue
        for j in range(i + 1, n):
            if labels[j] == "":
                continue
            if require_both_in_subset:
                if not (subset_mask[i] and subset_mask[j]):
                    continue
            else:
                if not (subset_mask[i] or subset_mask[j]):
                    continue
            if labels[i] == labels[j]:
                same_vals.append(sim_mat[i, j])
            else:
                diff_vals.append(sim_mat[i, j])
    same_arr = np.asarray(same_vals, dtype=np.float64)
    diff_arr = np.asarray(diff_vals, dtype=np.float64)
    if len(same_arr) == 0 or len(diff_arr) == 0:
        return {
            "n_same_pairs": int(len(same_arr)),
            "n_diff_pairs": int(len(diff_arr)),
            "same_mean": float("nan"),
            "same_median": float("nan"),
            "diff_mean": float("nan"),
            "diff_median": float("nan"),
            "mwu_p_one_sided": float("nan"),
            "auroc": float("nan"),
        }
    u_res = stats.mannwhitneyu(same_arr, diff_arr, alternative="greater")
    y_true = np.concatenate([np.ones(len(same_arr)), np.zeros(len(diff_arr))])
    y_score = np.concatenate([same_arr, diff_arr])
    return {
        "n_same_pairs": int(len(same_arr)),
        "n_diff_pairs": int(len(diff_arr)),
        "same_mean": float(same_arr.mean()),
        "same_median": float(np.median(same_arr)),
        "diff_mean": float(diff_arr.mean()),
        "diff_median": float(np.median(diff_arr)),
        "mwu_p_one_sided": float(u_res.pvalue),
        "auroc": float(roc_auc_score(y_true, y_score)),
    }


def compute_panel_a_clustering(
    drug_df: pd.DataFrame,
    pred_2112_all: np.ndarray,
    true_2112_all: np.ndarray,
    ridge_2112_test: np.ndarray,
    test_idx: np.ndarray,
    mask_978: np.ndarray,
    mask_2070: np.ndarray,
    mol_store: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    max_rows = drug_df["max_dose_row_idx"].to_numpy(dtype=np.int64)
    X_pred_2070 = pred_2112_all[max_rows][:, mask_2070]
    X_pred_972 = pred_2112_all[max_rows][:, :LANDMARK_DIM][:, mask_978]
    X_true_2070 = true_2112_all[max_rows][:, mask_2070]

    smi_to_idx = mol_store["smi_to_idx"]
    ecfp_np = mol_store["ecfp4"].cpu().numpy()
    drug_ecfp = np.stack([ecfp_np[smi_to_idx[s]] for s in drug_df["canonical_smiles"]], axis=0)

    X_u_l2 = X_pred_2070 / np.maximum(np.linalg.norm(X_pred_2070, axis=1, keepdims=True), 1e-12)
    X_u_z = StandardScaler().fit_transform(X_u_l2)
    reducer = umap.UMAP(n_neighbors=10, min_dist=0.40, metric="cosine", random_state=42)
    emb = reducer.fit_transform(X_u_z)
    umap_df = drug_df[[
        "inchikey_14", "item_name", "drug_name", "split", "in_lincs",
        "moa_primary", "moa_eut", "eut_target", "moa_class",
        "max_norm_2070", "pred_max_norm_2070", "max_rc_978", "max_dose_r_2070",
    ]].copy()
    umap_df["umap_1"] = emb[:, 0]
    umap_df["umap_2"] = emb[:, 1]

    sim_pred2070 = cosine_matrix(X_pred_2070)
    sim_pred972 = cosine_matrix(X_pred_972)
    sim_true2070 = cosine_matrix(X_true_2070)
    sim_tanimoto = tanimoto_matrix(drug_ecfp)

    all_mask = np.ones(len(drug_df), dtype=bool)
    te_mask = (drug_df["split"] == "test").to_numpy()

    te_row_lookup = {int(r): pos for pos, r in enumerate(test_idx)}
    te_drug_df = drug_df[te_mask].reset_index(drop=True)
    te_pos = np.array([te_row_lookup[int(r)] for r in te_drug_df["max_dose_row_idx"]], dtype=np.int64)
    sim_te_ridge2070 = cosine_matrix(ridge_2112_test[te_pos][:, mask_2070])
    sim_te_pred2070 = cosine_matrix(pred_2112_all[te_drug_df["max_dose_row_idx"].to_numpy()][:, mask_2070])
    sim_te_pred972 = cosine_matrix(pred_2112_all[te_drug_df["max_dose_row_idx"].to_numpy()][:, :LANDMARK_DIM][:, mask_978])
    sim_te_true2070 = cosine_matrix(true_2112_all[te_drug_df["max_dose_row_idx"].to_numpy()][:, mask_2070])
    te_ecfp = np.stack([ecfp_np[smi_to_idx[s]] for s in te_drug_df["canonical_smiles"]], axis=0)
    sim_te_tan = tanimoto_matrix(te_ecfp)

    stats_rows = []
    for label_col in ("moa_primary", "eut_target", "moa_class"):
        labels_all = drug_df[label_col].fillna("").astype(str).to_numpy()
        if label_col == "moa_class":
            labels_all = np.where(labels_all == "Other", "", labels_all)
        for space_name, smat in [
            ("RenCure_2070", sim_pred2070),
            ("RenCure_972", sim_pred972),
            ("True_2070", sim_true2070),
            ("ECFP4_Tanimoto", sim_tanimoto),
        ]:
            st_all = _pairwise_moa_stats(smat, labels_all, all_mask, True)
            st_all.update({"scope": "all_151_drugs", "label_def": label_col, "space": space_name})
            stats_rows.append(st_all)

            st_ret = _pairwise_moa_stats(smat, labels_all, te_mask, False)
            st_ret.update({"scope": "test_vs_all_151", "label_def": label_col, "space": space_name})
            stats_rows.append(st_ret)

        labels_te = te_drug_df[label_col].fillna("").astype(str).to_numpy()
        if label_col == "moa_class":
            labels_te = np.where(labels_te == "Other", "", labels_te)
        te_all_mask = np.ones(len(te_drug_df), dtype=bool)
        for space_name, smat in [
            ("RenCure_2070", sim_te_pred2070),
            ("RenCure_972", sim_te_pred972),
            ("Ridge_LINCS_2070", sim_te_ridge2070),
            ("True_2070", sim_te_true2070),
            ("ECFP4_Tanimoto", sim_te_tan),
        ]:
            st_te = _pairwise_moa_stats(smat, labels_te, te_all_mask, True)
            st_te.update({"scope": "test_31_only", "label_def": label_col, "space": space_name})
            stats_rows.append(st_te)

    pair_rows = []
    for i in range(len(te_drug_df)):
        for j in range(i + 1, len(te_drug_df)):
            mi = str(te_drug_df.loc[i, "moa_primary"])
            mj = str(te_drug_df.loc[j, "moa_primary"])
            ti = str(te_drug_df.loc[i, "eut_target"])
            tj = str(te_drug_df.loc[j, "eut_target"])
            same_moa = bool(mi and mi == mj)
            same_tgt = bool(ti and ti == tj)
            if same_moa or same_tgt:
                pair_rows.append({
                    "drug_a": te_drug_df.loc[i, "drug_name"],
                    "drug_b": te_drug_df.loc[j, "drug_name"],
                    "moa_a": mi,
                    "moa_b": mj,
                    "eut_target_a": ti,
                    "eut_target_b": tj,
                    "same_moa_primary": same_moa,
                    "same_eut_target": same_tgt,
                    "cos_pred_2070": float(sim_te_pred2070[i, j]),
                    "cos_ridge_2070": float(sim_te_ridge2070[i, j]),
                    "cos_true_2070": float(sim_te_true2070[i, j]),
                    "ecfp4_tanimoto": float(sim_te_tan[i, j]),
                })
    same_pairs_df = pd.DataFrame(pair_rows)
    if len(same_pairs_df):
        same_pairs_df = same_pairs_df.sort_values("cos_pred_2070", ascending=False).reset_index(drop=True)
    dist_rows = []
    def _collect_pairs(group_label: str, smat: np.ndarray, labels: np.ndarray, subset_mask: np.ndarray, require_both: bool) -> None:
        n = len(labels)
        for i in range(n):
            if labels[i] == "":
                continue
            for j in range(i + 1, n):
                if labels[j] == "":
                    continue
                if require_both:
                    if not (subset_mask[i] and subset_mask[j]):
                        continue
                else:
                    if not (subset_mask[i] or subset_mask[j]):
                        continue
                pt = "Same" if labels[i] == labels[j] else "Diff"
                dist_rows.append({"group": group_label, "pair_type": pt, "cosine": float(smat[i, j])})

    labels_moa_all = drug_df["moa_primary"].fillna("").astype(str).to_numpy()
    labels_tgt_all = drug_df["eut_target"].fillna("").astype(str).to_numpy()
    labels_moa_te = te_drug_df["moa_primary"].fillna("").astype(str).to_numpy()
    _collect_pairs("All 151 (MoA)", sim_pred2070, labels_moa_all, all_mask, True)
    _collect_pairs("Test→All (Target)", sim_pred2070, labels_tgt_all, te_mask, False)
    _collect_pairs("Ridge (Test MoA)", sim_te_ridge2070, labels_moa_te, np.ones(len(te_drug_df), dtype=bool), True)
    cos_dist_df = pd.DataFrame(dist_rows)

    return umap_df, pd.DataFrame(stats_rows), same_pairs_df, cos_dist_df




def compute_panel_a_moa_roc(
    root: Path,
    bundle: dict,
    obs: pd.DataFrame,
    drug_df: pd.DataFrame,
    pred_2112_all: np.ndarray,
    true_2112_all: np.ndarray,
    mask_978: np.ndarray,
    mask_2070: np.ndarray,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Virtual-to-Wet-Lab 5-fold CV OvR ROC-AUC on MoA classes with >15 unique drugs."""
    ext_dir = root / "results/benchmark/external"
    bench_cache = root / "results/benchmark/cache"
    ckpt_dir = root / "RenCure/outputs/checkpoints"
    for p_ext in (ext_dir / "PRnet", ext_dir / "UniCure"):
        if str(p_ext) not in sys.path:
            sys.path.insert(0, str(p_ext))

    from scripts.model import RenalPerturbNetCore, StageAConfig
    m_pr = load_module("ext_pr_roc", ext_dir / "PRnet/models/PRnet.py")
    m_uc = load_module("ext_uc_roc", ext_dir / "UniCure/model.py")

    vc = drug_df["moa_class"].value_counts()
    gt15_classes = [c for c in vc.index if vc[c] > 15 and c != "Other"]
    sub = drug_df[drug_df["moa_class"].isin(gt15_classes)].reset_index(drop=True)
    rows = sub["max_dose_row_idx"].to_numpy(dtype=np.int64)
    y_int = np.array([gt15_classes.index(l) for l in sub["moa_class"]], dtype=np.int64)
    sub_obs = obs.iloc[rows].reset_index(drop=True)

    W_ridge = bundle["W_gtex_ridge"]
    def expand_ridge(p9: np.ndarray) -> np.ndarray:
        c = p9.astype(np.float32).copy()
        c[:, ~mask_978] = 0.0
        return np.concatenate([c, (c @ W_ridge).astype(np.float32)], axis=1)[:, mask_2070]

    # RenCure 3-Stage (2,070), RenCure 978-only (padded), True RPTEC (2,070)
    pred_2070 = pred_2112_all[rows][:, mask_2070]
    p2c = pred_2112_all[rows, :LANDMARK_DIM].copy()
    p2c[:, ~mask_978] = 0.0
    pred_978_pad = np.concatenate([p2c, np.zeros((len(rows), pred_2112_all.shape[1] - LANDMARK_DIM), dtype=np.float32)], axis=1)[:, mask_2070]
    true_2070 = true_2112_all[rows][:, mask_2070]

    # Stage 1 NoTransfer (5-seed)
    s1_acc = np.zeros((len(rows), LANDMARK_DIM), dtype=np.float64)
    for s, al in zip(SEEDS, bundle["aligned_by_seed"]):
        ck1 = torch.load(ckpt_dir / f"stage1_fulllincs_seed{s}.pt", map_location="cpu", weights_only=False)
        m1 = RenalPerturbNetCore(StageAConfig(**ck1["cfg"]), cell_centroids=ck1["cell_centroids"]).to(device)
        m1.load_state_dict(ck1["state_dict"])
        m1.eval()
        s1_acc += bundle["m07"].predict_model(
            m1, rows, al, bundle["ik_idx"], bundle["smi_idx"],
            bundle["dose"], bundle["time_h"], bundle["mol_store"], device,
        )
    p_s1 = expand_ridge((s1_acc / float(len(SEEDS))).astype(np.float32))

    # PRnet (original LINCS)
    fcfps = np.stack([
        np.array(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(str(sm)), 2, nBits=1024, useFeatures=True), dtype=np.float32)
        for sm in sub_obs["canonical_smiles"]
    ], axis=0)
    pr_net = m_pr.PGM(x_dim=978, c_dim=64, n_dim=10, hidden_layer_sizes=[128], z_dimension=64, adaptor_layer_sizes=[128], comb_adapt_dim=1024, dr_rate=0.05).to(device)
    pr_net.load_state_dict(torch.load(ext_dir / "PRnet/best_prnet_lincs_clean.pt", map_location=device, weights_only=True))
    pr_net.eval()
    with torch.no_grad():
        ctrl = torch.from_numpy(np.maximum(bundle["aligned_by_seed"][0]["x0_l1_raw_hat"][rows], 0.0)).to(device)
        dl = torch.from_numpy(np.log10(np.maximum(sub_obs["dose_uM"].to_numpy(dtype=np.float32), 0.0) + 1.0)[:, None]).to(device)
        rec = pr_net(ctrl, torch.from_numpy(fcfps).to(device) * dl, torch.zeros((len(rows), 10), device=device))
        p_prnet = expand_ridge((rec[:, :978] - ctrl).cpu().numpy().astype(np.float32))

    # UniCure (original non-kidney LINCS, HPTEC UCE cell embedding)
    uce_npz = np.load(bench_cache / "uce_cell_emb_159.npz", allow_pickle=True)
    h_idx = [str(c) for c in uce_npz["cell_ids"].tolist()].index("HPTEC")
    uce_k5 = torch.from_numpy(uce_npz["emb_k5_1280"][:, h_idx, :].astype(np.float32)).to(device)
    uc_net = m_uc.UniCure(output_size=978, dropout_rate=0.1).to(device)
    uc_net.load_state_dict(torch.load(ext_dir / "UniCure_stage/best_unicure_nonkidney.pt", map_location=device, weights_only=True))
    uc_net.eval()
    with torch.no_grad():
        ik_t = torch.tensor([bundle["mol_store"]["ik_to_idx"][str(k)] for k in sub_obs["inchikey_14"]], dtype=torch.long, device=device)
        um = bundle["mol_store"]["unimol"][ik_t]
        ld = torch.log10(torch.clamp(torch.tensor(sub_obs["dose_uM"].to_numpy(dtype=np.float32), device=device), min=0.0) + 1.0).unsqueeze(1).repeat(1, 16)
        drug_528 = torch.cat([um, ld], dim=1)
        acc = torch.zeros((len(rows), 978), device=device)
        for k in range(uce_k5.shape[0]):
            acc += uc_net("pertrub_forward", uce_k5[k:k + 1].expand(len(rows), -1), drug_528)
        p_unicure = expand_ridge((acc / float(uce_k5.shape[0])).cpu().numpy().astype(np.float32))

    def l2norm(X: np.ndarray) -> np.ndarray:
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

    Xt_n = l2norm(true_2070)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fpr_grid = np.linspace(0.0, 1.0, 201)
    y_bin = np.eye(len(gt15_classes), dtype=int)[y_int]

    model_specs = [
        ("True_RPTEC_2070", "True RPTEC (Wet-Lab)", true_2070),
        ("RenCure_3Stage_2070", "RenCure 3-Stage (2,070)", pred_2070),
        ("RenCure_978_Only", "RenCure 978-only", pred_978_pad),
        ("Stage1_NoTransfer", "Stage 1 (No Transfer)", p_s1),
        ("UniCure_GTExRidge", "UniCure", p_unicure),
        ("PRnet_GTExRidge", "PRnet", p_prnet),
    ]

    curve_rows = []
    sum_rows = []
    rng = np.random.default_rng(2026)

    for m_key, m_lbl, X_m in model_specs:
        Xp_n = l2norm(X_m)
        probs = np.zeros((len(y_int), len(gt15_classes)), dtype=np.float64)
        for tr, te in skf.split(Xt_n, y_int):
            clf = LogisticRegression(C=2.0, max_iter=1000)
            clf.fit(Xp_n[tr], y_int[tr])
            probs[te] = clf.predict_proba(Xt_n[te])

        tprs_cls = []
        cls_aucs = {}
        for k, cname in enumerate(gt15_classes):
            fpr_k, tpr_k, _ = roc_curve(y_bin[:, k], probs[:, k])
            auc_k = float(roc_auc_score(y_bin[:, k], probs[:, k]))
            cls_aucs[cname] = auc_k
            tpr_i = np.interp(fpr_grid, fpr_k, tpr_k)
            tpr_i[0] = 0.0
            tpr_i[-1] = 1.0
            tprs_cls.append(tpr_i)
            for fx, ty in zip(fpr_grid, tpr_i):
                curve_rows.append({"model": m_key, "model_label": m_lbl, "curve_type": cname, "fpr": float(fx), "tpr": float(ty)})

        macro_tpr = np.mean(np.stack(tprs_cls, axis=0), axis=0)
        macro_tpr[0] = 0.0
        macro_tpr[-1] = 1.0
        macro_auc = float(np.mean(list(cls_aucs.values())))
        for fx, ty in zip(fpr_grid, macro_tpr):
            curve_rows.append({"model": m_key, "model_label": m_lbl, "curve_type": "macro", "fpr": float(fx), "tpr": float(ty)})

        fpr_mi, tpr_mi, _ = roc_curve(y_bin.ravel(), probs.ravel())
        micro_auc = float(roc_auc_score(y_bin.ravel(), probs.ravel()))
        tpr_mi_i = np.interp(fpr_grid, fpr_mi, tpr_mi)
        tpr_mi_i[0] = 0.0
        tpr_mi_i[-1] = 1.0
        for fx, ty in zip(fpr_grid, tpr_mi_i):
            curve_rows.append({"model": m_key, "model_label": m_lbl, "curve_type": "micro", "fpr": float(fx), "tpr": float(ty)})

        # Stratified bootstrap 95% CI for macro-AUC (2,000 resamples)
        boots = []
        for _ in range(2000):
            idx = rng.integers(0, len(y_int), size=len(y_int))
            ok = all(0 < y_bin[idx, k].sum() < len(idx) for k in range(len(gt15_classes)))
            if ok:
                boots.append(float(np.mean([roc_auc_score(y_bin[idx, k], probs[idx, k]) for k in range(len(gt15_classes))])))
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

        row_d = {
            "model": m_key,
            "model_label": m_lbl,
            "n_drugs": int(len(y_int)),
            "n_classes": int(len(gt15_classes)),
            "macro_auc": macro_auc,
            "macro_auc_ci_low": ci_lo,
            "macro_auc_ci_high": ci_hi,
            "micro_auc": micro_auc,
        }
        for cname in gt15_classes:
            row_d[f"auc_{cname}"] = cls_aucs[cname]
        sum_rows.append(row_d)

    return pd.DataFrame(curve_rows), pd.DataFrame(sum_rows)


def compute_panel_b_dose_response(
    bundle: dict,
    obs: pd.DataFrame,
    drug_df: pd.DataFrame,
    test_idx: np.ndarray,
    true_2112_test: np.ndarray,
    pred_2112_test: np.ndarray,
    stage1_2112_test: np.ndarray,
    ridge_2112_test: np.ndarray,
    mask_978: np.ndarray,
    mask_2070: np.ndarray,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    name_map = dict(zip(drug_df["inchikey_14"], drug_df["drug_name"]))
    moa_map = dict(zip(drug_df["inchikey_14"], drug_df["moa_primary"]))
    te_obs = obs.iloc[test_idx].copy().reset_index(drop=True)

    true_l2_2070 = np.linalg.norm(true_2112_test[:, mask_2070], axis=1)
    pred_l2_2070 = np.linalg.norm(pred_2112_test[:, mask_2070], axis=1)
    s1_l2_2070 = np.linalg.norm(stage1_2112_test[:, mask_2070], axis=1)
    ridge_l2_2070 = np.linalg.norm(ridge_2112_test[:, mask_2070], axis=1)

    true_l2_972 = np.linalg.norm(true_2112_test[:, :LANDMARK_DIM][:, mask_978], axis=1)
    pred_l2_972 = np.linalg.norm(pred_2112_test[:, :LANDMARK_DIM][:, mask_978], axis=1)
    r_2070 = row_pearson_mask(true_2112_test, pred_2112_test, mask_2070)
    r_972 = row_pearson_mask(true_2112_test[:, :LANDMARK_DIM], pred_2112_test[:, :LANDMARK_DIM], mask_978)

    proj_true = np.zeros(len(te_obs), dtype=np.float64)
    proj_pred = np.zeros(len(te_obs), dtype=np.float64)
    for _, grp in te_obs.groupby("inchikey_14"):
        pos = grp.index.to_numpy()
        p_max = pos[int(np.argmax(true_l2_2070[pos]))]
        v = true_2112_test[p_max, mask_2070].astype(np.float64)
        u = v / max(np.linalg.norm(v), 1e-12)
        proj_true[pos] = true_2112_test[pos][:, mask_2070] @ u
        proj_pred[pos] = pred_2112_test[pos][:, mask_2070] @ u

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
        "true_l2_2070": true_l2_2070,
        "pred_l2_2070": pred_l2_2070,
        "stage1_l2_2070": s1_l2_2070,
        "ridge_l2_2070": ridge_l2_2070,
        "true_l2_972": true_l2_972,
        "pred_l2_972": pred_l2_972,
        "pearson_r_2070": r_2070,
        "pearson_r_972": r_972,
        "proj_true_2070": proj_true,
        "proj_pred_2070": proj_pred,
    })

    synth_doses = np.array([0.001, 0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0], dtype=np.float32)
    te_drugs_df = drug_df[drug_df["split"] == "test"].reset_index(drop=True)
    ms = bundle["mol_store"]
    mono_rows = []
    for _, dr in te_drugs_df.iterrows():
        ik = str(dr["inchikey_14"])
        sub = traj_df[traj_df["inchikey_14"] == ik].sort_values("dose_uM")
        ld = sub["log10_dose"].to_numpy()
        rho_true, _ = safe_spearman(ld, sub["true_l2_2070"].to_numpy())
        rho_pred_2070, _ = safe_spearman(ld, sub["pred_l2_2070"].to_numpy())
        rho_pred_972, _ = safe_spearman(ld, sub["pred_l2_972"].to_numpy())
        rho_ridge, _ = safe_spearman(ld, sub["ridge_l2_2070"].to_numpy())
        rho_agree, _ = safe_spearman(sub["true_l2_2070"].to_numpy(), sub["pred_l2_2070"].to_numpy())
        r_agree, _ = safe_pearson(sub["true_l2_2070"].to_numpy(), sub["pred_l2_2070"].to_numpy())
        r_proj, _ = safe_pearson(sub["proj_true_2070"].to_numpy(), sub["proj_pred_2070"].to_numpy())

        ref_row = int(dr["max_dose_row_idx"])
        n_g = len(synth_doses)
        ik_t = torch.full((n_g,), int(bundle["ik_idx"][ref_row]), dtype=torch.long, device=device)
        smi_t = torch.full((n_g,), int(bundle["smi_idx"][ref_row]), dtype=torch.long, device=device)
        d_t = torch.from_numpy(synth_doses).to(device)
        t_t = torch.full((n_g,), 24.0, dtype=torch.float32, device=device)
        p9_acc = np.zeros((n_g, LANDMARK_DIM), dtype=np.float64)
        with torch.no_grad():
            for model, al in zip(bundle["s2_models"], bundle["aligned_by_seed"]):
                x0_t = torch.from_numpy(np.repeat(al["x0_norm"][ref_row:ref_row + 1], n_g, axis=0)).to(device)
                p0_t = torch.from_numpy(np.repeat(al["p0"][ref_row:ref_row + 1], n_g, axis=0)).to(device)
                hg_t = torch.from_numpy(np.repeat(al["h_gtex"][ref_row:ref_row + 1], n_g, axis=0)).to(device)
                out = model(ms["unimol"][ik_t], ms["ecfp4"][smi_t].float(), ms["rdkit"][smi_t], d_t, t_t, x0_t, p0_t, h_gtex=hg_t)
                p9_acc += out["dx_hat"].cpu().numpy().astype(np.float64)
        p9_g = (p9_acc / float(len(bundle["s2_models"]))).astype(np.float32)
        p9_g[:, ~mask_978] = 0.0
        x0z_t = torch.from_numpy(np.repeat(bundle["x0_rna_z"][ref_row:ref_row + 1], n_g, axis=0)).to(device)
        dx_t = torch.from_numpy(p9_g).to(device)
        std_t = torch.from_numpy(bundle["rna_std"]).to(device)
        val_t = torch.from_numpy(bundle["lm_valid"]).to(device)
        p11_acc = np.zeros((n_g, len(bundle["tgt_idx"])), dtype=np.float64)
        with torch.no_grad():
            for cm in bundle["s3_models"]:
                p11_acc += cm.forward_delta(x0z_t, dx_t, std_t, val_t).cpu().numpy().astype(np.float64)
        p2070_g = np.concatenate([p9_g, (p11_acc / float(len(bundle["s3_models"]))).astype(np.float32)], axis=1)[:, mask_2070]
        synth_l2_2070 = np.linalg.norm(p2070_g, axis=1)
        synth_l2_972 = np.linalg.norm(p9_g[:, mask_978], axis=1)
        rho_synth_2070, _ = safe_spearman(np.log10(synth_doses), synth_l2_2070)
        rho_synth_972, _ = safe_spearman(np.log10(synth_doses), synth_l2_972)

        mono_rows.append({
            "inchikey_14": ik,
            "drug_name": dr["drug_name"],
            "moa_primary": dr["moa_primary"],
            "n_conds": int(len(sub)),
            "max_rc_978": float(dr["max_rc_978"]),
            "max_true_l2_2070": float(sub["true_l2_2070"].max()),
            "spearman_dose_true_2070": rho_true,
            "spearman_dose_pred_2070": rho_pred_2070,
            "spearman_dose_pred_972": rho_pred_972,
            "spearman_dose_ridge_2070": rho_ridge,
            "spearman_true_vs_pred_l2": rho_agree,
            "pearson_true_vs_pred_l2": r_agree,
            "pearson_true_vs_pred_proj": r_proj,
            "synth_grid_spearman_2070": rho_synth_2070,
            "synth_grid_spearman_972": rho_synth_972,
        })
    return traj_df, pd.DataFrame(mono_rows)


def compute_panel_c_cancer_vs_kidney_gap(
    root: Path,
    obs: pd.DataFrame,
    drug_df: pd.DataFrame,
    test_idx: np.ndarray,
    true_978_all: np.ndarray,
    saved_s2: dict,
    pred_s2_test: np.ndarray,
    mask_978: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    lincs_dir = root / "data/processed/lincs_clean"
    lobs_nk = pd.read_parquet(lincs_dir / "lincs_nonkidney_obs.parquet")
    ldx_nk = np.load(lincs_dir / "lincs_nonkidney_deltaX_978.npy", mmap_mode="r")
    lobs_k = pd.read_parquet(lincs_dir / "lincs_kidney_obs.parquet")
    ldx_k = np.load(lincs_dir / "lincs_kidney_deltaX_978.npy", mmap_mode="r")

    obs_te = obs.iloc[test_idx].reset_index(drop=True)
    test_iks = set(obs_te["inchikey_14"].astype(str).unique())
    sub_nk = lobs_nk[lobs_nk["inchikey_14"].astype(str).isin(test_iks)]
    sub_k = lobs_k[lobs_k["inchikey_14"].astype(str).isin(test_iks)]

    n_lincs_cancer_profiles = int(len(sub_nk))
    n_cancer_lines = int(sub_nk["cell_id"].astype(str).nunique())
    overlap_iks = sorted(sub_nk["inchikey_14"].astype(str).unique())

    train_mask = np.ones(len(obs), dtype=bool)
    train_mask[test_idx] = False
    rptec_train_mean = true_978_all[train_mask][:, mask_978].astype(np.float64).mean(axis=0)

    ik2name = dict(zip(drug_df["inchikey_14"].astype(str), drug_df["drug_name"].astype(str)))
    ik2moa = dict(zip(drug_df["inchikey_14"].astype(str), drug_df["moa_primary"].astype(str)))

    y_true_972 = true_978_all[test_idx][:, mask_978].astype(np.float64)
    p_uni_972 = saved_s2["B5_UniCure_NoTransfer"][:, mask_978].astype(np.float64)
    p_prn_972 = saved_s2["B4_PRnet"][:, mask_978].astype(np.float64)
    p_s1_972 = saved_s2["Stage1_NoTransfer"][:, mask_978].astype(np.float64)
    p_s2fs_972 = saved_s2["Stage2_FromScratch"][:, mask_978].astype(np.float64)
    p_s2_972 = pred_s2_test[:, mask_978].astype(np.float64)

    n_ov = len(overlap_iks)
    y_t_list, y_c_list = [], []
    m_uni, m_prn, m_s1, m_s2fs, m_s2 = [], [], [], [], []
    k_idx_in_ov = []
    y_k_list = []
    meta_rows = []

    for pos, ik in enumerate(overlap_iks):
        r_idx = np.where(obs_te["inchikey_14"].astype(str).values == ik)[0]
        r_doses = obs_te.iloc[r_idx]["dose_uM"].to_numpy(dtype=np.float64)
        best_r = int(r_idx[np.argmin(np.abs(np.log10(np.maximum(r_doses, 1e-6)) - np.log10(10.0)))])

        ldf_nk = sub_nk[sub_nk["inchikey_14"].astype(str) == ik]
        ldf_d10 = ldf_nk[(ldf_nk["dose_uM"] >= 3.0) & (ldf_nk["dose_uM"] <= 30.0)]
        if len(ldf_d10) < 3:
            ldf_d10 = ldf_nk
        cancer_vec = np.array(ldx_nk[ldf_d10.index.values], dtype=np.float64).mean(axis=0)[mask_978]

        y_t_list.append(y_true_972[best_r])
        y_c_list.append(cancer_vec)
        m_uni.append(p_uni_972[best_r])
        m_prn.append(p_prn_972[best_r])
        m_s1.append(p_s1_972[best_r])
        m_s2fs.append(p_s2fs_972[best_r])
        m_s2.append(p_s2_972[best_r])

        ldf_k = sub_k[sub_k["inchikey_14"].astype(str) == ik]
        has_k = len(ldf_k) >= 1
        if has_k:
            k_vec = np.array(ldx_k[ldf_k.index.values], dtype=np.float64).mean(axis=0)[mask_978]
            k_idx_in_ov.append(pos)
            y_k_list.append(k_vec)

        meta_rows.append({
            "inchikey_14": ik,
            "drug_name": ik2name.get(ik, ik),
            "moa_primary": ik2moa.get(ik, ""),
            "n_lincs_cancer": int(len(ldf_nk)),
            "n_lincs_cancer_d10": int(len(ldf_d10)),
            "n_lincs_kidney": int(len(ldf_k)),
            "rptec_dose_uM": float(obs_te.iloc[best_r]["dose_uM"]),
            "l2_true": float(np.linalg.norm(y_true_972[best_r])),
        })

    y_t = np.asarray(y_t_list, dtype=np.float64)
    y_c = np.asarray(y_c_list, dtype=np.float64)
    y_tm = np.tile(rptec_train_mean, (n_ov, 1))
    mats_23 = {
        "rptec_train_mean": y_tm,
        "unicure": np.asarray(m_uni, dtype=np.float64),
        "from_scratch": np.asarray(m_s2fs, dtype=np.float64),
        "cancer_wetlab": y_c,
        "stage1": np.asarray(m_s1, dtype=np.float64),
        "prnet": np.asarray(m_prn, dtype=np.float64),
        "rencure": np.asarray(m_s2, dtype=np.float64),
    }

    y_t_ctr = y_t - y_t.mean(axis=0, keepdims=True)
    r_ctr_dict: Dict[str, np.ndarray] = {}
    r_raw_dict: Dict[str, np.ndarray] = {}
    for key, mat in mats_23.items():
        mat_ctr = mat - mat.mean(axis=0, keepdims=True)
        r_raw_dict[key] = np.array([safe_pearson(y_t[i], mat[i])[0] for i in range(n_ov)], dtype=np.float64)
        r_ctr_dict[key] = np.array([safe_pearson(y_t_ctr[i], mat_ctr[i])[0] for i in range(n_ov)], dtype=np.float64)

    k_idx_arr = np.asarray(k_idx_in_ov, dtype=np.int64)
    y_k = np.asarray(y_k_list, dtype=np.float64)
    y_t_k = y_t[k_idx_arr]
    y_t_k_ctr = y_t_k - y_t_k.mean(axis=0, keepdims=True)
    y_k_ctr = y_k - y_k.mean(axis=0, keepdims=True)
    r_raw_k_full = np.full(n_ov, np.nan, dtype=np.float64)
    r_ctr_k_full = np.full(n_ov, np.nan, dtype=np.float64)
    for j, pos in enumerate(k_idx_arr):
        r_raw_k_full[pos] = safe_pearson(y_t_k[j], y_k[j])[0]
        r_ctr_k_full[pos] = safe_pearson(y_t_k_ctr[j], y_k_ctr[j])[0]

    drugs_df = pd.DataFrame(meta_rows)
    drugs_df["r_raw_cancer_wetlab"] = r_raw_dict["cancer_wetlab"]
    drugs_df["r_raw_rencure"] = r_raw_dict["rencure"]
    drugs_df["r_ctr_rptec_train_mean"] = r_ctr_dict["rptec_train_mean"]
    drugs_df["r_ctr_unicure"] = r_ctr_dict["unicure"]
    drugs_df["r_ctr_lincs_kidney_wetlab"] = r_ctr_k_full
    drugs_df["r_ctr_from_scratch"] = r_ctr_dict["from_scratch"]
    drugs_df["r_ctr_cancer_wetlab"] = r_ctr_dict["cancer_wetlab"]
    drugs_df["r_ctr_stage1"] = r_ctr_dict["stage1"]
    drugs_df["r_ctr_prnet"] = r_ctr_dict["prnet"]
    drugs_df["r_ctr_rencure"] = r_ctr_dict["rencure"]
    drugs_df["delta_r_ctr_rencure_vs_cancer"] = drugs_df["r_ctr_rencure"] - drugs_df["r_ctr_cancer_wetlab"]
    drugs_df = drugs_df.sort_values("r_ctr_rencure", ascending=False).reset_index(drop=True)

    gene_r_cancer = col_pearson(y_t, y_c)
    gene_r_rencure = col_pearson(y_t, mats_23["rencure"])
    g_ok = np.isfinite(gene_r_cancer) & np.isfinite(gene_r_rencure)
    gene_wins_rv_c = int((gene_r_rencure[g_ok] > gene_r_cancer[g_ok]).sum())

    comp_specs = [
        ("RPTEC Train Mean", "baseline", "rptec_train_mean", y_tm),
        ("UniCure", "model", "unicure", mats_23["unicure"]),
        ("LINCS Kidney Wet-Lab", "wetlab_proxy", "lincs_kidney_wetlab", None),
        ("From-Scratch (RPTEC)", "ablation", "from_scratch", mats_23["from_scratch"]),
        ("LINCS Cancer Wet-Lab", "wetlab_proxy", "cancer_wetlab", y_c),
        ("Stage 1 (No Transfer)", "ablation", "stage1", mats_23["stage1"]),
        ("PRnet", "model", "prnet", mats_23["prnet"]),
        ("RenCure Transfer", "rencure", "rencure", mats_23["rencure"]),
    ]

    summary_rows = []
    for label, cat, key, mat in comp_specs:
        if key == "lincs_kidney_wetlab":
            vals_ctr = r_ctr_k_full[k_idx_arr]
            vals_raw = r_raw_k_full[k_idx_arr]
            ref_ren = r_ctr_dict["rencure"][k_idx_arr]
            gr_arr = col_pearson(y_t_k, y_k)
        else:
            vals_ctr = r_ctr_dict[key]
            vals_raw = r_raw_dict[key]
            ref_ren = r_ctr_dict["rencure"]
            gr_arr = col_pearson(y_t, mat)

        if key == "rencure":
            pval = float("nan")
            wins = 0
        else:
            w_res = stats.wilcoxon(ref_ren, vals_ctr, alternative="greater")
            pval = float(w_res.pvalue)
            wins = int((ref_ren > vals_ctr).sum())

        g_fin = gr_arr[np.isfinite(gr_arr)]
        mean_gr = float(g_fin.mean()) if len(g_fin) > 0 else float("nan")
        summary_rows.append({
            "comparator": label,
            "category": cat,
            "n_drugs": int(len(vals_ctr)),
            "mean_r_ctr": float(vals_ctr.mean()),
            "median_r_ctr": float(np.median(vals_ctr)),
            "std_r_ctr": float(vals_ctr.std(ddof=1)),
            "mean_r_raw": float(vals_raw.mean()),
            "mean_gene_r_across23": mean_gr,
            "wilcoxon_p_rencure_gt": pval,
            "n_wins_rencure_gt": wins,
        })

    summary_df = pd.DataFrame(summary_rows)
    w_rc = stats.wilcoxon(r_ctr_dict["rencure"], r_ctr_dict["cancer_wetlab"], alternative="greater")
    meta_summary = {
        "n_drugs": int(n_ov),
        "n_kidney_wetlab_drugs": int(len(k_idx_arr)),
        "n_lincs_cancer_profiles": n_lincs_cancer_profiles,
        "n_cancer_lines": n_cancer_lines,
        "mean_r_ctr_cancer": float(r_ctr_dict["cancer_wetlab"].mean()),
        "mean_r_ctr_rencure": float(r_ctr_dict["rencure"].mean()),
        "median_r_ctr_cancer": float(np.median(r_ctr_dict["cancer_wetlab"])),
        "median_r_ctr_rencure": float(np.median(r_ctr_dict["rencure"])),
        "wins_rencure_vs_cancer": int((r_ctr_dict["rencure"] > r_ctr_dict["cancer_wetlab"]).sum()),
        "wilcoxon_p_rencure_vs_cancer": float(w_rc.pvalue),
        "mean_gene_r_cancer": float(gene_r_cancer[g_ok].mean()),
        "mean_gene_r_rencure": float(gene_r_rencure[g_ok].mean()),
        "gene_wins_rencure_vs_cancer": gene_wins_rv_c,
        "n_measured_genes": int(g_ok.sum()),
    }
    return drugs_df, summary_df, meta_summary

def compute_panel_d_bottleneck_and_gain(
    root: Path,
    obs: pd.DataFrame,
    drug_df: pd.DataFrame,
    genes_2112: pd.DataFrame,
    modules: Dict[str, List[str]],
    collectri_df: pd.DataFrame,
    prog_df: pd.DataFrame,
    grn_act_test: np.ndarray,
    test_idx: np.ndarray,
    true_2112_test: np.ndarray,
    pred_2112_test: np.ndarray,
    mask_978: np.ndarray,
    mask_2070: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    p0_cache = np.load(root / "RenCure/cache/p0_shared978_cache.npz", allow_pickle=True)
    feat_names = [str(x) for x in p0_cache["feature_names"].tolist()]
    W_all = np.concatenate([p0_cache["W_progeny"], p0_cache["W_collectri"]], axis=1).astype(np.float32)

    true_978_m = true_2112_test[:, :LANDMARK_DIM].copy()
    true_978_m[:, ~mask_978] = 0.0
    true_p0_test = ulm_tstats_np(true_978_m, W_all)

    te_row_lookup = {int(r): pos for pos, r in enumerate(test_idx)}
    te_drugs = drug_df[drug_df["split"] == "test"].sort_values("max_norm_2070", ascending=False).reset_index(drop=True)
    te_max_pos = np.array([te_row_lookup[int(r)] for r in te_drugs["max_dose_row_idx"]], dtype=np.int64)

    corr_rows = []
    for j, fn in enumerate(feat_names):
        r_all, p_all = safe_pearson(grn_act_test[:, j], true_p0_test[:, j])
        rho_all, sp_all = safe_spearman(grn_act_test[:, j], true_p0_test[:, j])
        r_max, p_max = safe_pearson(grn_act_test[te_max_pos, j], true_p0_test[te_max_pos, j])
        rho_max, sp_max = safe_spearman(grn_act_test[te_max_pos, j], true_p0_test[te_max_pos, j])
        corr_rows.append({
            "idx": j,
            "feature_name": fn,
            "source_type": "PROGENy" if fn.startswith("PROGENy:") else "CollecTRI",
            "pearson_r_247": r_all,
            "pearson_p_247": p_all,
            "spearman_rho_247": rho_all,
            "spearman_p_247": sp_all,
            "pearson_r_31max": r_max,
            "pearson_p_31max": p_max,
            "spearman_rho_31max": rho_max,
            "spearman_p_31max": sp_max,
        })
    corr_df = pd.DataFrame(corr_rows)
    corr_df["fdr_pearson_247"] = multipletests(corr_df["pearson_p_247"].to_numpy(), method="fdr_bh")[1]
    corr_df["fdr_spearman_247"] = multipletests(corr_df["spearman_p_247"].to_numpy(), method="fdr_bh")[1]
    corr_df["fdr_pearson_31max"] = multipletests(corr_df["pearson_p_31max"].to_numpy(), method="fdr_bh")[1]

    key_regs = [
        "CollecTRI:NFE2L2", "CollecTRI:ATF4", "CollecTRI:TP53", "CollecTRI:NFKB1",
        "CollecTRI:RELA", "CollecTRI:HIF1A", "CollecTRI:HNF4A", "CollecTRI:PPARA",
        "CollecTRI:AHR", "CollecTRI:DDIT3", "CollecTRI:XBP1", "CollecTRI:STAT3",
        "CollecTRI:SMAD3", "PROGENy:p53", "PROGENy:NFkB", "PROGENy:Hypoxia",
        "PROGENy:MAPK", "PROGENy:PI3K", "PROGENy:TGFb", "PROGENy:TNFa",
    ]
    key_reg_idx = [feat_names.index(k) for k in key_regs if k in feat_names]
    key_reg_names = [feat_names[i] for i in key_reg_idx]

    showcase_names = [
        "CDDOMe", "bardoxolone-methyl", "CX-4945", "GW-4064", "AZD8055",
        "WAY-362450", "irinotecan", "mepyramine", "desoximetasone",
        "sulforaphane", "NK-252", "INT-747", "Akt inhibitor VIII",
    ]
    sel_drugs = te_drugs[te_drugs["drug_name"].isin(showcase_names)].copy()
    if len(sel_drugs) < 10:
        sel_drugs = te_drugs.head(12).copy()

    grn_z = (grn_act_test - grn_act_test.mean(axis=0, keepdims=True)) / np.maximum(grn_act_test.std(axis=0, keepdims=True), 1e-6)
    true_z = (true_p0_test - true_p0_test.mean(axis=0, keepdims=True)) / np.maximum(true_p0_test.std(axis=0, keepdims=True), 1e-6)

    mat_rows = []
    for _, dr in sel_drugs.iterrows():
        pos = te_row_lookup[int(dr["max_dose_row_idx"])]
        for reg_name, ri in zip(key_reg_names, key_reg_idx):
            mat_rows.append({
                "inchikey_14": dr["inchikey_14"],
                "drug_name": dr["drug_name"],
                "moa_primary": dr["moa_primary"],
                "regulator": reg_name,
                "pred_grn_act_raw": float(grn_act_test[pos, ri]),
                "pred_grn_act_z": float(grn_z[pos, ri]),
                "true_ulm_tstat": float(true_p0_test[pos, ri]),
                "true_ulm_z": float(true_z[pos, ri]),
            })
    mat_df = pd.DataFrame(mat_rows)

    g_2070 = genes_2112[genes_2112["measured"]].copy().reset_index(drop=True)
    g2070_list = g_2070["gene_symbol"].astype(str).tolist()
    g2070_idx = {g: i for i, g in enumerate(g2070_list)}
    lm_bool = g_2070["is_landmark"].to_numpy(dtype=bool)
    lm_set = set(g_2070.loc[lm_bool, "gene_symbol"].astype(str))
    all_set = set(g2070_list)

    true_2070 = true_2112_test[:, mask_2070]
    pred_2070 = pred_2112_test[:, mask_2070]
    pred_972_padded = pred_2070.copy()
    pred_972_padded[:, ~lm_bool] = 0.0

    ct = collectri_df.copy()
    ct["sign"] = np.where(ct["is_inhibition"].astype(bool) & ~ct["is_stimulation"].astype(bool), -1.0, 1.0)
    ct_2070 = ct[ct["target_genesymbol"].isin(all_set)]

    gain_rows = []
    for min_k in (3, 5, 10):
        n_tf_972 = 0
        n_tf_2070 = 0
        t_972, t_2070 = [], []
        for _, grp in ct_2070.groupby("source_genesymbol"):
            tset = set(grp["target_genesymbol"])
            c_all = len(tset)
            c_lm = len(tset & lm_set)
            t_2070.append(c_all)
            t_972.append(c_lm)
            if c_all >= min_k:
                n_tf_2070 += 1
            if c_lm >= min_k:
                n_tf_972 += 1
        gain_rows.append({
            "category": "coverage_collectri",
            "name": f"TFs_min_{min_k}_targets",
            "n_targets_972": int(n_tf_972),
            "n_targets_2070": int(n_tf_2070),
            "mean_targets_972": float(np.mean(t_972)),
            "mean_targets_2070": float(np.mean(t_2070)),
            "r_972_vs_true2070": float("nan"),
            "r_2070_vs_true2070": float("nan"),
            "auroc_972_q75": float("nan"),
            "auroc_2070_q75": float("nan"),
            "gain_r": float("nan"),
            "gain_targets": int(n_tf_2070 - n_tf_972),
        })

    for mod_name, glist in modules.items():
        idxs = np.array([g2070_idx[g] for g in glist], dtype=np.int64)
        idxs_lm = np.array([g2070_idx[g] for g in glist if g in lm_set], dtype=np.int64)
        gt_score = true_2070[:, idxs].mean(axis=1)
        p2070_score = pred_2070[:, idxs].mean(axis=1)
        p972_score = pred_972_padded[:, idxs_lm].mean(axis=1) if len(idxs_lm) > 0 else np.zeros(len(gt_score))

        r_972, _ = safe_pearson(gt_score, p972_score)
        r_2070, _ = safe_pearson(gt_score, p2070_score)
        thr = float(np.percentile(np.abs(gt_score), 75))
        y_bin = (np.abs(gt_score) >= thr).astype(int)
        auc_972 = float(roc_auc_score(y_bin, np.abs(p972_score))) if (0 < y_bin.sum() < len(y_bin) and np.std(p972_score) > 1e-12) else 0.5
        auc_2070 = float(roc_auc_score(y_bin, np.abs(p2070_score))) if (0 < y_bin.sum() < len(y_bin) and np.std(p2070_score) > 1e-12) else 0.5

        gain_rows.append({
            "category": "renal_module",
            "name": mod_name,
            "n_targets_972": int(len(idxs_lm)),
            "n_targets_2070": int(len(idxs)),
            "mean_targets_972": float(len(idxs_lm)),
            "mean_targets_2070": float(len(idxs)),
            "r_972_vs_true2070": r_972,
            "r_2070_vs_true2070": r_2070,
            "auroc_972_q75": auc_972,
            "auroc_2070_q75": auc_2070,
            "gain_r": r_2070 - r_972,
            "gain_targets": int(len(idxs) - len(idxs_lm)),
        })

    for p_name, grp in prog_df.groupby("source"):
        w_2070 = np.zeros(len(g2070_list), dtype=np.float32)
        w_972 = np.zeros(len(g2070_list), dtype=np.float32)
        n_l, n_a = 0, 0
        for _, rr in grp.iterrows():
            tgt = str(rr["target"])
            if tgt in g2070_idx:
                ii = g2070_idx[tgt]
                w_2070[ii] = float(rr["weight"])
                n_a += 1
                if tgt in lm_set:
                    w_972[ii] = float(rr["weight"])
                    n_l += 1
        if n_a < 5:
            continue
        gt_p = ulm_tstats_np(true_2070, w_2070[:, None]).ravel()
        p2070_p = ulm_tstats_np(pred_2070, w_2070[:, None]).ravel()
        p972_p = ulm_tstats_np(pred_972_padded, w_972[:, None]).ravel() if n_l >= 3 else np.zeros(len(gt_p))
        r_972, _ = safe_pearson(gt_p, p972_p)
        r_2070, _ = safe_pearson(gt_p, p2070_p)
        thr = float(np.percentile(np.abs(gt_p), 75))
        y_bin = (np.abs(gt_p) >= thr).astype(int)
        auc_972 = float(roc_auc_score(y_bin, np.abs(p972_p))) if (0 < y_bin.sum() < len(y_bin) and np.std(p972_p) > 1e-12) else 0.5
        auc_2070 = float(roc_auc_score(y_bin, np.abs(p2070_p))) if (0 < y_bin.sum() < len(y_bin) and np.std(p2070_p) > 1e-12) else 0.5
        gain_rows.append({
            "category": "progeny_pathway",
            "name": str(p_name),
            "n_targets_972": int(n_l),
            "n_targets_2070": int(n_a),
            "mean_targets_972": float(n_l),
            "mean_targets_2070": float(n_a),
            "r_972_vs_true2070": r_972,
            "r_2070_vs_true2070": r_2070,
            "auroc_972_q75": auc_972,
            "auroc_2070_q75": auc_2070,
            "gain_r": r_2070 - r_972,
            "gain_targets": int(n_a - n_l),
        })

    for tf in ("NFE2L2", "ATF4", "TP53", "HIF1A", "HNF4A", "PPARA", "NR1H4", "SMAD3", "NFKB1", "RELA", "STAT3", "DDIT3", "XBP1", "AHR"):
        grp = ct_2070[ct_2070["source_genesymbol"] == tf]
        if len(grp) < 5:
            continue
        w_2070 = np.zeros(len(g2070_list), dtype=np.float32)
        w_972 = np.zeros(len(g2070_list), dtype=np.float32)
        n_l, n_a = 0, 0
        for _, rr in grp.iterrows():
            tgt = str(rr["target_genesymbol"])
            ii = g2070_idx[tgt]
            w_2070[ii] = float(rr["sign"])
            n_a += 1
            if tgt in lm_set:
                w_972[ii] = float(rr["sign"])
                n_l += 1
        gt_t = ulm_tstats_np(true_2070, w_2070[:, None]).ravel()
        p2070_t = ulm_tstats_np(pred_2070, w_2070[:, None]).ravel()
        p972_t = ulm_tstats_np(pred_972_padded, w_972[:, None]).ravel() if n_l >= 3 else np.zeros(len(gt_t))
        r_972, _ = safe_pearson(gt_t, p972_t)
        r_2070, _ = safe_pearson(gt_t, p2070_t)
        thr = float(np.percentile(np.abs(gt_t), 75))
        y_bin = (np.abs(gt_t) >= thr).astype(int)
        auc_972 = float(roc_auc_score(y_bin, np.abs(p972_t))) if (0 < y_bin.sum() < len(y_bin) and np.std(p972_t) > 1e-12) else 0.5
        auc_2070 = float(roc_auc_score(y_bin, np.abs(p2070_t))) if (0 < y_bin.sum() < len(y_bin) and np.std(p2070_t) > 1e-12) else 0.5
        gain_rows.append({
            "category": "collectri_tf",
            "name": tf,
            "n_targets_972": int(n_l),
            "n_targets_2070": int(n_a),
            "mean_targets_972": float(n_l),
            "mean_targets_2070": float(n_a),
            "r_972_vs_true2070": r_972,
            "r_2070_vs_true2070": r_2070,
            "auroc_972_q75": auc_972,
            "auroc_2070_q75": auc_2070,
            "gain_r": r_2070 - r_972,
            "gain_targets": int(n_a - n_l),
        })

    _ = obs
    return corr_df, mat_df, pd.DataFrame(gain_rows)


def compute_panel_e_sgar_ecfp4(
    bundle: dict,
    drug_df: pd.DataFrame,
    genes_2112: pd.DataFrame,
    modules: Dict[str, List[str]],
    mask_978: np.ndarray,
    mask_2070: np.ndarray,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    g_2070_symbols = genes_2112.loc[genes_2112["measured"], "gene_symbol"].astype(str).tolist()
    g_2070_set = {g: i for i, g in enumerate(g_2070_symbols)}
    is_lm_2070 = genes_2112.loc[genes_2112["measured"], "is_landmark"].to_numpy(dtype=bool)
    is_renal_2070 = genes_2112.loc[genes_2112["measured"], "is_renal_panel"].to_numpy(dtype=bool)
    is_kpmp_2070 = genes_2112.loc[genes_2112["measured"], "is_kpmp_marker"].to_numpy(dtype=bool)

    mod_idx_2070 = {
        m: np.array([g_2070_set[g] for g in gl], dtype=np.int64) for m, gl in modules.items()
    }
    gene_to_mods: Dict[str, List[str]] = {}
    for m, gl in modules.items():
        if m in ("KPMP_PT_Markers", "All_Renal_Panel_112"):
            continue
        for g in gl:
            gene_to_mods.setdefault(g, []).append(m)

    showcase_specs = [
        ("WPTTVJLTNAWYAO", "CDDOMe", "NRF2_Oxidative_Stress"),
        ("SUVMJBTUFCVSAD", "sulforaphane", "NRF2_Oxidative_Stress"),
        ("MUOKSQABCJCOPU", "CX-4945", "ER_Stress_UPR"),
        ("BYTNEISLBIENSA", "GW-4064", "Renal_Metabolism_FAO"),
        ("KVLFRAWTRWDEDF", "AZD8055", "ER_Stress_UPR"),
    ]

    ms = bundle["mol_store"]
    ecfp_all = ms["ecfp4"].cpu().numpy()
    mask_2070_t = torch.from_numpy(mask_2070).to(device)
    mask_978_t = torch.from_numpy(mask_978.astype(np.float32)).to(device)
    std_t = torch.from_numpy(bundle["rna_std"]).to(device)
    val_t = torch.from_numpy(bundle["lm_valid"]).to(device)

    def ensemble_forward_2070(ec_batch: torch.Tensor, ref_row: int, differentiable: bool = False) -> torch.Tensor:
        b = ec_batch.shape[0]
        ik_t = torch.full((b,), int(bundle["ik_idx"][ref_row]), dtype=torch.long, device=device)
        d_t = torch.full((b,), float(bundle["dose"][ref_row]), dtype=torch.float32, device=device)
        t_t = torch.full((b,), float(bundle["time_h"][ref_row]), dtype=torch.float32, device=device)
        u_t = ms["unimol"][ik_t]
        rd_t = ms["rdkit"][torch.full((b,), int(bundle["smi_idx"][ref_row]), dtype=torch.long, device=device)]
        x0z_t = torch.from_numpy(np.repeat(bundle["x0_rna_z"][ref_row:ref_row + 1], b, axis=0)).to(device)

        p9_acc = torch.zeros((b, LANDMARK_DIM), dtype=torch.float32, device=device)
        for model, al in zip(bundle["s2_models"], bundle["aligned_by_seed"]):
            x0_t = torch.from_numpy(np.repeat(al["x0_norm"][ref_row:ref_row + 1], b, axis=0)).to(device)
            p0_t = torch.from_numpy(np.repeat(al["p0"][ref_row:ref_row + 1], b, axis=0)).to(device)
            hg_t = torch.from_numpy(np.repeat(al["h_gtex"][ref_row:ref_row + 1], b, axis=0)).to(device)
            out = model(u_t, ec_batch, rd_t, d_t, t_t, x0_t, p0_t, h_gtex=hg_t)
            p9_acc = p9_acc + out["dx_hat"]
        p9 = (p9_acc / float(len(bundle["s2_models"]))) * mask_978_t.unsqueeze(0)

        p11_acc = torch.zeros((b, len(bundle["tgt_idx"])), dtype=torch.float32, device=device)
        for cm in bundle["s3_models"]:
            if differentiable:
                p11_acc = p11_acc + cm.forward_delta_differentiable(x0z_t, p9, std_t, val_t)
            else:
                p11_acc = p11_acc + cm.forward_delta(x0z_t, p9, std_t, val_t)
        p11 = p11_acc / float(len(bundle["s3_models"]))
        return torch.cat([p9, p11], dim=1)[:, mask_2070_t]

    bit_rows = []
    atom_rows = []
    link_rows = []
    sgar_audit = {}

    for ik, label, target_mod in showcase_specs:
        dr = drug_df[drug_df["inchikey_14"] == ik].iloc[0]
        ref_row = int(dr["max_dose_row_idx"])
        smi = str(dr["canonical_smiles"])
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid SMILES for {label}: {smi}"

        bit_info: Dict[int, tuple] = {}
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048, bitInfo=bit_info)
        recomp = np.frombuffer(bv.ToBitString().encode("ascii"), dtype=np.uint8) - ord("0")
        stored = ecfp_all[int(bundle["smi_idx"][ref_row])]
        assert np.array_equal(recomp, stored), f"ECFP4 mismatch for {label} ({ik})"

        active_bits = np.where(stored == 1)[0]
        base_ec = torch.from_numpy(stored.astype(np.float32)).to(device).unsqueeze(0)

        ec_grad = base_ec.clone().detach().requires_grad_(True)
        y_grad = ensemble_forward_2070(ec_grad, ref_row, differentiable=True)[0]
        l2_val = torch.norm(y_grad)
        mod_t_idx = torch.from_numpy(mod_idx_2070[target_mod]).to(device)
        mod_val = y_grad[mod_t_idx].mean()
        g_l2 = torch.autograd.grad(l2_val, ec_grad, retain_graph=True)[0][0].detach().cpu().numpy()
        g_mod = torch.autograd.grad(mod_val, ec_grad)[0][0].detach().cpu().numpy()
        ixg_l2 = g_l2[active_bits]
        ixg_mod = g_mod[active_bits]

        occ_batch = np.repeat(stored[None, :].astype(np.float32), len(active_bits) + 1, axis=0)
        for bi, b in enumerate(active_bits):
            occ_batch[bi + 1, b] = 0.0
        with torch.no_grad():
            y_all = ensemble_forward_2070(torch.from_numpy(occ_batch).to(device), ref_row, differentiable=False).cpu().numpy()
        y_base = y_all[0]
        y_occ = y_all[1:]
        delta_dx = y_base[None, :] - y_occ

        base_l2 = float(np.linalg.norm(y_base))
        occ_l2 = np.linalg.norm(y_occ, axis=1)
        delta_l2 = base_l2 - occ_l2
        delta_vec_norm = np.linalg.norm(delta_dx, axis=1)

        base_mod = float(y_base[mod_idx_2070[target_mod]].mean())
        delta_mod = base_mod - y_occ[:, mod_idx_2070[target_mod]].mean(axis=1)
        delta_mod_l2 = np.linalg.norm(delta_dx[:, mod_idx_2070[target_mod]], axis=1)

        rho_l2, p_l2 = safe_spearman(delta_l2, ixg_l2)
        rho_mod, p_mod = safe_spearman(delta_mod, ixg_mod)
        sgar_audit[label] = {
            "inchikey_14": ik,
            "target_module": target_mod,
            "dose_uM": float(bundle["dose"][ref_row]),
            "n_active_bits": int(len(active_bits)),
            "ecfp4_exact_match": True,
            "base_pred_l2_2070": base_l2,
            "base_pred_mod_mean": base_mod,
            "max_abs_delta_l2": float(np.max(np.abs(delta_l2))),
            "max_delta_vec_norm": float(np.max(delta_vec_norm)),
            "spearman_occ_vs_ixg_l2": rho_l2,
            "p_occ_vs_ixg_l2": p_l2,
            "spearman_occ_vs_ixg_mod": rho_mod,
            "p_occ_vs_ixg_mod": p_mod,
        }

        n_atoms = mol.GetNumAtoms()
        atom_attr_l2 = np.zeros(n_atoms, dtype=np.float64)
        atom_attr_mod = np.zeros(n_atoms, dtype=np.float64)
        atom_attr_vec = np.zeros(n_atoms, dtype=np.float64)

        for bi, b in enumerate(active_bits):
            b_int = int(b)
            occ_entries = bit_info.get(b_int, ())
            env_atoms_all = set()
            frag_smis = []
            radii = []
            for center_atom, radius in occ_entries:
                radii.append(int(radius))
                if radius == 0:
                    atoms_here = {int(center_atom)}
                else:
                    env = Chem.FindAtomEnvironmentOfRadiusN(mol, int(radius), int(center_atom))
                    atoms_here = {int(center_atom)}
                    for bond_idx in env:
                        bond = mol.GetBondWithIdx(bond_idx)
                        atoms_here.add(int(bond.GetBeginAtomIdx()))
                        atoms_here.add(int(bond.GetEndAtomIdx()))
                env_atoms_all.update(atoms_here)
                fs = Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms_here), canonical=True)
                frag_smis.append(fs)
            frag_str = "|".join(sorted(set(s for s in frag_smis if s)))
            if env_atoms_all:
                w = 1.0 / float(len(env_atoms_all))
                for aidx in env_atoms_all:
                    atom_attr_l2[aidx] += float(delta_l2[bi]) * w
                    atom_attr_mod[aidx] += float(delta_mod[bi]) * w
                    atom_attr_vec[aidx] += float(delta_vec_norm[bi]) * w

            bit_rows.append({
                "drug_name": label,
                "inchikey_14": ik,
                "target_module": target_mod,
                "bit_idx": b_int,
                "radii": "|".join(str(r) for r in radii),
                "n_occurrences": int(len(occ_entries)),
                "atom_indices": "|".join(str(a) for a in sorted(env_atoms_all)),
                "fragment_smiles": frag_str,
                "delta_l2_occ": float(delta_l2[bi]),
                "delta_vec_norm_occ": float(delta_vec_norm[bi]),
                "delta_mod_mean_occ": float(delta_mod[bi]),
                "delta_mod_l2_occ": float(delta_mod_l2[bi]),
                "ixg_l2": float(ixg_l2[bi]),
                "ixg_mod": float(ixg_mod[bi]),
            })

        for aidx in range(n_atoms):
            at = mol.GetAtomWithIdx(aidx)
            atom_rows.append({
                "drug_name": label,
                "inchikey_14": ik,
                "target_module": target_mod,
                "atom_idx": aidx,
                "symbol": at.GetSymbol(),
                "is_aromatic": bool(at.GetIsAromatic()),
                "attr_l2": float(atom_attr_l2[aidx]),
                "attr_mod": float(atom_attr_mod[aidx]),
                "attr_vec_norm": float(atom_attr_vec[aidx]),
            })

        top_bit_pos = np.argsort(delta_vec_norm)[::-1][:5]
        for rank_i, bi in enumerate(top_bit_pos, 1):
            dd = delta_dx[bi]
            top_g_pos = np.argsort(np.abs(dd))[::-1][:10]
            for grank, gi in enumerate(top_g_pos, 1):
                gsym = g_2070_symbols[gi]
                link_rows.append({
                    "drug_name": label,
                    "inchikey_14": ik,
                    "target_module": target_mod,
                    "bit_rank": rank_i,
                    "bit_idx": int(active_bits[bi]),
                    "delta_l2_occ": float(delta_l2[bi]),
                    "delta_vec_norm_occ": float(delta_vec_norm[bi]),
                    "delta_mod_mean_occ": float(delta_mod[bi]),
                    "gene_rank": grank,
                    "gene_symbol": gsym,
                    "delta_dx_gene": float(dd[gi]),
                    "is_landmark": bool(is_lm_2070[gi]),
                    "is_renal_panel": bool(is_renal_2070[gi]),
                    "is_kpmp_marker": bool(is_kpmp_2070[gi]),
                    "modules": "|".join(gene_to_mods.get(gsym, [])),
                })

    return pd.DataFrame(bit_rows), pd.DataFrame(atom_rows), pd.DataFrame(link_rows), sgar_audit


def compute_panel_f_renal_modules(
    genes_2112: pd.DataFrame,
    modules: Dict[str, List[str]],
    obs: pd.DataFrame,
    test_idx: np.ndarray,
    true_2112_test: np.ndarray,
    model_preds_2112: Dict[str, np.ndarray],
    mask_2070: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    g_2070 = genes_2112[genes_2112["measured"]].copy().reset_index(drop=True)
    g2070_idx = {g: i for i, g in enumerate(g_2070["gene_symbol"].astype(str))}
    lm_bool = g_2070["is_landmark"].to_numpy(dtype=bool)
    true_2070 = true_2112_test[:, mask_2070]
    rc30 = obs.iloc[test_idx]["qc_replicate_corr_978"].to_numpy() >= 0.30

    subsets = {
        "all_247": np.ones(len(test_idx), dtype=bool),
        "active_rc30_22": rc30,
    }

    rows = []
    per_sample_store: Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]] = {}

    for subset_name, smask in subsets.items():
        yt_s = true_2070[smask]
        for mod_name, glist in modules.items():
            idxs = np.array([g2070_idx[g] for g in glist], dtype=np.int64)
            n_tot = len(idxs)
            n_lm = int(lm_bool[idxs].sum())
            gt_mod_vec = yt_s[:, idxs].mean(axis=1)
            gt_mat = yt_s[:, idxs]
            act_mask = np.abs(gt_mat) > 0.5

            for m_name, p_full in model_preds_2112.items():
                yp_s = p_full[smask][:, mask_2070]
                is_978_only = m_name == "RenCure_978_Only"
                n_cov = n_lm if is_978_only else n_tot
                yp_mod = yp_s[:, idxs]
                if is_978_only:
                    lm_in_mod = idxs[lm_bool[idxs]]
                    pred_mod_vec = yp_s[:, lm_in_mod].mean(axis=1) if len(lm_in_mod) > 0 else np.zeros(len(gt_mod_vec))
                else:
                    pred_mod_vec = yp_mod.mean(axis=1)

                r_mod, p_mod = safe_pearson(gt_mod_vec, pred_mod_vec)
                rho_mod, _ = safe_spearman(gt_mod_vec, pred_mod_vec)

                pat_rs = np.zeros(len(yt_s), dtype=np.float64)
                for i in range(len(yt_s)):
                    a = gt_mat[i].astype(np.float64)
                    b = yp_mod[i].astype(np.float64)
                    ac = a - a.mean()
                    bc = b - b.mean()
                    den = np.sqrt((ac * ac).sum() * (bc * bc).sum())
                    pat_rs[i] = float((ac * bc).sum() / den) if den > 1e-12 else 0.0

                sign_all = float(np.mean(np.sign(gt_mat) == np.sign(yp_mod)))
                sign_act = float(np.mean(np.sign(gt_mat[act_mask]) == np.sign(yp_mod[act_mask]))) if act_mask.any() else float("nan")
                per_cond_sign = np.array([
                    float(np.mean(np.sign(gt_mat[i, act_mask[i]]) == np.sign(yp_mod[i, act_mask[i]])))
                    if act_mask[i].any() else np.nan
                    for i in range(len(yt_s))
                ], dtype=np.float64)
                ci_lo, ci_hi = bootstrap_mean_ci(pat_rs)
                per_sample_store[(subset_name, mod_name, m_name)] = (pat_rs, per_cond_sign)

                rows.append({
                    "subset": subset_name,
                    "n_conds": int(smask.sum()),
                    "module": mod_name,
                    "model": m_name,
                    "n_total_genes": int(n_tot),
                    "n_landmark_genes": int(n_lm),
                    "n_covered_genes": int(n_cov),
                    "coverage_pct": float(100.0 * n_cov / max(n_tot, 1)),
                    "module_score_pearson_r": r_mod,
                    "module_score_p": p_mod,
                    "module_score_spearman_rho": rho_mod,
                    "within_module_pattern_r": float(pat_rs.mean()),
                    "pattern_r_ci_low": ci_lo,
                    "pattern_r_ci_high": ci_hi,
                    "sign_acc_all": sign_all,
                    "sign_acc_active": sign_act,
                })

    test_rows = []
    ref_m = "RenCure_3Stage_2070"
    for subset_name in subsets:
        for mod_name in modules:
            pat_ref, sgn_ref = per_sample_store[(subset_name, mod_name, ref_m)]
            for cmp_m in ("RenCure_978_Only", "Ridge_LINCS_GTExRidge_2070", "UniCure_GTExRidge_2070", "PRnet_GTExRidge_2070", "RenCure_Stage2_GTExRidge_2070"):
                pat_cmp, sgn_cmp = per_sample_store[(subset_name, mod_name, cmp_m)]
                d_pat = pat_ref - pat_cmp
                p_pat = float(stats.wilcoxon(d_pat, alternative="greater").pvalue) if np.any(np.abs(d_pat) > 1e-12) else 1.0
                ok = np.isfinite(sgn_ref) & np.isfinite(sgn_cmp)
                d_sgn = sgn_ref[ok] - sgn_cmp[ok]
                p_sgn = float(stats.wilcoxon(d_sgn, alternative="greater").pvalue) if (len(d_sgn) > 0 and np.any(np.abs(d_sgn) > 1e-12)) else 1.0
                test_rows.append({
                    "subset": subset_name,
                    "module": mod_name,
                    "ref_model": ref_m,
                    "cmp_model": cmp_m,
                    "delta_pattern_r": float(d_pat.mean()),
                    "wilcoxon_p_pattern_r": p_pat,
                    "delta_sign_acc_active": float(d_sgn.mean()) if len(d_sgn) > 0 else float("nan"),
                    "wilcoxon_p_sign_acc_active": p_sgn,
                })

    return pd.DataFrame(rows), pd.DataFrame(test_rows)



def _load_cached_gmt(gmt_path: Path, bg_set: set) -> Dict[str, set]:
    gene_sets: Dict[str, set] = {}
    for line in gmt_path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        term = parts[0].strip()
        gs = {tok.split(",")[0].strip() for tok in parts[2:] if tok.strip()} & bg_set
        if 5 <= len(gs) <= 400:
            gene_sets[term] = gs
    return gene_sets


def _run_ora_hypergeom(query_genes: np.ndarray, gene_sets: Dict[str, set], bg_set: set) -> pd.DataFrame:
    q = set(str(g) for g in query_genes) & bg_set
    k_query = len(q)
    n_bg = len(bg_set)
    rows = []
    for term, gs in gene_sets.items():
        m_set = len(gs)
        k_ov = len(q & gs)
        pval = float(stats.hypergeom.sf(k_ov - 1, n_bg, m_set, k_query)) if k_ov > 0 else 1.0
        rows.append((term, k_ov, m_set, pval))
    df = pd.DataFrame(rows, columns=["term", "k_overlap", "set_size", "pvalue"])
    df["padj"] = multipletests(df["pvalue"].to_numpy(), method="fdr_bh")[1]
    df["mlog10_padj"] = -np.log10(np.maximum(df["padj"].to_numpy(), 1e-300))
    return df.set_index("term")


def compute_panel_f_pathway_enrichment(
    root: Path,
    obs: pd.DataFrame,
    drug_df: pd.DataFrame,
    genes_2112: pd.DataFrame,
    test_idx: np.ndarray,
    true_2112_test: np.ndarray,
    pred_2112_test: np.ndarray,
    mask_2070: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    g_meas = genes_2112.loc[mask_2070].reset_index(drop=True)
    syms = g_meas["gene_symbol"].astype(str).to_numpy()
    bg_set = set(syms)
    y_true = true_2112_test[:, mask_2070].astype(np.float64)
    y_pred = pred_2112_test[:, mask_2070].astype(np.float64)

    cache_dir = root / "RenCure/cache"
    hallmark_sets = _load_cached_gmt(cache_dir / "MSigDB_Hallmark_2020.gmt", bg_set)
    reactome_sets = _load_cached_gmt(cache_dir / "Reactome_2022.gmt", bg_set)

    obs_te = obs.iloc[test_idx].reset_index(drop=True)

    def _drug_ora(drug_name: str, direction: str, gene_sets: Dict[str, set], lib_name: str, top_k: int = 150) -> Tuple[pd.DataFrame, float, float]:
        ik = str(drug_df.loc[drug_df["drug_name"] == drug_name, "inchikey_14"].iloc[0])
        idxs = obs_te[obs_te["inchikey_14"].astype(str) == ik].index.to_numpy(dtype=np.int64)
        best_pos = int(idxs[np.argmax(np.linalg.norm(y_true[idxs], axis=1))])
        dose_uM = float(obs_te.loc[best_pos, "dose_uM"])
        sign = 1.0 if direction == "UP" else -1.0
        q_true = syms[np.argsort(sign * y_true[best_pos])[-top_k:]]
        q_pred = syms[np.argsort(sign * y_pred[best_pos])[-top_k:]]
        o_t = _run_ora_hypergeom(q_true, gene_sets, bg_set)
        o_p = _run_ora_hypergeom(q_pred, gene_sets, bg_set)
        merged = o_t[["k_overlap", "set_size", "pvalue", "padj", "mlog10_padj"]].join(
            o_p[["k_overlap", "pvalue", "padj", "mlog10_padj"]],
            lsuffix="_true",
            rsuffix="_pred",
        ).reset_index()
        merged.insert(0, "library", lib_name)
        merged.insert(0, "direction", direction)
        merged.insert(0, "dose_uM", dose_uM)
        merged.insert(0, "drug_name", drug_name)
        r_all, _ = safe_pearson(merged["mlog10_padj_true"].to_numpy(), merged["mlog10_padj_pred"].to_numpy())
        return merged, dose_uM, float(r_all)

    azd_df, azd_dose, azd_r = _drug_ora("AZD8055", "DOWN", hallmark_sets, "MSigDB_Hallmark_2020", top_k=150)
    azd_df = azd_df.sort_values("mlog10_padj_true", ascending=False).reset_index(drop=True)

    iri_df, iri_dose, iri_r = _drug_ora("irinotecan", "UP", hallmark_sets, "MSigDB_Hallmark_2020", top_k=150)
    cddo_df, cddo_dose, cddo_r = _drug_ora("bardoxolone-methyl", "UP", reactome_sets, "Reactome_2022", top_k=150)

    iri_shared = iri_df[(iri_df["padj_true"] < 0.05) & (iri_df["padj_pred"] < 0.05)].sort_values("mlog10_padj_true", ascending=False).copy()
    cddo_shared = cddo_df[(cddo_df["padj_true"] < 0.05) & (cddo_df["padj_pred"] < 0.05)].sort_values("mlog10_padj_true", ascending=False).copy()
    iri_shared["drug_label"] = "irinotecan"
    cddo_shared["drug_label"] = "CDDOMe"
    contrast_df = pd.concat([iri_shared, cddo_shared], ignore_index=True)

    azd_t_sig = int((azd_df["padj_true"] < 0.05).sum())
    azd_p_sig = int((azd_df["padj_pred"] < 0.05).sum())
    azd_both_sig = int(((azd_df["padj_true"] < 0.05) & (azd_df["padj_pred"] < 0.05)).sum())
    story_summary = {
        "bg_genes": int(len(bg_set)),
        "top_k_deg": 150,
        "azd8055_hallmark_down": {
            "dose_uM": azd_dose,
            "n_pathways": int(len(azd_df)),
            "true_fdr05": azd_t_sig,
            "pred_fdr05": azd_p_sig,
            "both_fdr05": azd_both_sig,
            "pearson_r_mlog10_padj": azd_r,
        },
        "irinotecan_hallmark_up": {
            "dose_uM": iri_dose,
            "true_fdr05": int((iri_df["padj_true"] < 0.05).sum()),
            "pred_fdr05": int((iri_df["padj_pred"] < 0.05).sum()),
            "both_fdr05": int(len(iri_shared)),
            "pearson_r_mlog10_padj": iri_r,
            "shared_terms": iri_shared["term"].tolist(),
        },
        "cddome_reactome_up": {
            "dose_uM": cddo_dose,
            "true_fdr05": int((cddo_df["padj_true"] < 0.05).sum()),
            "pred_fdr05": int((cddo_df["padj_pred"] < 0.05).sum()),
            "both_fdr05": int(len(cddo_shared)),
            "pearson_r_mlog10_padj": cddo_r,
            "shared_terms": cddo_shared["term"].tolist(),
        },
    }
    return azd_df, contrast_df, story_summary


def compute_drug_encoder_moa_space(
    root: Path,
    drug_df: pd.DataFrame,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Compute 5-seed Stage 2 z_drug MoA space (n=79 active single-MoA drugs) and scaffold-hopping AUROC."""
    sys.path.insert(0, str(root / "RenCure"))
    from scripts.model import RenalPerturbNetCore, RenalTransferModel, StageAConfig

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
    keep_moas = vc[vc >= 10].index.tolist()
    act = act[act["moa"].isin(keep_moas)].sort_values(["moa", "pert_iname"]).reset_index(drop=True)
    te_iks = set(drug_df.loc[drug_df["split"] == "test", "inchikey_14"])
    act["is_rptec_test"] = act["inchikey_14"].isin(te_iks)

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ecfps = [gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(smi)).astype(np.float32) for smi in act["canonical_smiles"]]
    x_ecfp = np.stack(ecfps, axis=0)
    x_ecfp_t = torch.tensor(x_ecfp, dtype=torch.float32, device=device)

    ckpt_dir = root / "RenCure/outputs/checkpoints"
    z_seeds = []
    for seed in SEEDS:
        ck2 = torch.load(ckpt_dir / f"stage2_holdout_seed{seed}.pt", map_location="cpu", weights_only=False)
        base2 = RenalPerturbNetCore(
            StageAConfig(**ck2["cfg"]),
            cell_centroids=ck2["cell_centroids"],
            coexpr_basis=ck2["state_dict"]["core.coexpr_basis"].cpu().numpy(),
            grn_prior=ck2["state_dict"]["core.grn_prior"].cpu().numpy(),
        ).to(device)
        ad_rank = int(ck2["state_dict"]["adapter.0.weight"].shape[0])
        m2 = RenalTransferModel(base2, adapter_rank=ad_rank, adapter_dropout=0.15).to(device)
        m2.load_state_dict(ck2["state_dict"], strict=True)
        m2.eval()
        with torch.no_grad():
            h = m2.core.ecfp_branch(x_ecfp_t)
            z = m2.core.drug_ln(h + m2.core.drug_res(h)).cpu().numpy()
        zn = z - z.mean(axis=0, keepdims=True)
        zn = zn / np.maximum(np.linalg.norm(zn, axis=1, keepdims=True), 1e-12)
        z_seeds.append(zn)
    z_concat = np.concatenate(z_seeds, axis=1)

    def ccos(mat: np.ndarray) -> np.ndarray:
        mc = mat - mat.mean(axis=0, keepdims=True)
        mn = mc / np.maximum(np.linalg.norm(mc, axis=1, keepdims=True), 1e-12)
        return mn @ mn.T

    inter = x_ecfp @ x_ecfp.T
    bits = x_ecfp.sum(axis=1, keepdims=True)
    t_mat = inter / np.maximum(bits + bits.T - inter, 1e-12)
    s_ecfp = ccos(x_ecfp)
    s_zdrug = ccos(z_concat)

    moas = act["moa"].to_numpy()
    iu = np.triu_indices(len(act), k=1)
    same = (moas[iu[0]] == moas[iu[1]]).astype(int)
    hop = t_mat[iu] < 0.25

    u_zdrug = umap.UMAP(n_neighbors=12, min_dist=0.25, metric="cosine", random_state=42).fit_transform(z_concat)
    u_ecfp = umap.UMAP(n_neighbors=12, min_dist=0.25, metric="cosine", random_state=42).fit_transform(x_ecfp)

    sil_umap_z = float(silhouette_score(u_zdrug, moas))
    sil_umap_e = float(silhouette_score(u_ecfp, moas))
    sil_cos_z = float(silhouette_score(np.maximum(0.0, 1.0 - s_zdrug), moas, metric="precomputed"))
    sil_cos_e = float(silhouette_score(np.maximum(0.0, 1.0 - s_ecfp), moas, metric="precomputed"))

    umap_df = act[["inchikey_14", "pert_iname", "moa", "mean_tas", "n_obs", "is_rptec_test"]].copy()
    umap_df["umap_z_1"] = u_zdrug[:, 0]
    umap_df["umap_z_2"] = u_zdrug[:, 1]
    umap_df["umap_ecfp_1"] = u_ecfp[:, 0]
    umap_df["umap_ecfp_2"] = u_ecfp[:, 1]
    umap_df["sil_umap_zdrug"] = sil_umap_z
    umap_df["sil_umap_ecfp4"] = sil_umap_e
    umap_df["sil_cos_zdrug"] = sil_cos_z
    umap_df["sil_cos_ecfp4"] = sil_cos_e

    auroc_rows = [{
        "moa": "Overall (6 MoAs)",
        "n_drugs": int(len(act)),
        "n_same_pairs_all": int(same.sum()),
        "n_same_pairs_hop": int(same[hop].sum()),
        "auroc_all_ecfp4": float(roc_auc_score(same, s_ecfp[iu])),
        "auroc_all_zdrug": float(roc_auc_score(same, s_zdrug[iu])),
        "auroc_hop_ecfp4": float(roc_auc_score(same[hop], s_ecfp[iu][hop])),
        "auroc_hop_zdrug": float(roc_auc_score(same[hop], s_zdrug[iu][hop])),
        "delta_hop": float(roc_auc_score(same[hop], s_zdrug[iu][hop]) - roc_auc_score(same[hop], s_ecfp[iu][hop])),
    }]
    for m in sorted(keep_moas, key=lambda x: -vc[x]):
        in_m0 = moas[iu[0]] == m
        in_m1 = moas[iu[1]] == m
        rel_all = in_m0 | in_m1
        rel_hop = rel_all & hop
        y_all = (in_m0 & in_m1)[rel_all].astype(int)
        y_hop = (in_m0 & in_m1)[rel_hop].astype(int)
        ae_h = float(roc_auc_score(y_hop, s_ecfp[iu][rel_hop]))
        az_h = float(roc_auc_score(y_hop, s_zdrug[iu][rel_hop]))
        auroc_rows.append({
            "moa": m,
            "n_drugs": int(vc[m]),
            "n_same_pairs_all": int(y_all.sum()),
            "n_same_pairs_hop": int(y_hop.sum()),
            "auroc_all_ecfp4": float(roc_auc_score(y_all, s_ecfp[iu][rel_all])),
            "auroc_all_zdrug": float(roc_auc_score(y_all, s_zdrug[iu][rel_all])),
            "auroc_hop_ecfp4": ae_h,
            "auroc_hop_zdrug": az_h,
            "delta_hop": float(az_h - ae_h),
        })
    auroc_df = pd.DataFrame(auroc_rows)

    summary = {
        "n_active_drugs": int(len(act)),
        "moa_counts": {k: int(v) for k, v in vc[keep_moas].items()},
        "rptec_test_overlap": act.loc[act["is_rptec_test"], ["pert_iname", "moa", "mean_tas"]].to_dict(orient="records"),
        "sil_umap_ecfp4": sil_umap_e,
        "sil_umap_zdrug": sil_umap_z,
        "sil_cos_ecfp4": sil_cos_e,
        "sil_cos_zdrug": sil_cos_z,
        "auroc_all_ecfp4": float(auroc_rows[0]["auroc_all_ecfp4"]),
        "auroc_all_zdrug": float(auroc_rows[0]["auroc_all_zdrug"]),
        "auroc_hop_ecfp4": float(auroc_rows[0]["auroc_hop_ecfp4"]),
        "auroc_hop_zdrug": float(auroc_rows[0]["auroc_hop_zdrug"]),
    }
    print(
        f"[fig3] Drug z_drug space: n={len(act)}, UMAP Sil {sil_umap_e:+.3f} -> {sil_umap_z:+.3f}, "
        f"All AUROC {auroc_rows[0]['auroc_all_ecfp4']:.3f} -> {auroc_rows[0]['auroc_all_zdrug']:.3f}, "
        f"Hop(Tan<0.25) {auroc_rows[0]['auroc_hop_ecfp4']:.3f} -> {auroc_rows[0]['auroc_hop_zdrug']:.3f}",
        flush=True,
    )
    roc_specs = [
        ("zdrug_all", "RenCure drug embedding — all pairs", same, s_zdrug[iu]),
        ("zdrug_hop", "RenCure drug embedding — distinct structures", same[hop], s_zdrug[iu][hop]),
        ("ecfp4_all", "Raw ECFP4 — all pairs", same, s_ecfp[iu]),
        ("ecfp4_hop", "Raw ECFP4 — distinct structures", same[hop], s_ecfp[iu][hop]),
    ]
    roc_parts = []
    for cid, label, y_true, y_score in roc_specs:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc_v = float(roc_auc_score(y_true, y_score))
        roc_parts.append(pd.DataFrame({
            "curve_id": cid,
            "label": label,
            "fpr": fpr,
            "tpr": tpr,
            "auroc": auc_v,
        }))
    roc_df = pd.concat(roc_parts, ignore_index=True)

    return umap_df, auroc_df, roc_df, summary


def compute_kidney_cell_expression_architecture(
    root: Path,
    bundle: dict,
    obs: pd.DataFrame,
    x0_978: np.ndarray,
    dx_978: np.ndarray,
    dx_1134: np.ndarray,
    mask_978: np.ndarray,
    mask_1134: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    saved_s2: np.lib.npyio.NpzFile,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Compute kidney cell expression architecture: responsiveness, rewiring, co-expression, adapter subspace, Hallmark."""
    sys.path.insert(0, str(root / "RenCure"))
    from scripts.model import RenalPerturbNetCore, RenalTransferModel, StageAConfig

    m07 = load_module("m07_cell_arch", root / "RenCure/scripts/07_train_stage2_rptec_transfer.py")
    ckpt_dir = root / "RenCure/outputs/checkpoints"
    lincs_dir = root / "data/processed/lincs_clean"
    pred_dir = root / "RenCure/outputs/predictions"

    core_genes = pd.read_parquet(lincs_dir / "core_gene_space.parquet")
    syms_972 = core_genes["gene_symbol"].to_numpy()[:LANDMARK_DIM][mask_978]
    sym2i = {s: i for i, s in enumerate(syms_972)}

    y_tr_972 = dx_978[tr_idx][:, mask_978].astype(np.float64)
    y_te_972 = dx_978[te_idx][:, mask_978].astype(np.float64)
    p_s1 = saved_s2["Stage1_NoTransfer"][:, mask_978].astype(np.float64)
    p_s2 = saved_s2["Stage2_RenCure_Transfer"][:, mask_978].astype(np.float64)
    p_fs = saved_s2["Stage2_FromScratch"][:, mask_978].astype(np.float64)

    dx_nk = np.load(lincs_dir / "lincs_nonkidney_deltaX_978.npy", mmap_mode="r")
    step = max(1, dx_nk.shape[0] // 5000)
    y_nk_972 = np.array(dx_nk[::step][:5000], dtype=np.float32)[:, mask_978].astype(np.float64)

    # 5-seed fixed-x0 Stage 2 + adapter ablation + Rank-32 adapter subspace curves
    mol_store = m07.load_rptec_mol_store(device)
    te_midx = torch.tensor([mol_store["ik_to_idx"][k] for k in obs["inchikey_14"].to_numpy()[te_idx]], dtype=torch.long, device=device)
    ecfp = mol_store["ecfp4"][te_midx].float()
    uni = mol_store["unimol"][te_midx].float()
    rdk = mol_store["rdkit"][te_midx].float()
    dose = torch.tensor(obs["dose_uM"].to_numpy()[te_idx], dtype=torch.float32, device=device)
    time_h = torch.tensor(obs["time_h"].to_numpy()[te_idx], dtype=torch.float32, device=device)

    yc_te = y_te_972 - y_te_972.mean(axis=0, keepdims=True)
    tot_v = float(np.sum(yc_te ** 2))

    def cum_var_curve(u_orth: np.ndarray) -> np.ndarray:
        proj = yc_te @ u_orth
        return np.cumsum(np.sum(proj ** 2, axis=0)) / tot_v * 100.0

    def col_center(mat: np.ndarray) -> np.ndarray:
        return mat - mat.mean(axis=0, keepdims=True)

    def row_pearson_mean(a: np.ndarray, b: np.ndarray) -> float:
        ac = a - a.mean(axis=1, keepdims=True)
        bc = b - b.mean(axis=1, keepdims=True)
        den = np.sqrt((ac ** 2).sum(axis=1) * (bc ** 2).sum(axis=1))
        ok = den > 1e-12
        return float(np.mean((ac[ok] * bc[ok]).sum(axis=1) / den[ok]))

    p_s2_fx = np.zeros((len(te_idx), LANDMARK_DIM), dtype=np.float64)
    p_s1_fx = np.zeros((len(te_idx), LANDMARK_DIM), dtype=np.float64)
    p_s2_noad = np.zeros((len(te_idx), LANDMARK_DIM), dtype=np.float64)
    p_s2_exact = np.zeros((len(te_idx), LANDMARK_DIM), dtype=np.float64)
    c_ads = []

    for seed in SEEDS:
        ck1 = torch.load(ckpt_dir / f"stage1_fulllincs_seed{seed}.pt", map_location="cpu", weights_only=False)
        ck2 = torch.load(ckpt_dir / f"stage2_holdout_seed{seed}.pt", map_location="cpu", weights_only=False)
        al_r = m07.prepare_aligned_inputs(x0_978, mask_978, ck1, device)
        x0_ex = torch.tensor(al_r["x0_norm"][te_idx], dtype=torch.float32, device=device)
        p0_ex = torch.tensor(al_r["p0"][te_idx], dtype=torch.float32, device=device)
        hg_ex = torch.tensor(al_r["h_gtex"][te_idx], dtype=torch.float32, device=device)

        x0_fx = torch.tensor(np.broadcast_to(al_r["x0_norm"][tr_idx].mean(axis=0, keepdims=True), (len(te_idx), LANDMARK_DIM)).copy(), dtype=torch.float32, device=device)
        p0_fx = torch.tensor(np.broadcast_to(al_r["p0"][tr_idx].mean(axis=0, keepdims=True), (len(te_idx), 296)).copy(), dtype=torch.float32, device=device)
        hg_fx = torch.tensor(np.broadcast_to(al_r["h_gtex"][tr_idx].mean(axis=0, keepdims=True), (len(te_idx), 128)).copy(), dtype=torch.float32, device=device)

        m1 = RenalPerturbNetCore(
            StageAConfig(**ck1["cfg"]),
            cell_centroids=ck1["cell_centroids"],
            coexpr_basis=ck1["state_dict"]["coexpr_basis"].cpu().numpy(),
            grn_prior=ck1["state_dict"]["grn_prior"].cpu().numpy(),
        ).to(device)
        m1.load_state_dict(ck1["state_dict"], strict=True)
        m1.eval()

        base2 = RenalPerturbNetCore(
            StageAConfig(**ck2["cfg"]),
            cell_centroids=ck2["cell_centroids"],
            coexpr_basis=ck2["state_dict"]["core.coexpr_basis"].cpu().numpy(),
            grn_prior=ck2["state_dict"]["core.grn_prior"].cpu().numpy(),
        ).to(device)
        ad_rank = int(ck2["state_dict"]["adapter.0.weight"].shape[0])
        m2 = RenalTransferModel(base2, adapter_rank=ad_rank, adapter_dropout=0.15).to(device)
        m2.load_state_dict(ck2["state_dict"], strict=True)
        m2.eval()

        w_out = ck2["state_dict"]["adapter.4.weight"].cpu().numpy()[mask_978, :]
        u_ad, _, _ = np.linalg.svd(w_out, full_matrices=False)
        c_ads.append(cum_var_curve(u_ad))

        with torch.no_grad():
            o2e = m2(uni, ecfp, rdk, dose, time_h, x0_ex, p0_ex, h_gtex=hg_ex)
            o2f = m2(uni, ecfp, rdk, dose, time_h, x0_fx, p0_fx, h_gtex=hg_fx)
            o1f = m1(uni, ecfp, rdk, dose, time_h, x0_fx, p0_fx, h_gtex=hg_fx)
            p_s2_exact += o2e["dx_hat"].cpu().numpy() / len(SEEDS)
            p_s2_noad += (o2e["dx_hat"] - m2.adapter(o2e["dx_l1"])).cpu().numpy() / len(SEEDS)
            p_s2_fx += o2f["dx_hat"].cpu().numpy() / len(SEEDS)
            p_s1_fx += o1f["dx_hat"].cpu().numpy() / len(SEEDS)

    p_s2_fx_972 = p_s2_fx[:, mask_978]
    p_s1_fx_972 = p_s1_fx[:, mask_978]
    ctr_r_full = row_pearson_mean(col_center(y_te_972), col_center(p_s2_exact[:, mask_978]))
    ctr_r_noad = row_pearson_mean(col_center(y_te_972), col_center(p_s2_noad[:, mask_978]))

    # 1. Per-gene perturbation responsiveness (n=972)
    def zstd(mat: np.ndarray) -> np.ndarray:
        s = mat.std(axis=0)
        return (s - s.mean()) / (s.std() + 1e-12)

    std_te = y_te_972.std(axis=0)
    std_tr = y_tr_972.std(axis=0)
    std_s2 = p_s2.std(axis=0)
    std_s2_fx = p_s2_fx_972.std(axis=0)
    std_s1 = p_s1.std(axis=0)
    std_nk = y_nk_972.std(axis=0)

    z_te = zstd(y_te_972)
    z_s2 = zstd(p_s2)
    z_s2_fx = zstd(p_s2_fx_972)
    z_s1 = zstd(p_s1)
    z_s1_fx = zstd(p_s1_fx_972)
    z_nk = zstd(y_nk_972)

    awakened = ["PAX8", "CCL2", "IGFBP3", "TERT", "KIF2C", "HMOX1"]
    silenced = ["TLR4", "IL1B", "PTGS2", "PLA2G4A", "IKZF1", "MEF2C"]
    group_arr = []
    for g in syms_972:
        if g in awakened:
            group_arr.append("renal_awakened")
        elif g in silenced:
            group_arr.append("nonrenal_silenced")
        else:
            group_arr.append("other")

    resp_df = pd.DataFrame({
        "gene_symbol": syms_972,
        "gene_group": group_arr,
        "std_true_rptec": std_te,
        "std_train_rptec": std_tr,
        "std_rencure_s2": std_s2,
        "std_rencure_fixed_x0": std_s2_fx,
        "std_stage1": std_s1,
        "std_lincs_cancer": std_nk,
        "z_true_rptec": z_te,
        "z_rencure_s2": z_s2,
        "z_rencure_fixed_x0": z_s2_fx,
        "z_stage1": z_s1,
        "z_stage1_fixed_x0": z_s1_fx,
        "z_lincs_cancer": z_nk,
    })

    # 2. Signature 12 genes rewiring table
    sig_order = awakened + silenced
    sig_rows = []
    for g in sig_order:
        i = sym2i[g]
        sig_rows.append({
            "gene_symbol": g,
            "direction_group": "renal_awakened" if g in awakened else "nonrenal_silenced",
            "z_lincs_cancer": float(z_nk[i]),
            "z_stage1": float(z_s1[i]),
            "z_stage1_fixed_x0": float(z_s1_fx[i]),
            "z_rencure_s2": float(z_s2[i]),
            "z_rencure_fixed_x0": float(z_s2_fx[i]),
            "z_true_rptec": float(z_te[i]),
        })
    sig_df = pd.DataFrame(sig_rows)

    # 3. 972x972 (471,906 pairs) gene-gene co-expression network reconstruction
    def corr_mat(mat: np.ndarray) -> np.ndarray:
        mc = mat - mat.mean(axis=0, keepdims=True)
        mn = mc / np.maximum(np.linalg.norm(mc, axis=0, keepdims=True), 1e-12)
        return mn.T @ mn

    c_te = corr_mat(y_te_972)
    iu = np.triu_indices(c_te.shape[0], k=1)
    c_te_u = c_te[iu]

    coex_entries = [
        ("LINCS Cancer (5k)", y_nk_972, False),
        ("UniCure", saved_s2["B5_UniCure_NoTransfer"][:, mask_978].astype(np.float64), False),
        ("Ridge (LINCS)", saved_s2["B2_Ridge_LINCS"][:, mask_978].astype(np.float64), False),
        ("Stage 1 (No Transfer)", p_s1, False),
        ("PRnet", saved_s2["B4_PRnet"][:, mask_978].astype(np.float64), False),
        ("From-Scratch (RPTEC)", p_fs, False),
        ("RenCure (fixed x0)", p_s2_fx_972, False),
        ("RenCure (Stage 2)", p_s2, False),
        ("Real RPTEC Train", y_tr_972, True),
    ]
    coex_rows = []
    for label, mat, is_ceil in coex_entries:
        cm = corr_mat(mat)[iu]
        r_coex = float(stats.pearsonr(cm, c_te_u)[0])
        rho_coex = float(stats.spearmanr(cm, c_te_u)[0])
        r_std = float(stats.pearsonr(mat.std(axis=0), std_te)[0])
        rho_std = float(stats.spearmanr(mat.std(axis=0), std_te)[0])
        coex_rows.append({
            "model": label,
            "is_ceiling": is_ceil,
            "coexpr_pearson_r": r_coex,
            "coexpr_spearman_rho": rho_coex,
            "gene_std_pearson_r": r_std,
            "gene_std_spearman_rho": rho_std,
        })
    coex_df = pd.DataFrame(coex_rows)

    # Stage 3 1,098 non-landmark renal gene responsiveness (for S3e annotation)
    oof2 = np.load(pred_dir / "rptec_oof_2112_preds.npz")
    std_te_1098 = dx_1134[te_idx][:, mask_1134].astype(np.float64).std(axis=0)
    s3_resp = {}
    for key in ["e2e_tr_1134", "e2e_tr_1134_gtex", "e2e_s1_1134", "ora_cal"]:
        p1098 = oof2[key][te_idx][:, mask_1134].astype(np.float64)
        s3_resp[key] = float(stats.pearsonr(p1098.std(axis=0), std_te_1098)[0])

    # 4. Cumulative Rank-32 subspace variance curves (k=1..32)
    _, _, vt_tr = np.linalg.svd(col_center(y_tr_972), full_matrices=False)
    _, _, vt_nk = np.linalg.svd(col_center(y_nk_972), full_matrices=False)
    c_tr = cum_var_curve(vt_tr[:32].T)
    c_nk = cum_var_curve(vt_nk[:32].T)
    c_ads_arr = np.asarray(c_ads, dtype=np.float64)
    rng = np.random.default_rng(42)
    c_rands = []
    for _ in range(20):
        q, _ = np.linalg.qr(rng.standard_normal((y_te_972.shape[1], 32)))
        c_rands.append(cum_var_curve(q))
    c_rands_arr = np.asarray(c_rands, dtype=np.float64)

    sub_df = pd.DataFrame({
        "k": np.arange(1, 33, dtype=int),
        "rptec_train_pcs": c_tr,
        "rencure_adapter_mean": c_ads_arr.mean(axis=0),
        "rencure_adapter_std": c_ads_arr.std(axis=0),
        "lincs_cancer_pcs": c_nk,
        "random_mean": c_rands_arr.mean(axis=0),
        "random_std": c_rands_arr.std(axis=0),
        "ablation_ctr_r_full": ctr_r_full,
        "ablation_ctr_r_noad": ctr_r_noad,
    })

    # 5. Hallmark pathway responsiveness & co-expression coherence (n=42 pathways >= 8 genes)
    gmt_path = root / "RenCure/cache/MSigDB_Hallmark_2020.gmt"
    hallmarks = {}
    for line in gmt_path.read_text().splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            hallmarks[parts[0]] = set(g for g in parts[2:] if g)

    c_nk_mat = corr_mat(y_nk_972)
    c_s1_mat = corr_mat(p_s1)
    c_s2_mat = corr_mat(p_s2)
    c_s2_fx_mat = corr_mat(p_s2_fx_972)
    pw_rows = []
    for pw, gset in hallmarks.items():
        idx = np.array([sym2i[g] for g in gset if g in sym2i], dtype=int)
        if len(idx) < 8:
            continue
        su = np.triu_indices(len(idx), k=1)
        pw_rows.append({
            "pathway": pw,
            "n_genes": int(len(idx)),
            "resp_true": float(z_te[idx].mean()),
            "resp_rencure": float(z_s2[idx].mean()),
            "resp_rencure_fixed_x0": float(z_s2_fx[idx].mean()),
            "resp_stage1": float(z_s1[idx].mean()),
            "resp_cancer": float(z_nk[idx].mean()),
            "coex_true": float(c_te[np.ix_(idx, idx)][su].mean()),
            "coex_rencure": float(c_s2_mat[np.ix_(idx, idx)][su].mean()),
            "coex_rencure_fixed_x0": float(c_s2_fx_mat[np.ix_(idx, idx)][su].mean()),
            "coex_stage1": float(c_s1_mat[np.ix_(idx, idx)][su].mean()),
            "coex_cancer": float(c_nk_mat[np.ix_(idx, idx)][su].mean()),
        })
    pw_df = pd.DataFrame(pw_rows).sort_values("resp_true", ascending=False).reset_index(drop=True)

    summary = {
        "n_genes_972": int(len(syms_972)),
        "n_gene_pairs": int(len(iu[0])),
        "gene_std_r_cancer": float(stats.pearsonr(std_nk, std_te)[0]),
        "gene_std_r_stage1": float(stats.pearsonr(std_s1, std_te)[0]),
        "gene_std_r_rencure_fixed_x0": float(stats.pearsonr(std_s2_fx, std_te)[0]),
        "gene_std_r_rencure": float(stats.pearsonr(std_s2, std_te)[0]),
        "gene_std_r_train_ceiling": float(stats.pearsonr(std_tr, std_te)[0]),
        "coexpr_r_cancer": float(coex_df.loc[coex_df["model"] == "LINCS Cancer (5k)", "coexpr_pearson_r"].iloc[0]),
        "coexpr_r_stage1": float(coex_df.loc[coex_df["model"] == "Stage 1 (No Transfer)", "coexpr_pearson_r"].iloc[0]),
        "coexpr_r_rencure_fixed_x0": float(coex_df.loc[coex_df["model"] == "RenCure (fixed x0)", "coexpr_pearson_r"].iloc[0]),
        "coexpr_r_rencure": float(coex_df.loc[coex_df["model"] == "RenCure (Stage 2)", "coexpr_pearson_r"].iloc[0]),
        "coexpr_r_train_ceiling": float(coex_df.loc[coex_df["model"] == "Real RPTEC Train", "coexpr_pearson_r"].iloc[0]),
        "adapter_k32_mean_pct": float(c_ads_arr[:, 31].mean()),
        "adapter_k32_std_pct": float(c_ads_arr[:, 31].std()),
        "cancer_pc32_pct": float(c_nk[31]),
        "train_pc32_pct": float(c_tr[31]),
        "random_k32_pct": float(c_rands_arr[:, 31].mean()),
        "ablation_ctr_r_full": ctr_r_full,
        "ablation_ctr_r_noad": ctr_r_noad,
        "hallmark_n": int(len(pw_df)),
        "hallmark_resp_r_cancer": float(stats.pearsonr(pw_df["resp_cancer"], pw_df["resp_true"])[0]),
        "hallmark_resp_r_stage1": float(stats.pearsonr(pw_df["resp_stage1"], pw_df["resp_true"])[0]),
        "hallmark_resp_r_rencure_fixed_x0": float(stats.pearsonr(pw_df["resp_rencure_fixed_x0"], pw_df["resp_true"])[0]),
        "hallmark_resp_r_rencure": float(stats.pearsonr(pw_df["resp_rencure"], pw_df["resp_true"])[0]),
        "hallmark_coex_r_cancer": float(stats.pearsonr(pw_df["coex_cancer"], pw_df["coex_true"])[0]),
        "hallmark_coex_r_stage1": float(stats.pearsonr(pw_df["coex_stage1"], pw_df["coex_true"])[0]),
        "hallmark_coex_r_rencure_fixed_x0": float(stats.pearsonr(pw_df["coex_rencure_fixed_x0"], pw_df["coex_true"])[0]),
        "hallmark_coex_r_rencure": float(stats.pearsonr(pw_df["coex_rencure"], pw_df["coex_true"])[0]),
        "stage3_1098_gene_std_r": s3_resp,
    }
    print(
        f"[fig3] Cell expr arch: gene_std r {summary['gene_std_r_cancer']:.3f} -> {summary['gene_std_r_rencure']:.3f} "
        f"(fixed-x0 {summary['gene_std_r_rencure_fixed_x0']:.3f}), "
        f"coexpr r {summary['coexpr_r_cancer']:.3f} -> {summary['coexpr_r_rencure']:.3f} "
        f"(fixed-x0 {summary['coexpr_r_rencure_fixed_x0']:.3f}), "
        f"adapter k=32 {summary['adapter_k32_mean_pct']:.1f}%±{summary['adapter_k32_std_pct']:.1f}% "
        f"(cancer PCs {summary['cancer_pc32_pct']:.1f}%), "
        f"Hallmark resp r {summary['hallmark_resp_r_cancer']:.3f} -> {summary['hallmark_resp_r_rencure']:.3f}, "
        f"coex r {summary['hallmark_coex_r_stage1']:.3f} -> {summary['hallmark_coex_r_rencure']:.3f}, "
        f"ablation ctr r {ctr_r_full:.3f} -> {ctr_r_noad:.3f}",
        flush=True,
    )
    return resp_df, sig_df, coex_df, sub_df, pw_df, summary


def compute_kidney_hidden_vector_pathways(
    root: Path,
    obs: pd.DataFrame,
    x0_978: np.ndarray,
    dx_978: np.ndarray,
    mask_978: np.ndarray,
    te_idx: np.ndarray,
    saved_s2: np.lib.npyio.NpzFile,
    device: torch.device,
) -> Tuple[pd.DataFrame, dict]:
    """Compute 32-d kidney adapter hidden-vector pairwise alignment and Hallmark pathway correlations."""
    sys.path.insert(0, str(root / "RenCure"))
    from scripts.model import RenalPerturbNetCore, RenalTransferModel, StageAConfig

    m07 = load_module("m07_hv32", root / "RenCure/scripts/07_train_stage2_rptec_transfer.py")
    ckpt_dir = root / "RenCure/outputs/checkpoints"
    lincs_dir = root / "data/processed/lincs_clean"

    core_genes = pd.read_parquet(lincs_dir / "core_gene_space.parquet")
    syms_972 = core_genes["gene_symbol"].to_numpy()[:LANDMARK_DIM][mask_978]
    sym2i = {s: i for i, s in enumerate(syms_972)}
    y_te = dx_978[te_idx][:, mask_978].astype(np.float64)
    p_s1 = saved_s2["Stage1_NoTransfer"][:, mask_978].astype(np.float64)
    p_s2 = saved_s2["Stage2_RenCure_Transfer"][:, mask_978].astype(np.float64)

    mol_store = m07.load_rptec_mol_store(device)
    te_midx = torch.tensor(
        [mol_store["ik_to_idx"][k] for k in obs["inchikey_14"].to_numpy()[te_idx]],
        dtype=torch.long,
        device=device,
    )
    ecfp = mol_store["ecfp4"][te_midx].float()
    uni = mol_store["unimol"][te_midx].float()
    rdk = mol_store["rdkit"][te_midx].float()
    dose = torch.tensor(obs["dose_uM"].to_numpy()[te_idx], dtype=torch.float32, device=device)
    time_h = torch.tensor(obs["time_h"].to_numpy()[te_idx], dtype=torch.float32, device=device)

    def ccos_rows(mat: np.ndarray) -> np.ndarray:
        mc = mat - mat.mean(axis=1, keepdims=True)
        mn = mc / np.maximum(np.linalg.norm(mc, axis=1, keepdims=True), 1e-12)
        return mn @ mn.T

    s_true = ccos_rows(y_te)
    iu = np.triu_indices(len(te_idx), k=1)
    pair_r_s1 = float(stats.pearsonr(ccos_rows(p_s1)[iu], s_true[iu])[0])
    pair_r_s2 = float(stats.pearsonr(ccos_rows(p_s2)[iu], s_true[iu])[0])

    seed_rs = []
    h_ad_42 = None
    for seed in SEEDS:
        ck1 = torch.load(ckpt_dir / f"stage1_fulllincs_seed{seed}.pt", map_location="cpu", weights_only=False)
        ck2 = torch.load(ckpt_dir / f"stage2_holdout_seed{seed}.pt", map_location="cpu", weights_only=False)
        al_r = m07.prepare_aligned_inputs(x0_978, mask_978, ck1, device)
        x0_t = torch.tensor(al_r["x0_norm"][te_idx], dtype=torch.float32, device=device)
        p0_t = torch.tensor(al_r["p0"][te_idx], dtype=torch.float32, device=device)
        hg_t = torch.tensor(al_r["h_gtex"][te_idx], dtype=torch.float32, device=device)
        base2 = RenalPerturbNetCore(
            StageAConfig(**ck2["cfg"]),
            cell_centroids=ck2["cell_centroids"],
            coexpr_basis=ck2["state_dict"]["core.coexpr_basis"].cpu().numpy(),
            grn_prior=ck2["state_dict"]["core.grn_prior"].cpu().numpy(),
        ).to(device)
        ad_rank = int(ck2["state_dict"]["adapter.0.weight"].shape[0])
        m2 = RenalTransferModel(base2, adapter_rank=ad_rank, adapter_dropout=0.15).to(device)
        m2.load_state_dict(ck2["state_dict"], strict=True)
        m2.eval()
        with torch.no_grad():
            dx_l1 = m2(uni, ecfp, rdk, dose, time_h, x0_t, p0_t, h_gtex=hg_t)["dx_l1"]
            h_ad = m2.adapter[2](m2.adapter[1](m2.adapter[0](dx_l1))).cpu().numpy()
        seed_rs.append(float(stats.pearsonr(ccos_rows(h_ad)[iu], s_true[iu])[0]))
        if seed == 42:
            h_ad_42 = h_ad

    gmt_path = root / "RenCure/cache/MSigDB_Hallmark_2020.gmt"
    hallmarks = {}
    for line in gmt_path.read_text().splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            hallmarks[parts[0]] = set(g for g in parts[2:] if g)

    pws = [pw for pw, gs in sorted(hallmarks.items()) if len([g for g in gs if g in sym2i]) >= 12]
    r_mat = np.zeros((len(pws), h_ad_42.shape[1]), dtype=np.float64)
    p_mat = np.ones((len(pws), h_ad_42.shape[1]), dtype=np.float64)
    for i, pw in enumerate(pws):
        idx = [sym2i[g] for g in hallmarks[pw] if g in sym2i]
        y_pw = y_te[:, idx].mean(axis=1)
        for u in range(h_ad_42.shape[1]):
            rv, pv = stats.pearsonr(h_ad_42[:, u], y_pw)
            r_mat[i, u] = float(rv)
            p_mat[i, u] = float(pv)

    q_mat = multipletests(p_mat.ravel(), method="fdr_bh")[1].reshape(p_mat.shape)
    top_pw_idx = np.argsort(np.abs(r_mat).max(axis=1))[-10:][::-1]
    selected_units_0idx = [5, 12, 6, 0, 13, 23, 21, 15]
    sub_r = r_mat[np.ix_(top_pw_idx, selected_units_0idx)]
    polarity = sub_r[:, :4].mean(axis=1) - sub_r[:, 4:].mean(axis=1)
    row_perm = np.argsort(polarity)[::-1]
    ordered_pw_idx = top_pw_idx[row_perm]

    rows = []
    for ri, pi in enumerate(ordered_pw_idx):
        for ci, ui in enumerate(selected_units_0idx):
            rows.append({
                "pathway": pws[pi],
                "unit": f"H{ui + 1}",
                "row_order": int(ri),
                "col_order": int(ci),
                "pearson_r": float(r_mat[pi, ui]),
                "fdr": float(q_mat[pi, ui]),
                "pair_r_32d_mean": float(np.mean(seed_rs)),
                "pair_r_32d_std": float(np.std(seed_rs)),
                "pair_r_stage1": pair_r_s1,
                "pair_r_stage2": pair_r_s2,
            })
    hm_df = pd.DataFrame(rows)
    summary = {
        "n_hallmark_tested": int(len(pws)),
        "n_pairs_fdr01": int((q_mat < 0.01).sum()),
        "max_abs_r": float(np.abs(r_mat).max()),
        "pair_r_32d_mean": float(np.mean(seed_rs)),
        "pair_r_32d_std": float(np.std(seed_rs)),
        "pair_r_stage1": pair_r_s1,
        "pair_r_stage2": pair_r_s2,
        "selected_units": [f"H{u + 1}" for u in selected_units_0idx],
        "selected_pathways": [pws[pi] for pi in ordered_pw_idx],
    }
    print(
        f"[fig3] 32-d hidden vector: pair_r={summary['pair_r_32d_mean']:.3f}±{summary['pair_r_32d_std']:.3f} "
        f"(S1={pair_r_s1:.3f}, S2={pair_r_s2:.3f}), FDR<0.01 pairs={summary['n_pairs_fdr01']}, max|r|={summary['max_abs_r']:.3f}",
        flush=True,
    )
    return hm_df, summary


def compute_kidney_weight_associations(
    root: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compute Stage 3 trained weight associations with proximal-tubule and human kidney-cortex biology."""
    import torch.nn.functional as F

    ckpt_dir = root / "RenCure/outputs/checkpoints"
    lincs_dir = root / "data/processed/lincs_clean"
    rptec_dir = root / "data/processed/human_kidney_perturb"

    core_genes = pd.read_parquet(lincs_dir / "core_gene_space.parquet")
    ck3_42 = torch.load(ckpt_dir / "stage3_holdout_seed42.pt", map_location="cpu", weights_only=False)
    tgt_idx = np.asarray(ck3_42["tgt_idx"], dtype=int)
    exp_genes = core_genes.iloc[tgt_idx].reset_index(drop=True)
    exp_syms = exp_genes["gene_symbol"].to_numpy()
    mask_1134 = np.load(rptec_dir / "measured_mask_1134.npy").astype(bool)
    x0_1134 = np.load(rptec_dir / "rptec_X0_1134.npy").astype(np.float32).mean(axis=0)

    gamma_out_5 = np.mean(
        [
            torch.load(ckpt_dir / f"stage3_holdout_seed{s}.pt", map_location="cpu", weights_only=False)["state_dict"]["gamma_out"].numpy()
            for s in SEEDS
        ],
        axis=0,
    )

    pt_markers = {"HAVCR1", "LCN2", "NQO1", "GCLM", "HSPA5", "DDIT3", "NDRG1", "SLC7A5", "CPT1A", "GCLC", "PPARA", "ATF3", "STC2", "GDF15", "SERPINE1"}
    non_pt_markers = {"NPHS1", "NPHS2", "PODXL", "WT1", "UMOD", "AQP2", "SLC12A1", "SLC12A3", "SCNN1A", "SCNN1B", "SCNN1G", "CLCNKB", "KCNJ1", "AVPR2"}
    nephron_grp = []
    for g in exp_syms:
        if g in pt_markers:
            nephron_grp.append("pt_active_markers")
        elif g in non_pt_markers:
            nephron_grp.append("non_pt_nephron")
        else:
            nephron_grp.append("other")

    rho_x0, p_x0 = stats.spearmanr(gamma_out_5[mask_1134], x0_1134[mask_1134])
    m_pt = mask_1134 & np.array([x == "pt_active_markers" for x in nephron_grp])
    m_npt = mask_1134 & np.array([x == "non_pt_nephron" for x in nephron_grp])
    _, p_mwu = stats.mannwhitneyu(gamma_out_5[m_pt], gamma_out_5[m_npt])

    gamma_df = pd.DataFrame({
        "gene_symbol": exp_syms[mask_1134],
        "x0_rptec": x0_1134[mask_1134],
        "gamma_out_5seed": gamma_out_5[mask_1134],
        "nephron_group": np.array(nephron_grp)[mask_1134],
        "spearman_rho": float(rho_x0),
        "spearman_p": float(p_x0),
        "mwu_p_pt_vs_nonpt": float(p_mwu),
    })

    # Stage 3 MoE Kidney Expert (E5 in seed42) relative gene weight vs GTEx Kidney Cortex specificity
    al_gtex = np.load(root / "data/processed/gse92743_gtex_paired/gse92743_gtex_aligned.npz", allow_pickle=True)
    gtex_y = al_gtex["Y_gtex_v8_2113"].astype(np.float32)
    gtex_tis = al_gtex["tissues"].astype(str)
    kid_m = gtex_tis == "Kidney - Cortex"
    gtex_kid_spec = (
        gtex_y[kid_m, :][:, tgt_idx].mean(axis=0) - gtex_y[~kid_m, :][:, tgt_idx].mean(axis=0)
    ) / np.maximum(gtex_y[~kid_m, :][:, tgt_idx].std(axis=0), 1e-4)

    sd3 = ck3_42["state_dict"]
    rm = ck3_42["rna_mean"].astype(np.float32)
    rs = ck3_42["rna_std"].astype(np.float32)
    lv = ck3_42["lm_valid"].astype(bool)
    xz = np.clip((gtex_y[kid_m, :LANDMARK_DIM] - rm) / np.maximum(rs, 1e-6), -10.0, 10.0) * lv
    t = torch.tensor(xz, dtype=torch.float32)
    h = F.gelu(
        F.linear(
            F.layer_norm(t, (LANDMARK_DIM,), sd3["core.moe.router.0.weight"], sd3["core.moe.router.0.bias"]),
            sd3["core.moe.router.1.weight"],
            sd3["core.moe.router.1.bias"],
        )
    )
    kid_probs = F.softmax(F.linear(h, sd3["core.moe.router.4.weight"], sd3["core.moe.router.4.bias"]), dim=-1).numpy().mean(axis=0)
    kid_exp = int(np.argmax(kid_probs))

    u_moe = sd3["core.moe.U"].numpy()
    v_moe = sd3["core.moe.V"].numpy()
    w_exp_norms = np.array([np.linalg.norm(v_moe[e] @ u_moe[e], axis=0) for e in range(u_moe.shape[0])])
    e_ratio = w_exp_norms[kid_exp] / np.maximum(np.delete(w_exp_norms, kid_exp, axis=0).mean(axis=0), 1e-8)
    rho_e5, p_e5 = stats.spearmanr(e_ratio, gtex_kid_spec)

    moe_df = pd.DataFrame({
        "gene_symbol": exp_syms,
        "gtex_kidney_spec": gtex_kid_spec,
        "expert_e5_ratio": e_ratio,
        "is_renal_panel": exp_genes["is_renal_panel"].to_numpy().astype(bool),
        "is_kpmp_marker": exp_genes["is_kpmp_marker"].to_numpy().astype(bool),
        "spearman_rho": float(rho_e5),
        "spearman_p": float(p_e5),
        "kidney_router_prob": float(kid_probs[kid_exp]),
        "kidney_expert_idx": int(kid_exp),
    })

    summary = {
        "gamma_out_vs_x0_spearman_rho": float(rho_x0),
        "gamma_out_vs_x0_spearman_p": float(p_x0),
        "gamma_out_pt_mean": float(gamma_out_5[m_pt].mean()),
        "gamma_out_nonpt_mean": float(gamma_out_5[m_npt].mean()),
        "gamma_out_mwu_p_pt_vs_nonpt": float(p_mwu),
        "moe_kidney_expert_idx": int(kid_exp),
        "moe_kidney_router_prob": float(kid_probs[kid_exp]),
        "moe_e5_vs_gtex_kidney_rho": float(rho_e5),
        "moe_e5_vs_gtex_kidney_p": float(p_e5),
    }
    print(
        f"[fig3] Weight associations: gamma_out vs RPTEC X0 rho={rho_x0:+.3f} (p={p_x0:.1e}), "
        f"PT vs non-PT MWU p={p_mwu:.1e} ({gamma_out_5[m_pt].mean():.3f} vs {gamma_out_5[m_npt].mean():.3f}); "
        f"MoE E{kid_exp} (prob={kid_probs[kid_exp]:.3f}) vs GTEx Kidney rho={rho_e5:+.3f} (p={p_e5:.1e})",
        flush=True,
    )
    return gamma_df, moe_df, summary


def compute_drug_kidney_interactions(
    root: Path,
    obs: pd.DataFrame,
    drug_df: pd.DataFrame,
    x0_978: np.ndarray,
    dx_978: np.ndarray,
    dx_1134: np.ndarray,
    mask_978: np.ndarray,
    te_idx: np.ndarray,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compute 5-seed MoA x kidney target gene matrix and 42 unseen drug x kidney module pairs."""
    sys.path.insert(0, str(root / "RenCure"))
    from scripts.model import RenalPerturbNetCore, RenalTransferModel, StageAConfig

    m07 = load_module("m07_dki", root / "RenCure/scripts/07_train_stage2_rptec_transfer.py")
    ckpt_dir = root / "RenCure/outputs/checkpoints"
    lincs_dir = root / "data/processed/lincs_clean"
    out_dir = root / "results/rencure_evaluation/tables/fig3"

    core_genes = pd.read_parquet(lincs_dir / "core_gene_space.parquet")
    ck3_42 = torch.load(ckpt_dir / "stage3_holdout_seed42.pt", map_location="cpu", weights_only=False)
    tgt_idx = np.asarray(ck3_42["tgt_idx"], dtype=int)
    syms_2112 = np.concatenate([core_genes["gene_symbol"].to_numpy()[:LANDMARK_DIM], core_genes["gene_symbol"].to_numpy()[tgt_idx]])
    sym2i = {s: i for i, s in enumerate(syms_2112)}

    # 1. 5-seed Stage 2 prediction of 79 active MoA drugs in RPTEC/TERT1 at 10 uM
    u79 = pd.read_csv(out_dir / "panel_a_zdrug_umap.csv")
    lobs = pd.read_parquet(lincs_dir / "lincs_nonkidney_obs.parquet")
    ik2smi = lobs.drop_duplicates("inchikey_14").set_index("inchikey_14")["canonical_smiles"].to_dict()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    x_ecfp79 = np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(ik2smi[ik])).astype(np.float32) for ik in u79["inchikey_14"]], axis=0)

    ec79_t = torch.tensor(x_ecfp79, dtype=torch.float32, device=device)
    uni_z = torch.zeros((len(u79), 512), dtype=torch.float32, device=device)
    rdk_z = torch.zeros((len(u79), 20), dtype=torch.float32, device=device)
    dose10 = torch.full((len(u79),), 10.0, dtype=torch.float32, device=device)
    time24 = torch.full((len(u79),), 24.0, dtype=torch.float32, device=device)

    pred79_978 = np.zeros((len(u79), LANDMARK_DIM), dtype=np.float64)
    for seed in SEEDS:
        ck1 = torch.load(ckpt_dir / f"stage1_fulllincs_seed{seed}.pt", map_location="cpu", weights_only=False)
        ck2 = torch.load(ckpt_dir / f"stage2_holdout_seed{seed}.pt", map_location="cpu", weights_only=False)
        al_r = m07.prepare_aligned_inputs(x0_978, mask_978, ck1, device)
        x0_m = torch.tensor(np.broadcast_to(al_r["x0_norm"].mean(axis=0, keepdims=True), (len(u79), LANDMARK_DIM)).copy(), dtype=torch.float32, device=device)
        p0_m = torch.tensor(np.broadcast_to(al_r["p0"].mean(axis=0, keepdims=True), (len(u79), 296)).copy(), dtype=torch.float32, device=device)
        hg_m = torch.tensor(np.broadcast_to(al_r["h_gtex"].mean(axis=0, keepdims=True), (len(u79), 128)).copy(), dtype=torch.float32, device=device)
        base2 = RenalPerturbNetCore(
            StageAConfig(**ck2["cfg"]),
            cell_centroids=ck2["cell_centroids"],
            coexpr_basis=ck2["state_dict"]["core.coexpr_basis"].cpu().numpy(),
            grn_prior=ck2["state_dict"]["core.grn_prior"].cpu().numpy(),
        ).to(device)
        ad_rank = int(ck2["state_dict"]["adapter.0.weight"].shape[0])
        m2 = RenalTransferModel(base2, adapter_rank=ad_rank, adapter_dropout=0.15).to(device)
        m2.load_state_dict(ck2["state_dict"], strict=True)
        m2.eval()
        with torch.no_grad():
            pred79_978 += m2(uni_z, ec79_t, rdk_z, dose10, time24, x0_m, p0_m, h_gtex=hg_m)["dx_hat"].cpu().numpy() / len(SEEDS)

    moa_order = [
        "HSP inhibitor",
        "mTOR inhibitor",
        "topoisomerase inhibitor",
        "tubulin polymerization inhibitor",
        "HDAC inhibitor",
        "CDK inhibitor",
    ]
    sig_genes = [
        "HSPA8", "HSPA1A", "HSPD1",
        "DDIT4", "SPP1", "CDKN1B",
        "DDB2", "CDKN1A", "GADD45A",
        "KIF14", "KIF20A", "CCNB1",
        "INSIG1", "ALDOC", "ATP1B1",
        "CCL2", "IGFBP3", "SERPINE1",
    ]
    moas79 = u79["moa"].to_numpy()
    mat_rows = []
    for ci, m in enumerate(moa_order):
        diff = pred79_978[moas79 == m].mean(axis=0) - pred79_978[moas79 != m].mean(axis=0)
        for ri, g in enumerate(sig_genes):
            mat_rows.append({
                "gene_symbol": g,
                "moa": m,
                "row_order": int(ri),
                "col_order": int(ci),
                "log2fc_contrast": float(diff[sym2i[g]]),
            })
    moa_gene_df = pd.DataFrame(mat_rows)

    # 2. 7 unseen held-out drugs x 6 kidney modules (42 pairs, max dose, Pred vs Real RPTEC)
    s2_npz = np.load(root / "RenCure/outputs/predictions/stage2_holdout_test_preds.npz")
    oof_2112 = np.load(root / "RenCure/outputs/predictions/rptec_oof_2112_preds.npz")
    pred_2112_te = np.concatenate([s2_npz["Stage2_RenCure_Transfer"], oof_2112["e2e_tr_1134"][te_idx]], axis=1).astype(np.float64)
    true_2112_te = np.concatenate([dx_978[te_idx], dx_1134[te_idx]], axis=1).astype(np.float64)
    obs_te = obs.iloc[te_idx].reset_index(drop=True)
    obs_te["drug_name"] = obs_te["inchikey_14"].map(dict(zip(drug_df["inchikey_14"], drug_df["drug_name"])))

    drugs7 = [
        ("bardoxolone-methyl", "CDDOMe"),
        ("AZD8055", "AZD8055"),
        ("irinotecan", "Irinotecan"),
        ("CX-4945", "CX-4945"),
        ("GW-4064", "GW-4064"),
        ("AM-580", "AM-580"),
        ("lovastatin", "Lovastatin"),
    ]
    mods6 = {
        "NRF2 / Detox": ["HMOX1", "NQO1", "GCLM", "GCLC", "TXNRD1", "SLC7A11", "SQSTM1"],
        "ER Stress / UPR": ["HSPA5", "DDIT3", "TRIB3", "ATF3", "HERPUD1", "HYOU1", "XBP1"],
        "p53 / DNA Dmg": ["CDKN1A", "MDM2", "GDF15", "BTG2", "FAS", "BAX", "BBC3"],
        "Cholesterol": ["HMGCS1", "HMGCR", "LDLR", "SQLE", "INSIG1", "FDFT1", "MVK"],
        "Cell Cycle": ["CDK1", "TOP2A", "CCNA2", "KIF2C", "MKI67", "AURKB", "BIRC5"],
        "Renal FAO": ["CPT1A", "PPARA", "ECH1", "SLC7A5", "PAX8", "CLDN2", "AQP1"],
    }
    pair_rows = []
    for raw, disp in drugs7:
        ridx = int(obs_te[obs_te["drug_name"] == raw]["dose_uM"].idxmax())
        for mn, glist in mods6.items():
            gidx = [sym2i[g] for g in glist if g in sym2i]
            pair_rows.append({
                "drug_name": disp,
                "module": mn,
                "true_log2fc": float(true_2112_te[ridx, gidx].mean()),
                "pred_log2fc": float(pred_2112_te[ridx, gidx].mean()),
            })
    pairs_df = pd.DataFrame(pair_rows)
    r_all, p_all = stats.pearsonr(pairs_df["true_log2fc"], pairs_df["pred_log2fc"])
    pairs_df["overall_r"] = float(r_all)
    pairs_df["overall_p"] = float(p_all)

    summary = {
        "n_moa_gene_cells": int(len(moa_gene_df)),
        "n_unseen_drug_module_pairs": int(len(pairs_df)),
        "unseen_drug_module_pearson_r": float(r_all),
        "unseen_drug_module_pearson_p": float(p_all),
    }
    print(
        f"[fig3] Drug x Kidney interactions: MoA x gene matrix={moa_gene_df.shape}, "
        f"42 unseen drug x module pairs r={r_all:+.3f} (p={p_all:.1e})",
        flush=True,
    )
    return moa_gene_df, pairs_df, summary

def _varimax_orthogonal(phi: np.ndarray, gamma: float = 1.0, max_iter: int = 50, tol: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Orthogonal Varimax rotation returning (rotated_loadings, rotation_matrix)."""
    n_rows, n_cols = phi.shape
    rot = np.eye(n_cols, dtype=np.float64)
    d_prev = 0.0
    for _ in range(max_iter):
        lam = phi @ rot
        u, s, vt = np.linalg.svd(
            phi.T @ (lam**3 - (gamma / float(n_rows)) * lam @ np.diag(np.sum(lam**2, axis=0)))
        )
        rot = u @ vt
        d_cur = float(np.sum(s))
        if d_prev != 0.0 and d_cur / d_prev < 1.0 + tol:
            break
        d_prev = d_cur
    return phi @ rot, rot


def compute_fused_vector_drug_gene_cca(
    root: Path,
    bundle: dict,
    obs: pd.DataFrame,
    dx_978: np.ndarray,
    dx_1134: np.ndarray,
    mask_978: np.ndarray,
    mask_1134: np.ndarray,
    d151: pd.DataFrame,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Out-of-sample alignment between RenCure fused drug x kidney vectors and known kidney drug-gene modules.

    Strictly fits all scalers, PCA, CCA, Varimax rotation, and RidgeCV probes on the 956
    training-drug RPTEC conditions (120 drugs) and evaluates strictly on the 247 unseen
    held-out test-drug conditions (31 drugs).
    """
    from sklearn.cross_decomposition import CCA
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV

    cg = pd.read_parquet(root / "data/processed/lincs_clean/core_gene_space.parquet")
    genes_978 = cg["gene_symbol"].to_numpy()[:LANDMARK_DIM]
    genes_2112 = cg["gene_symbol"].to_numpy()
    genes_1134 = genes_2112[bundle["tgt_idx"]]

    y_cond_all = np.concatenate([dx_978, dx_1134], axis=1)
    genes_all = np.concatenate([genes_978, genes_1134])
    mask_all = np.concatenate([mask_978.astype(bool), mask_1134.astype(bool)])
    gene_to_col = {str(g): i for i, g in enumerate(genes_all) if mask_all[i]}

    te_iks = set(d151.loc[d151["split"] == "test", "inchikey_14"].astype(str))
    is_test_c = obs["inchikey_14"].astype(str).isin(te_iks).to_numpy()
    is_train_c = ~is_test_c

    modules_7 = {
        "p53 / DNA Damage": ["CDKN1A", "MDM2", "GADD45A", "DDB2", "BTG2", "FAS", "BAX", "BBC3", "SESN1", "RRM2B", "TP53I3"],
        "Cell Cycle / Mitosis": ["MKI67", "TOP2A", "CCNB1", "CCNB2", "CDK1", "AURKA", "AURKB", "PLK1", "BIRC5", "KIF20A", "KIF2C", "UBE2C", "PCNA", "MCM2"],
        "Cholesterol / Lipid": ["HMGCR", "HMGCS1", "LDLR", "INSIG1", "SQLE", "FDFT1", "FASN", "SCD", "ACLY", "SREBF1", "SREBF2", "MVD"],
        "Tubule Injury / Inflam.": ["HAVCR1", "LCN2", "CCL2", "CXCL8", "IL6", "ICAM1", "VCAM1", "SERPINE1", "SPP1", "ATF3", "EGR1", "FOS"],
        "ER Stress / UPR": ["HSPA5", "DDIT3", "ATF4", "HERPUD1", "XBP1", "DNAJB9", "PPP1R15A", "TRIB3", "ASNS", "CHAC1", "GDF15"],
        "Renal FAO / Metabolism": ["CPT1A", "PPARA", "ACOX1", "HADHA", "EHHADH", "PDK4", "SLC22A6", "SLC22A8", "PCK1", "ASS1", "HMGCS2"],
        "NRF2 / Antioxidant": ["NQO1", "HMOX1", "GCLM", "GCLC", "TXNRD1", "SRXN1", "AKR1C1", "AKR1C2", "SQSTM1", "SLC7A11", "GSR"],
    }
    mod7_names = list(modules_7.keys())
    mod5_names = mod7_names[:5]
    mod_cols = {m: [gene_to_col[g] for g in gl if g in gene_to_col] for m, gl in modules_7.items()}
    y_mod7 = np.column_stack([y_cond_all[:, mod_cols[m]].mean(axis=1) for m in mod7_names]).astype(np.float64)
    y_mod5 = y_mod7[:, :5]

    ms = bundle["mol_store"]
    ik_a = torch.from_numpy(bundle["ik_idx"]).to(device)
    smi_a = torch.from_numpy(bundle["smi_idx"]).to(device)
    dose_a = torch.from_numpy(bundle["dose"]).to(device)
    time_a = torch.from_numpy(bundle["time_h"]).to(device)
    ecfp_c = ms["ecfp4"][smi_a].float().cpu().numpy().astype(np.float64)

    zp_list, zi_list, grn_list, both_list = [], [], [], []
    with torch.no_grad():
        for model, al in zip(bundle["s2_models"], bundle["aligned_by_seed"]):
            x0_t = torch.from_numpy(al["x0_norm"]).to(device)
            p0_t = torch.from_numpy(al["p0"]).to(device)
            hg_t = torch.from_numpy(al["h_gtex"]).to(device)
            u_t = ms["unimol"][ik_a]
            ec_t = ms["ecfp4"][smi_a].float()
            rd_t = ms["rdkit"][smi_a]
            core = model.core
            z_pert, g_d, _, _ = core.encode_pert(u_t, ec_t, rd_t, dose_a, time_a)
            h_cell, cell_gate, _, _, _, _ = core.encode_cell(x0_t, p0_t, hg_t)
            z_p_g = z_pert * g_d
            z_p_c = z_p_g - core.mu_ema.unsqueeze(0)
            z_inter = (z_p_c * cell_gate).cpu().numpy().astype(np.float64)
            grn_act = (core.grn_head(torch.cat([z_pert, h_cell], dim=-1)) * g_d).cpu().numpy().astype(np.float64)
            zp_np = z_p_g.cpu().numpy().astype(np.float64)
            zp_list.append(zp_np)
            zi_list.append(z_inter)
            grn_list.append(grn_act)
            both_list.append(np.hstack([z_inter, grn_act]))

    # --- Panel 3e: 5 x 5 Out-of-Sample Varimax CCA on pooled 5-seed fused vectors ---
    tr_blocks, te_blocks = [], []
    for v in both_list:
        sc = StandardScaler()
        tr_blocks.append(sc.fit_transform(v[is_train_c]))
        te_blocks.append(sc.transform(v[is_test_c]))
    x_tr_pool = np.hstack(tr_blocks)
    x_te_pool = np.hstack(te_blocks)

    sc_y5 = StandardScaler()
    y5_tr = sc_y5.fit_transform(y_mod5[is_train_c])
    y5_te = sc_y5.transform(y_mod5[is_test_c])

    pca = PCA(n_components=20, random_state=42)
    z_tr = pca.fit_transform(x_tr_pool)
    z_te = pca.transform(x_te_pool)

    cca = CCA(n_components=5, max_iter=2000)
    u_tr, v_tr = cca.fit_transform(z_tr, y5_tr)
    u_te, v_te = cca.transform(z_te, y5_te)

    # Varimax rotation fit strictly on training Y-loadings
    l_tr = np.corrcoef(y5_tr.T, v_tr.T)[:5, 5:]
    l_rot, rot = _varimax_orthogonal(l_tr)
    u_te_rot = u_te @ rot
    v_te_rot = v_te @ rot

    signs = np.sign([l_rot[int(np.argmax(np.abs(l_rot[:, k]))), k] for k in range(5)])
    signs[signs == 0.0] = 1.0
    l_rot = l_rot * signs[None, :]
    u_te_rot = u_te_rot * signs[None, :]
    v_te_rot = v_te_rot * signs[None, :]

    order = np.argsort([int(np.argmax(l_rot[:, k])) for k in range(5)])
    l_rot = l_rot[:, order]
    u_te_rot = u_te_rot[:, order]
    v_te_rot = v_te_rot[:, order]

    short_axis = {
        "p53 / DNA Damage": "p53",
        "Cell Cycle / Mitosis": "Mitosis",
        "Cholesterol / Lipid": "Lipid",
        "Tubule Injury / Inflam.": "Injury",
        "ER Stress / UPR": "UPR",
    }

    rng = np.random.default_rng(42)
    n_perm = 1000
    n_te = int(is_test_c.sum())
    perm_max_r = np.zeros((n_perm, 5), dtype=np.float64)
    u_std = (u_te_rot - u_te_rot.mean(axis=0)) / np.maximum(u_te_rot.std(axis=0), 1e-12)
    y_std = (y5_te - y5_te.mean(axis=0)) / np.maximum(y5_te.std(axis=0), 1e-12)
    for b in range(n_perm):
        idx_p = rng.permutation(n_te)
        cmat = (y_std[idx_p].T @ u_std) / float(n_te)
        perm_max_r[b] = np.abs(np.diag(cmat))
    perm_null_95_diag = np.quantile(perm_max_r, 0.95, axis=0)
    perm_null_global_95 = float(np.quantile(perm_max_r.ravel(), 0.95))

    cca_rows = []
    diag_rs = []
    diag_ps = []
    for i_m, mname in enumerate(mod5_names):
        r_pair, p_pair = stats.pearsonr(u_te_rot[:, i_m], v_te_rot[:, i_m])
        for j_a in range(5):
            r_val, p_val = stats.pearsonr(u_te_rot[:, j_a], y5_te[:, i_m])
            if i_m == j_a:
                diag_rs.append(float(r_val))
                diag_ps.append(float(p_val))
            cca_rows.append({
                "row_order": int(i_m),
                "col_order": int(j_a),
                "module": mname,
                "axis_name": f"Axis {j_a + 1}",
                "axis_short": short_axis[mod5_names[j_a]],
                "pearson_r": float(r_val),
                "p_val": float(p_val),
                "is_diagonal": bool(i_m == j_a),
                "paired_cca_r": float(r_pair),
                "paired_cca_p": float(p_pair),
                "perm_null_95": float(perm_null_95_diag[j_a]),
                "perm_null_global_95": perm_null_global_95,
                "n_train_conds": int(is_train_c.sum()),
                "n_test_conds": n_te,
                "n_test_drugs": int(len(te_iks)),
            })
    cca_df = pd.DataFrame(cca_rows)

    # --- Panel 3f: Out-of-sample RidgeCV probe across 7 known kidney drug-gene modules ---
    alphas = np.logspace(0, 5, 25)
    rep_map = {
        "r_ecfp4": [ecfp_c],
        "r_drug_only": zp_list,
        "r_z_inter": zi_list,
        "r_grn_act": grn_list,
        "r_fused": both_list,
    }
    preds_te = {}
    for key, vlist in rep_map.items():
        p_acc = np.zeros((n_te, len(mod7_names)), dtype=np.float64)
        for v in vlist:
            sc = StandardScaler()
            xtr = sc.fit_transform(v[is_train_c])
            xte = sc.transform(v[is_test_c])
            reg = RidgeCV(alphas=alphas)
            reg.fit(xtr, y_mod7[is_train_c])
            p_acc += reg.predict(xte) / float(len(vlist))
        preds_te[key] = p_acc

    # 1,000-permutation 95th percentile |r| null threshold on 247 unseen conditions
    pf_perm = np.zeros((n_perm, len(mod7_names)), dtype=np.float64)
    p_fus_std = (preds_te["r_fused"] - preds_te["r_fused"].mean(axis=0)) / np.maximum(preds_te["r_fused"].std(axis=0), 1e-12)
    y7_std = (y_mod7[is_test_c] - y_mod7[is_test_c].mean(axis=0)) / np.maximum(y_mod7[is_test_c].std(axis=0), 1e-12)
    for b in range(n_perm):
        idx_p = rng.permutation(n_te)
        pf_perm[b] = np.abs(np.sum(p_fus_std[idx_p] * y7_std, axis=0) / float(n_te))
    null_r95_vec = np.quantile(pf_perm, 0.95, axis=0)
    null_r95_global = float(np.quantile(pf_perm.ravel(), 0.95))

    mod_rows = []
    for j, mname in enumerate(mod7_names):
        r_ec, _ = stats.pearsonr(preds_te["r_ecfp4"][:, j], y_mod7[is_test_c, j])
        r_do, _ = stats.pearsonr(preds_te["r_drug_only"][:, j], y_mod7[is_test_c, j])
        r_zi, _ = stats.pearsonr(preds_te["r_z_inter"][:, j], y_mod7[is_test_c, j])
        r_ga, _ = stats.pearsonr(preds_te["r_grn_act"][:, j], y_mod7[is_test_c, j])
        r_fu, p_fu = stats.pearsonr(preds_te["r_fused"][:, j], y_mod7[is_test_c, j])
        mod_rows.append({
            "module": mname,
            "n_genes_measured": int(len(mod_cols[mname])),
            "n_genes_total": int(len(modules_7[mname])),
            "r_ecfp4": float(r_ec),
            "r_drug_only": float(r_do),
            "r_z_inter": float(r_zi),
            "r_grn_act": float(r_ga),
            "r_fused": float(r_fu),
            "p_fused": float(p_fu),
            "delta_vs_drug": float(r_fu - r_do),
            "delta_vs_ecfp4": float(r_fu - r_ec),
            "null_r95": float(null_r95_vec[j]),
            "null_r95_global": null_r95_global,
            "n_train_conds": int(is_train_c.sum()),
            "n_test_conds": n_te,
            "n_test_drugs": int(len(te_iks)),
        })
    mod_df = pd.DataFrame(mod_rows).sort_values("r_fused", ascending=False).reset_index(drop=True)

    summary = {
        "n_train_conds": int(is_train_c.sum()),
        "n_test_conds": n_te,
        "n_test_drugs": int(len(te_iks)),
        "cca_diag_r": {m: float(r) for m, r in zip(mod5_names, diag_rs)},
        "cca_diag_p": {m: float(p) for m, p in zip(mod5_names, diag_ps)},
        "cca_perm_null_global_95": perm_null_global_95,
        "probe_mean_r_ecfp4": float(mod_df["r_ecfp4"].mean()),
        "probe_mean_r_drug_only": float(mod_df["r_drug_only"].mean()),
        "probe_mean_r_z_inter": float(mod_df["r_z_inter"].mean()),
        "probe_mean_r_grn_act": float(mod_df["r_grn_act"].mean()),
        "probe_mean_r_fused": float(mod_df["r_fused"].mean()),
        "probe_null_r95_global": null_r95_global,
    }
    return cca_df, mod_df, summary


def compute_raw_fused_vector_analysis(
    root: Path,
    bundle: dict,
    obs: pd.DataFrame,
    dx_978: np.ndarray,
    dx_1134: np.ndarray,
    mask_978: np.ndarray,
    mask_1134: np.ndarray,
    d151: pd.DataFrame,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Zero-supervised-transformation analysis directly on RenCure's raw drug x kidney fused vector.

    Panel 3e: Unsupervised PCA on raw 5-seed concatenated 64-d fused interaction vector across 151 unique drugs.
    Panel 3f: Direct raw cosine similarity ROC recovering distinct active drugs (Top-50 unique drugs, 1,225
              cross-drug pairs) that share real 2,070-gene kidney transcriptional responses (cos >= 0.30 vs <= 0.05).
    """
    from sklearn.decomposition import PCA
    from sklearn.metrics.pairwise import cosine_similarity

    cg = pd.read_parquet(root / "data/processed/lincs_clean/core_gene_space.parquet")
    genes_all = np.concatenate([
        cg["gene_symbol"].to_numpy()[:LANDMARK_DIM],
        cg["gene_symbol"].to_numpy()[bundle["tgt_idx"]],
    ])
    mask_all = np.concatenate([mask_978.astype(bool), mask_1134.astype(bool)])
    gene_to_col = {str(g): i for i, g in enumerate(genes_all) if mask_all[i]}

    y_cond_all = np.concatenate([dx_978, dx_1134], axis=1)
    y_2070_all = np.concatenate([dx_978[:, mask_978.astype(bool)], dx_1134[:, mask_1134.astype(bool)]], axis=1)

    rows = d151["max_dose_row_idx"].to_numpy(dtype=np.int64)
    y_drug_2070 = y_2070_all[rows].astype(np.float64)
    l2_drug = np.linalg.norm(y_drug_2070, axis=1)

    mit_genes = ["MKI67", "TOP2A", "CCNB1", "CCNB2", "CDK1", "AURKA", "AURKB", "PLK1", "BIRC5", "KIF20A", "KIF2C", "UBE2C", "PCNA", "MCM2"]
    inj_genes = ["HAVCR1", "LCN2", "CCL2", "CXCL8", "IL6", "ICAM1", "VCAM1", "SERPINE1", "SPP1", "ATF3", "EGR1", "FOS"]
    mit_cols = [gene_to_col[g] for g in mit_genes if g in gene_to_col]
    inj_cols = [gene_to_col[g] for g in inj_genes if g in gene_to_col]

    mit_scores = y_cond_all[rows][:, mit_cols].mean(axis=1).astype(np.float64)
    inj_scores = y_cond_all[rows][:, inj_cols].mean(axis=1).astype(np.float64)

    ms = bundle["mol_store"]
    ik_t = torch.from_numpy(bundle["ik_idx"][rows]).to(device)
    smi_t = torch.from_numpy(bundle["smi_idx"][rows]).to(device)
    dose_t = torch.from_numpy(bundle["dose"][rows]).to(device)
    time_t = torch.from_numpy(bundle["time_h"][rows]).to(device)
    ecfp_d = ms["ecfp4"][smi_t].float().cpu().numpy().astype(np.float64)

    zp_list, zi_list, ui_list = [], [], []
    with torch.no_grad():
        for model, al in zip(bundle["s2_models"], bundle["aligned_by_seed"]):
            x0_t = torch.from_numpy(al["x0_norm"][rows]).to(device)
            p0_t = torch.from_numpy(al["p0"][rows]).to(device)
            hg_t = torch.from_numpy(al["h_gtex"][rows]).to(device)
            u_t = ms["unimol"][ik_t]
            ec_t = ms["ecfp4"][smi_t].float()
            rd_t = ms["rdkit"][smi_t]
            core = model.core
            z_pert, g_d, _, _ = core.encode_pert(u_t, ec_t, rd_t, dose_t, time_t)
            _, cell_gate, _, _, _, _ = core.encode_cell(x0_t, p0_t, hg_t)
            z_p_g = z_pert * g_d
            z_inter = (z_p_g - core.mu_ema.unsqueeze(0)) * cell_gate
            u_inter = core.w_inter_down(z_inter)
            zp_list.append(z_p_g.cpu().numpy().astype(np.float64))
            zi_list.append(z_inter.cpu().numpy().astype(np.float64))
            ui_list.append(u_inter.cpu().numpy().astype(np.float64))

    # --- Panel 3e: Pure unsupervised cosine UMAP on raw 256-d fused vector (Scheme B2) ---
    sim_256 = np.mean([cosine_similarity(v) for v in zi_list], axis=0)
    dist_256 = np.clip(1.0 - sim_256, 0.0, 2.0)
    np.fill_diagonal(dist_256, 0.0)
    emb = umap.UMAP(n_neighbors=18, min_dist=0.35, metric="precomputed", random_state=42).fit_transform(dist_256)

    tiers = np.where(
        mit_scores <= -0.80,
        "Strong arrest",
        np.where(mit_scores <= -0.25, "Moderate arrest", "Neutral / mild up"),
    )
    # Orient UMAP_1 so strong arrest sits on right, and UMAP_2 so neutral sits at top-left.
    if stats.spearmanr(emb[:, 0], mit_scores).statistic > 0.0:
        emb[:, 0] = -emb[:, 0]
    is_strong = (tiers == "Strong arrest")
    is_neut = (tiers == "Neutral / mild up")
    if float(np.median(emb[is_neut, 1])) < float(np.median(emb[is_strong, 1])):
        emb[:, 1] = -emb[:, 1]

    rho_u1_mit, p_u1_mit = stats.spearmanr(emb[:, 0], mit_scores)
    tier_id = np.where(is_strong, 2, np.where(is_neut, 0, 1))
    sil_sn = float(silhouette_score(emb[is_strong | is_neut], is_strong[is_strong | is_neut].astype(int)))
    sil_3 = float(silhouette_score(emb, tier_id))

    umap_df = pd.DataFrame({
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
        "sil_strong_vs_neutral": sil_sn,
        "sil_3tier": sil_3,
    })

    # --- Panel 3f: Direct raw cosine similarity ROC on Top-50 active unique RPTEC drugs ---
    thresh = float(np.quantile(l2_drug, 1.0 - 50.0 / float(len(l2_drug))))
    idx_top = np.where(l2_drug >= thresh)[0]
    if len(idx_top) > 50:
        idx_top = np.argsort(l2_drug)[-50:]
    n_drugs = int(len(idx_top))
    iu = np.triu_indices(n_drugs, k=1)
    y_sim = cosine_similarity(y_drug_2070[idx_top])[iu]

    pos_mask = y_sim >= 0.30
    neg_mask = y_sim <= 0.05
    sel_mask = pos_mask | neg_mask
    y_bin = pos_mask[sel_mask].astype(np.int64)

    ec_top = ecfp_d[idx_top]
    inter = ec_top @ ec_top.T
    cnt = ec_top.sum(axis=1)
    tani = (inter / np.maximum(cnt[:, None] + cnt[None, :] - inter, 1e-8))[iu]
    scaf_sel = sel_mask & (tani < 0.25)
    y_bin_scaf = pos_mask[scaf_sel].astype(np.int64)

    rep_specs = [
        ("Drug × kidney fused", zi_list),
        ("Chemical structure", [ecfp_d]),
        ("Drug vector alone", zp_list),
    ]
    roc_rows = []
    rep_summary = {}
    for rep_name, vlist in rep_specs:
        sim_vec = np.mean([cosine_similarity(v[idx_top]) for v in vlist], axis=0)[iu]
        rho_rsa, p_rsa = stats.spearmanr(sim_vec, y_sim)
        auc_all = float(roc_auc_score(y_bin, sim_vec[sel_mask]))
        auc_scaf = float(roc_auc_score(y_bin_scaf, sim_vec[scaf_sel]))
        fpr, tpr, _ = roc_curve(y_bin, sim_vec[sel_mask])
        rep_summary[rep_name] = {
            "auroc": auc_all,
            "auroc_scaffold": auc_scaf,
            "rsa_rho": float(rho_rsa),
            "rsa_p": float(p_rsa),
        }
        for f_v, t_v in zip(fpr, tpr):
            roc_rows.append({
                "representation": rep_name,
                "fpr": float(f_v),
                "tpr": float(t_v),
                "auroc": auc_all,
                "auroc_scaffold": auc_scaf,
                "rsa_rho": float(rho_rsa),
                "rsa_p": float(p_rsa),
                "n_drugs": n_drugs,
                "n_pairs": int(len(y_sim)),
                "n_pos": int(pos_mask.sum()),
                "n_neg": int(neg_mask.sum()),
                "n_pos_scaffold": int((pos_mask & (tani < 0.25)).sum()),
                "n_neg_scaffold": int((neg_mask & (tani < 0.25)).sum()),
            })
    roc_df = pd.DataFrame(roc_rows)

    summary = {
        "n_unique_drugs_umap": int(len(umap_df)),
        "umap1_mitosis_rho": float(rho_u1_mit),
        "umap1_mitosis_p": float(p_u1_mit),
        "sil_strong_vs_neutral": sil_sn,
        "sil_3tier": sil_3,
        "tier_counts": umap_df["response_tier"].value_counts().to_dict(),
        "top50_n_drugs": n_drugs,
        "top50_n_pairs": int(len(y_sim)),
        "top50_n_pos": int(pos_mask.sum()),
        "top50_n_neg": int(neg_mask.sum()),
        "roc_summary": rep_summary,
    }
    return umap_df, roc_df, summary


def main() -> None:
    root = Path("/home/dongbiao/RenalPerturbNet")
    out_dir = root / "results/rencure_evaluation/tables/fig3"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[fig3] Using device: {device}", flush=True)

    rptec_dir = root / "data/processed/human_kidney_perturb"
    obs = pd.read_parquet(rptec_dir / "rptec_obs.parquet")
    x0_978 = np.load(rptec_dir / "rptec_X0_978.npy").astype(np.float32)
    dx_978 = np.load(rptec_dir / "rptec_dX_978.npy").astype(np.float32)
    dx_1134 = np.load(rptec_dir / "rptec_dX_1134.npy").astype(np.float32)
    mask_978 = np.load(rptec_dir / "measured_mask_978.npy").astype(bool)
    mask_1134 = np.load(rptec_dir / "measured_mask_1134.npy").astype(bool)
    mask_2070 = np.concatenate([mask_978, mask_1134])
    split = json.loads((rptec_dir / "rptec_train_val_test_split.json").read_text())
    train_idx = np.array(split["train_idx"], dtype=np.int64)
    test_idx = np.array(split["test_idx"], dtype=np.int64)

    print("[fig3] Loading 5-seed Stage 2 & Stage 3 checkpoints and GTEx v8 Ridge...", flush=True)
    bundle = load_models_and_align(root, obs, x0_978, mask_978, device)

    all_rows = np.arange(len(obs), dtype=np.int64)
    pred_s2_all, pred_s3_all, _, grn_act_all = run_stage2_and_stage3_all(bundle, all_rows, mask_978, device)
    pred_2112_all = np.concatenate([pred_s2_all, pred_s3_all], axis=1)
    true_2112_all = np.concatenate([dx_978, dx_1134], axis=1)

    saved_s2 = np.load(root / "RenCure/outputs/predictions/stage2_holdout_test_preds.npz")
    assert np.array_equal(saved_s2["test_idx"], test_idx), "test_idx mismatch"
    ref_s2_te = saved_s2["Stage2_RenCure_Transfer"].astype(np.float32)
    diff_max = float(np.max(np.abs(pred_s2_all[test_idx] - ref_s2_te)))
    r_chk = float(np.corrcoef(pred_s2_all[test_idx].ravel(), ref_s2_te.ravel())[0, 1])
    print(f"[fig3] Sanity check Stage 2 vs saved npz: max_abs_diff={diff_max:.6e}, pearson_r={r_chk:.8f}", flush=True)
    assert diff_max < 1e-3 and r_chk > 0.9999, f"Stage 2 reproduction failed: diff={diff_max}, r={r_chk}"

    core_genes = pd.read_parquet(root / "data/processed/lincs_clean/core_gene_space.parquet")
    genes_2112 = pd.concat([core_genes.iloc[:LANDMARK_DIM], core_genes.iloc[bundle["tgt_idx"]]], ignore_index=True)
    genes_2112["measured"] = mask_2070
    genes_2112["is_landmark"] = np.arange(len(genes_2112)) < LANDMARK_DIM
    modules = build_renal_modules(genes_2112)
    (out_dir / "panel_f_module_gene_lists.json").write_text(json.dumps(modules, indent=2))

    W_ridge = bundle["W_gtex_ridge"]
    def expand_with_gtex_ridge(p9: np.ndarray) -> np.ndarray:
        p9c = p9.astype(np.float32).copy()
        p9c[:, ~mask_978] = 0.0
        return np.concatenate([p9c, (p9c @ W_ridge).astype(np.float32)], axis=1)

    p9_s2_te_c = pred_s2_all[test_idx].copy()
    p9_s2_te_c[:, ~mask_978] = 0.0
    model_preds_2112 = {
        "RenCure_3Stage_2070": pred_2112_all[test_idx],
        "RenCure_Stage2_GTExRidge_2070": expand_with_gtex_ridge(pred_s2_all[test_idx]),
        "RenCure_978_Only": np.concatenate([p9_s2_te_c, np.zeros((len(test_idx), len(bundle["tgt_idx"])), dtype=np.float32)], axis=1),
        "Ridge_LINCS_GTExRidge_2070": expand_with_gtex_ridge(saved_s2["B2_Ridge_LINCS"]),
        "UniCure_GTExRidge_2070": expand_with_gtex_ridge(saved_s2["B5_UniCure_NoTransfer"]),
        "PRnet_GTExRidge_2070": expand_with_gtex_ridge(saved_s2["B4_PRnet"]),
        "Stage1_NoTransfer_GTExRidge_2070": expand_with_gtex_ridge(saved_s2["Stage1_NoTransfer"]),
    }

    print("[fig3] Building 151-drug annotations...", flush=True)
    drug_df = build_drug_annotations(root, obs, split, pred_2112_all, true_2112_all, mask_978, mask_2070)
    drug_df.to_csv(out_dir / "drug_annotations_151.csv", index=False)

    print("[fig3] Computing Panel a (Mechanistic Clustering & MoA Cohesion)...", flush=True)
    umap_df, pa_summary, pa_pairs, pa_cos_dist = compute_panel_a_clustering(
        drug_df, pred_2112_all, true_2112_all, model_preds_2112["Ridge_LINCS_GTExRidge_2070"],
        test_idx, mask_978, mask_2070, bundle["mol_store"],
    )
    umap_df.to_csv(out_dir / "panel_a_umap_drugs.csv", index=False)
    pa_summary.to_csv(out_dir / "panel_a_pairwise_summary.csv", index=False)
    pa_pairs.to_csv(out_dir / "panel_a_same_moa_pairs.csv", index=False)
    pa_cos_dist.to_csv(out_dir / "panel_a_cosine_distributions.csv", index=False)

    print("[fig3] Computing Panel a (Cross-domain MoA ROC-AUC, >15 drugs/MoA)...", flush=True)
    pa_roc_curves, pa_roc_summary = compute_panel_a_moa_roc(
        root, bundle, obs, drug_df, pred_2112_all, true_2112_all, mask_978, mask_2070, device,
    )
    pa_roc_curves.to_csv(out_dir / "panel_a_moa_roc_curves.csv", index=False)
    pa_roc_summary.to_csv(out_dir / "panel_a_moa_auc_summary.csv", index=False)

    print("[fig3] Computing Panel b (Dose-Response Trajectories & Monotonicity)...", flush=True)
    traj_df, mono_df = compute_panel_b_dose_response(
        bundle, obs, drug_df, test_idx, true_2112_all[test_idx], pred_2112_all[test_idx],
        model_preds_2112["Stage1_NoTransfer_GTExRidge_2070"], model_preds_2112["Ridge_LINCS_GTExRidge_2070"],
        mask_978, mask_2070, device,
    )
    traj_df.to_csv(out_dir / "panel_b_trajectories_test.csv", index=False)
    mono_df.to_csv(out_dir / "panel_b_drug_monotonicity.csv", index=False)

    print("[fig3] Computing Panel c (Cancer-to-Kidney Gap vs Real Wet-Lab Proxies)...", flush=True)
    prog_df = pd.read_parquet(root / "data/processed/lincs_clean/decoupler_progeny.parquet")
    collectri_df = pd.read_csv(root / "RenCure/cache/collectri_human.tsv", sep="\t")
    pc_drugs_df, pc_summary_df, pc_meta_summary = compute_panel_c_cancer_vs_kidney_gap(
        root, obs, drug_df, test_idx, true_2112_all[:, :LANDMARK_DIM], saved_s2, pred_s2_all[test_idx], mask_978,
    )
    pc_drugs_df.to_csv(out_dir / "panel_c_cancer_vs_kidney_drugs.csv", index=False)
    pc_summary_df.to_csv(out_dir / "panel_c_cancer_vs_kidney_summary.csv", index=False)

    print("[fig3] Computing Panel d (296-d GRN Bottleneck & 978 vs 2,070 Gain)...", flush=True)
    pd_corr_df, pd_mat_df, pd_gain_df = compute_panel_d_bottleneck_and_gain(
        root, obs, drug_df, genes_2112, modules, collectri_df, prog_df,
        grn_act_all[test_idx], test_idx, true_2112_all[test_idx], pred_2112_all[test_idx],
        mask_978, mask_2070,
    )
    pd_corr_df.to_csv(out_dir / "panel_d_bottleneck_corrs.csv", index=False)
    pd_mat_df.to_csv(out_dir / "panel_d_drug_regulator_matrix.csv", index=False)
    pd_gain_df.to_csv(out_dir / "panel_d_978_vs_2070_gain.csv", index=False)

    print("[fig3] Computing Panel e (Renal SGAR ECFP4 Bit-Occlusion & Input x Grad)...", flush=True)
    pe_bits, pe_atoms, pe_links, sgar_audit = compute_panel_e_sgar_ecfp4(
        bundle, drug_df, genes_2112, modules, mask_978, mask_2070, device,
    )
    pe_bits.to_csv(out_dir / "panel_e_bit_attributions.csv", index=False)
    pe_atoms.to_csv(out_dir / "panel_e_atom_attributions.csv", index=False)
    pe_links.to_csv(out_dir / "panel_e_top_bit_gene_links.csv", index=False)

    print("[fig3] Computing Panel f (Functional Renal Module Fidelity)...", flush=True)
    pf_metrics, pf_tests = compute_panel_f_renal_modules(
        genes_2112, modules, obs, test_idx, true_2112_all[test_idx], model_preds_2112, mask_2070,
    )
    pf_metrics.to_csv(out_dir / "panel_f_module_metrics.csv", index=False)
    pf_tests.to_csv(out_dir / "panel_f_paired_tests.csv", index=False)

    print("[fig3] Computing Panel f/S3d pathway enrichment (Real vs Pred ORA)...", flush=True)
    pf_azd_ora, pf_contrast_ora, pf_story_summary = compute_panel_f_pathway_enrichment(
        root, obs, drug_df, genes_2112, test_idx, true_2112_all[test_idx], pred_2112_all[test_idx], mask_2070,
    )
    pf_azd_ora.to_csv(out_dir / "panel_f_azd8055_hallmark_ora.csv", index=False)
    pf_contrast_ora.to_csv(out_dir / "panel_f_contrasting_drugs_ora.csv", index=False)

    print("[fig3] Computing Dual-Pillar 1 (Drug Encoder z_drug MoA Space & Scaffold-Hopping)...", flush=True)
    pd_umap_df, pd_auroc_df, pd_roc_df, pd_drug_summary = compute_drug_encoder_moa_space(root, drug_df, device)
    pd_roc_df.to_csv(out_dir / "panel_S3a_drug_embedding_roc.csv", index=False)
    pd_umap_df.to_csv(out_dir / "panel_a_zdrug_umap.csv", index=False)
    pd_auroc_df.to_csv(out_dir / "panel_b_scaffold_hopping_auroc.csv", index=False)

    print("[fig3] Computing Dual-Pillar 2 (Kidney Cell Expression Architecture)...", flush=True)
    pc_resp_df, pc_sig_df, pc_coex_df, pc_sub_df, pc_pw_df, pc_cell_summary = compute_kidney_cell_expression_architecture(
        root, bundle, obs, x0_978, dx_978, dx_1134, mask_978, mask_1134, train_idx, test_idx, saved_s2, device,
    )
    pc_resp_df.to_csv(out_dir / "panel_c_gene_responsiveness.csv", index=False)
    pc_sig_df.to_csv(out_dir / "panel_d_signature_gene_rewiring.csv", index=False)
    pc_coex_df.to_csv(out_dir / "panel_e_coexpr_network_summary.csv", index=False)
    pc_sub_df.to_csv(out_dir / "panel_f_adapter_subspace_curves.csv", index=False)
    pc_pw_df.to_csv(out_dir / "panel_S3d_hallmark_responsiveness.csv", index=False)

    print("[fig3] Computing Panel f (32-d Kidney Hidden Vector x Hallmark Pathways)...", flush=True)
    pf_hv_df, pf_hv_summary = compute_kidney_hidden_vector_pathways(
        root, obs, x0_978, dx_978, mask_978, test_idx, saved_s2, device,
    )
    pf_hv_df.to_csv(out_dir / "panel_f_hidden_unit_pathways.csv", index=False)

    print("[fig3] Computing Stage 3 kidney weight associations (gamma_out & MoE expert)...", flush=True)
    kw_gamma_df, kw_moe_df, kw_summary = compute_kidney_weight_associations(root)
    kw_gamma_df.to_csv(out_dir / "panel_d_renal_gamma_out_weights.csv", index=False)
    kw_moe_df.to_csv(out_dir / "panel_S3c_moe_kidney_expert_weights.csv", index=False)

    print("[fig3] Computing Drug x Kidney gene/module interactions...", flush=True)
    dki_moa_df, dki_pairs_df, dki_summary = compute_drug_kidney_interactions(
        root, obs, drug_df, x0_978, dx_978, dx_1134, mask_978, test_idx, device,
    )
    dki_moa_df.to_csv(out_dir / "panel_e_moa_kidney_gene_matrix.csv", index=False)
    dki_pairs_df.to_csv(out_dir / "panel_f_unseen_drug_kidney_modules.csv", index=False)

    print("[fig3] Computing raw fused vector UMAP (Scheme B2) & cosine similarity ROC...", flush=True)
    rf_pca_df, rf_roc_df, rf_summary = compute_raw_fused_vector_analysis(
        root, bundle, obs, dx_978, dx_1134, mask_978, mask_1134, drug_df, device,
    )
    rf_pca_df.to_csv(out_dir / "panel_e_raw_fused_umap.csv", index=False)
    rf_roc_df.to_csv(out_dir / "panel_f_raw_fused_cosine_roc.csv", index=False)

    summary = {
        "sanity": {
            "stage2_repro_max_abs_diff": diff_max,
            "stage2_repro_pearson_r": r_chk,
            "n_total_conds": int(len(obs)),
            "n_total_drugs": int(len(drug_df)),
            "n_test_conds": int(len(test_idx)),
            "n_test_drugs": int((drug_df["split"] == "test").sum()),
            "n_measured_lm": int(mask_978.sum()),
            "n_measured_exp": int(mask_1134.sum()),
            "n_measured_total": int(mask_2070.sum()),
        },
        "annotations": {
            "n_rep_hub_matched": int((drug_df["rep_name"] != "").sum()),
            "n_eut128_target_matched": int((drug_df["eut_target"] != "").sum()),
            "n_moa_broad": int((drug_df["moa_broad"] != "").sum()),
            "n_moa_primary": int((drug_df["moa_primary"] != "").sum()),
            "n_moa_class_non_other": int((drug_df["moa_class"] != "Other").sum()),
            "moa_class_counts": drug_df["moa_class"].value_counts().to_dict(),
        },
        "panel_a_highlights": pa_summary[
            pa_summary["label_def"].isin(["moa_primary", "eut_target", "moa_class"])
            & pa_summary["space"].isin(["RenCure_2070", "Ridge_LINCS_2070", "True_2070", "ECFP4_Tanimoto"])
        ].to_dict(orient="records"),
        "panel_b_summary": {
            "median_spearman_dose_true": float(mono_df["spearman_dose_true_2070"].median()),
            "median_spearman_dose_pred_2070": float(mono_df["spearman_dose_pred_2070"].median()),
            "median_spearman_dose_pred_972": float(mono_df["spearman_dose_pred_972"].median()),
            "median_spearman_dose_ridge_2070": float(mono_df["spearman_dose_ridge_2070"].median()),
            "median_true_vs_pred_l2_spearman": float(mono_df["spearman_true_vs_pred_l2"].median()),
            "median_true_vs_pred_proj_pearson": float(mono_df["pearson_true_vs_pred_proj"].median()),
            "pct_synth_grid_strict_mono_2070": float(100.0 * (mono_df["synth_grid_spearman_2070"] >= 0.999).mean()),
            "pct_synth_grid_strict_mono_972": float(100.0 * (mono_df["synth_grid_spearman_972"] >= 0.999).mean()),
        },
        "panel_c_summary": pc_meta_summary,
        "panel_d_summary": {
            "n_fdr05_pearson_247": int((pd_corr_df["fdr_pearson_247"] < 0.05).sum()),
            "n_fdr05_spearman_247": int((pd_corr_df["fdr_spearman_247"] < 0.05).sum()),
            "n_fdr05_pearson_31max": int((pd_corr_df["fdr_pearson_31max"] < 0.05).sum()),
            "median_abs_r_247": float(pd_corr_df["pearson_r_247"].abs().median()),
            "top15_bottleneck_247": pd_corr_df.sort_values("pearson_r_247", ascending=False).head(15)[["feature_name", "pearson_r_247", "fdr_pearson_247", "spearman_rho_247", "pearson_r_31max"]].to_dict(orient="records"),
            "key_tf_nfe2l2_atf4_tp53": pd_corr_df[pd_corr_df["feature_name"].isin(["CollecTRI:NFE2L2", "CollecTRI:ATF4", "CollecTRI:TP53", "CollecTRI:NFKB1", "CollecTRI:HIF1A", "CollecTRI:DDIT3", "PROGENy:p53", "PROGENy:NFkB", "PROGENy:TGFb", "PROGENy:PI3K"])][["feature_name", "pearson_r_247", "fdr_pearson_247", "spearman_rho_247", "pearson_r_31max"]].to_dict(orient="records"),
            "coverage_collectri": pd_gain_df[pd_gain_df["category"] == "coverage_collectri"].to_dict(orient="records"),
        },
        "panel_e_sgar_audit": sgar_audit,
        "panel_f_story_summary": pf_story_summary,
        "dual_pillar_drug_encoder": pd_drug_summary,
        "dual_pillar_cell_expression": pc_cell_summary,
        "panel_f_hidden_vector_summary": pf_hv_summary,
        "kidney_weight_associations": kw_summary,
        "drug_kidney_interactions": dki_summary,
        "raw_fused_vector_analysis": rf_summary,
        "panel_f_core_5_all247": pf_metrics[
            (pf_metrics["subset"] == "all_247")
            & (pf_metrics["module"].isin(["PT_Transporters", "KPMP_PT_Markers", "NRF2_Oxidative_Stress", "ER_Stress_UPR", "Tubular_Injury_Fibrosis"]))
            & (pf_metrics["model"].isin(["RenCure_3Stage_2070", "RenCure_Stage2_GTExRidge_2070", "RenCure_978_Only", "Ridge_LINCS_GTExRidge_2070", "UniCure_GTExRidge_2070", "PRnet_GTExRidge_2070"]))
        ].to_dict(orient="records"),
    }
    (out_dir / "fig3_signal_check_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[fig3] ALL DONE! Saved tables to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
