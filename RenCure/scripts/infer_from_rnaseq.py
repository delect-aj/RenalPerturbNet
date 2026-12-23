#!/usr/bin/env python3
"""Real-human-RNA-seq inference pipeline and bidirectional calibration audit for RenCure."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
PROC_GTEX_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/gse92743_gtex_paired")
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model import RenalPerturbNet
from src.data.dataset import MolFeatureStore
from src.data.features import LANDMARK_DIM, RENCURE_CACHE_DIR, UPSTREAM_CACHE_DIR, load_core_gene_space


def _row_pearson_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    num = np.sum(ac * bc, axis=1)
    den = np.maximum(np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1), 1e-12)
    return num / den


class RenCureRNAseqPredictor:
    """5-seed ensemble predictor accepting real human RNA-seq (log2(TPM+1) / log2(CPM+1)) baselines."""

    def __init__(
        self,
        device: torch.device,
        seeds: List[int] = [42, 43, 44, 45, 46],
        suite: str = "exam1",
    ) -> None:
        self.device = device
        self.seeds = seeds
        ckpt_dir = RENCURE_ROOT / "outputs/checkpoints"
        self.models: List[RenalPerturbNet] = [
            RenalPerturbNet.from_checkpoints(
                stage_a_ckpt=ckpt_dir / f"{suite}_seed{s}_stepA2.pt",
                stage_b_ckpt=ckpt_dir / f"stageB_gse92743_b1b2_seed{s}.pt",
                device=device,
                gtex_enc_ckpt=ckpt_dir / "gtex_cell_state_encoder.pt",
                reverse_cal_ckpt=ckpt_dir / "reverse_platform_calibrator.pt",
                p0_cache_path=RENCURE_CACHE_DIR / "p0_shared978_cache.npz",
                seed=s,
            ).eval()
            for s in seeds
        ]

        core_df = load_core_gene_space()
        self.lm_genes = core_df.iloc[:LANDMARK_DIM]["gene_symbol"].astype(str).tolist()
        ckpt_b42 = torch.load(ckpt_dir / "stageB_gse92743_b1b2_seed42.pt", map_location="cpu", weights_only=False)
        self.tgt_idx = ckpt_b42["tgt_idx"].astype(int)
        self.nonlm_genes = core_df.iloc[self.tgt_idx]["gene_symbol"].astype(str).tolist()
        self.gene_symbols_2112 = self.lm_genes + self.nonlm_genes
        self.rna_mean = ckpt_b42["rna_mean"].ravel().astype(np.float32)

    def align_gene_matrix(self, expr_df: pd.DataFrame) -> Tuple[np.ndarray, float]:
        """Align a (N_samples x G_genes) DataFrame onto the 978 L1000 landmark order."""
        cols = set(expr_df.columns.astype(str))
        mat = np.repeat(self.rna_mean[None, :], len(expr_df), axis=0)
        matched = 0
        for j, g in enumerate(self.lm_genes):
            if g in cols:
                mat[:, j] = expr_df[g].to_numpy(dtype=np.float32)
                matched += 1
        cov = matched / float(len(self.lm_genes))
        return mat, cov

    @torch.no_grad()
    def predict_perturbations(
        self,
        x0_rnaseq_978: np.ndarray,
        drug_obs_df: pd.DataFrame,
        store: MolFeatureStore,
        batch_size: int = 512,
    ) -> Dict[str, np.ndarray]:
        """Predict 5-seed ensemble responses across 978 landmarks and 1,134 renal targets from real RNA-seq."""
        assert len(x0_rnaseq_978) == len(drug_obs_df) and x0_rnaseq_978.shape[1] == LANDMARK_DIM
        ik_idx, smi_idx, dose, time_h = store.map_obs(drug_obs_df)
        n = len(drug_obs_df)

        l1_by_seed = np.empty((len(self.models), n, LANDMARK_DIM), dtype=np.float32)
        rna978_by_seed = np.empty((len(self.models), n, LANDMARK_DIM), dtype=np.float32)
        rna1134_by_seed = np.empty((len(self.models), n, len(self.nonlm_genes)), dtype=np.float32)

        for mi, model in enumerate(self.models):
            for s in range(0, n, batch_size):
                e = min(s + batch_size, n)
                ik_t = torch.from_numpy(ik_idx[s:e]).to(self.device)
                smi_t = torch.from_numpy(smi_idx[s:e]).to(self.device)
                out = model.predict_from_rnaseq(
                    store.unimol_table[ik_t],
                    store.ecfp4_table[smi_t].float(),
                    store.rdkit_table[smi_t],
                    torch.from_numpy(dose[s:e]).to(self.device),
                    torch.from_numpy(time_h[s:e]).to(self.device),
                    torch.from_numpy(x0_rnaseq_978[s:e].astype(np.float32)).to(self.device),
                )
                l1_by_seed[mi, s:e] = out["dx_hat_l1000_978"].cpu().numpy()
                rna978_by_seed[mi, s:e] = out["dx_rna_978"].cpu().numpy()
                rna1134_by_seed[mi, s:e] = out["dx_rna_1134"].cpu().numpy()

        rna2112_by_seed = np.concatenate([rna978_by_seed, rna1134_by_seed], axis=2)
        return {
            "dx_l1000_978_mean": l1_by_seed.mean(axis=0),
            "dx_rna_978_mean": rna978_by_seed.mean(axis=0),
            "dx_rna_1134_mean": rna1134_by_seed.mean(axis=0),
            "dx_rna_2112_mean": rna2112_by_seed.mean(axis=0),
            "dx_rna_2112_std": rna2112_by_seed.std(axis=0),
            "gene_symbols_2112": np.array(self.gene_symbols_2112),
        }


@torch.no_grad()
def run_validation(device: torch.device) -> None:
    store = MolFeatureStore(device)
    predictor = RenCureRNAseqPredictor(device)

    d_p = np.load(PROC_GTEX_DIR / "gse92743_gtex_aligned.npz", allow_pickle=True)
    donors = d_p["donor_ids"]
    tissues = d_p["tissues"]
    _, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42).split(np.arange(len(donors)), groups=donors))

    X_l1_test = d_p["X_l1000_978"][test_idx].astype(np.float32)
    X_rna_test = d_p["Y_gtex_v8_2113"][test_idx, :978].astype(np.float32)
    te_tissues = tissues[test_idx]

    panel_df = pd.read_parquet(UPSTREAM_CACHE_DIR / "cell_specificity_panel.parquet")
    ik_p, smi_p, d_p_arr, t_p_arr = store.map_obs(panel_df)
    p0_npz = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
    W_all = np.concatenate([p0_npz["W_progeny"], p0_npz["W_collectri"]], axis=1).astype(np.float32)
    p0_mean, p0_std = p0_npz["p0_mean"], np.maximum(p0_npz["p0_std"], 1e-6)
    from src.data.features import compute_ulm_tstats
    p0_l1_test = np.clip((compute_ulm_tstats(X_l1_test, W_all) - p0_mean) / p0_std, -10.0, 10.0)

    # 1. Same-Tube Cross-Platform Perturbation Concordance (predict_from_rnaseq vs forward on L1000)
    kid_pos = np.where(te_tissues == "Kidney - Cortex")[0]
    rng = np.random.default_rng(42)
    other_pos = rng.choice(len(test_idx), size=28, replace=False)
    eval_pos = np.unique(np.concatenate([kid_pos, other_pos]))

    def run_paired_compare(pos_arr: np.ndarray) -> Dict[str, float]:
        r_978_l1_list, r_1134_list, r_2112_list = [], [], []
        for pos in pos_arr:
            x_r = np.repeat(X_rna_test[pos : pos + 1], len(panel_df), axis=0)
            x_l = np.repeat(X_l1_test[pos : pos + 1], len(panel_df), axis=0)
            p_l = np.repeat(p0_l1_test[pos : pos + 1], len(panel_df), axis=0)

            rna_preds_978, rna_preds_1134 = [], []
            l1_preds_978, l1_preds_1134 = [], []
            ik_t = torch.from_numpy(ik_p).to(device)
            smi_t = torch.from_numpy(smi_p).to(device)
            d_t = torch.from_numpy(d_p_arr).to(device)
            t_t = torch.from_numpy(t_p_arr).to(device)
            xr_t = torch.from_numpy(x_r).to(device)
            xl_t = torch.from_numpy(x_l).to(device)
            pl_t = torch.from_numpy(p_l).to(device)

            for m in predictor.models:
                out_r = m.predict_from_rnaseq(store.unimol_table[ik_t], store.ecfp4_table[smi_t].float(), store.rdkit_table[smi_t], d_t, t_t, xr_t)
                out_l = m(store.unimol_table[ik_t], store.ecfp4_table[smi_t].float(), store.rdkit_table[smi_t], d_t, t_t, xl_t, pl_t)
                rna_preds_978.append(out_r["dx_hat_l1000_978"].cpu().numpy())
                rna_preds_1134.append(out_r["dx_rna_1134"].cpu().numpy())
                l1_preds_978.append(out_l["dx_hat_978"].cpu().numpy())
                l1_preds_1134.append(out_l["dx_nonlm_1134"].cpu().numpy())

            mr9, mr11 = np.mean(rna_preds_978, axis=0), np.mean(rna_preds_1134, axis=0)
            ml9, ml11 = np.mean(l1_preds_978, axis=0), np.mean(l1_preds_1134, axis=0)
            r_978_l1_list.append(float(np.mean(_row_pearson_np(mr9, ml9))))
            r_1134_list.append(float(np.mean(_row_pearson_np(mr11, ml11))))
            r_2112_list.append(float(np.mean(_row_pearson_np(np.concatenate([mr9, mr11], axis=1), np.concatenate([ml9, ml11], axis=1)))))

        return {
            "n_samples": int(len(pos_arr)),
            "n_drug_pairs_per_sample": int(len(panel_df)),
            "concordance_978_l1000_r": round(float(np.mean(r_978_l1_list)), 4),
            "concordance_1134_renal_r": round(float(np.mean(r_1134_list)), 4),
            "concordance_2112_combined_r": round(float(np.mean(r_2112_list)), 4),
        }

    conc_kidney = run_paired_compare(kid_pos)
    conc_diverse = run_paired_compare(eval_pos)

    # 2. Real Human Kidney - Cortex vs Lung / Liver Specificity across 2,112 genes
    lung_pos = np.where(te_tissues == "Lung")[0]
    liver_pos = np.where(te_tissues == "Liver")[0]
    kid_mean_rna = X_rna_test[kid_pos].mean(axis=0, keepdims=True)
    lung_mean_rna = X_rna_test[lung_pos].mean(axis=0, keepdims=True)
    liver_mean_rna = X_rna_test[liver_pos].mean(axis=0, keepdims=True)

    p_kid = predictor.predict_perturbations(np.repeat(kid_mean_rna, len(panel_df), axis=0), panel_df, store)
    p_lung = predictor.predict_perturbations(np.repeat(lung_mean_rna, len(panel_df), axis=0), panel_df, store)
    p_liver = predictor.predict_perturbations(np.repeat(liver_mean_rna, len(panel_df), axis=0), panel_df, store)

    # Align gene_matrix check using Kidney DataFrame
    kid_df = pd.DataFrame(kid_mean_rna, columns=predictor.lm_genes)
    aligned_mat, cov = predictor.align_gene_matrix(kid_df)
    assert np.allclose(aligned_mat, kid_mean_rna) and cov == 1.0

    # 3. Dose-response monotonicity on real human Kidney - Cortex RNA-seq
    doses = [0.01, 0.1, 1.0, 10.0]
    dose_norms = []
    for dv in doses:
        df_d = panel_df.copy()
        df_d["dose_uM"] = dv
        df_d["time_h"] = 24.0
        pr = predictor.predict_perturbations(np.repeat(kid_mean_rna, len(panel_df), axis=0), df_d, store)
        dose_norms.append(np.linalg.norm(pr["dx_rna_2112_mean"], axis=1))
    dn = np.stack(dose_norms, axis=1)
    strict_pass = float(np.mean(np.all(np.diff(dn, axis=1) >= -1e-6, axis=1)))
    dose_spearman = float(np.mean([spearmanr(doses, row).statistic for row in dn]))

    rev_ckpt = torch.load(RENCURE_ROOT / "outputs/checkpoints/reverse_platform_calibrator.pt", map_location="cpu", weights_only=False)
    audit_out = {
        "bidirectional_test_calibration": rev_ckpt["audit"],
        "same_tube_cross_platform_concordance": {
            "kidney_cortex_test_samples": conc_kidney,
            "diverse_test_tissues": conc_diverse,
        },
        "human_organ_specificity_2112": {
            "r_kidney_vs_lung_2112": round(float(np.mean(_row_pearson_np(p_kid["dx_rna_2112_mean"], p_lung["dx_rna_2112_mean"]))), 4),
            "r_kidney_vs_liver_2112": round(float(np.mean(_row_pearson_np(p_kid["dx_rna_2112_mean"], p_liver["dx_rna_2112_mean"]))), 4),
            "r_kidney_vs_lung_978": round(float(np.mean(_row_pearson_np(p_kid["dx_rna_978_mean"], p_lung["dx_rna_978_mean"]))), 4),
            "r_kidney_vs_liver_978": round(float(np.mean(_row_pearson_np(p_kid["dx_rna_978_mean"], p_liver["dx_rna_978_mean"]))), 4),
            "r_kidney_vs_lung_1134": round(float(np.mean(_row_pearson_np(p_kid["dx_rna_1134_mean"], p_lung["dx_rna_1134_mean"]))), 4),
            "r_kidney_vs_liver_1134": round(float(np.mean(_row_pearson_np(p_kid["dx_rna_1134_mean"], p_liver["dx_rna_1134_mean"]))), 4),
            "mean_epistemic_std_2112_kidney": round(float(p_kid["dx_rna_2112_std"].mean()), 4),
        },
        "human_kidney_dose_monotonicity_2112": {
            "doses_uM": doses,
            "n_compounds": int(len(panel_df)),
            "strict_monotonic_pass_rate": round(strict_pass, 4),
            "mean_spearman_r": round(dose_spearman, 4),
            "mean_norm_by_dose": [round(float(dn[:, i].mean()), 3) for i in range(len(doses))],
        },
    }

    # Check finite across all outputs
    assert np.isfinite(p_kid["dx_rna_2112_mean"]).all() and np.isfinite(p_kid["dx_rna_2112_std"]).all()
    out_json = RENCURE_ROOT / "outputs/tables/bidirectional_calibration_audit.json"
    out_json.write_text(json.dumps(audit_out, indent=2))
    print(f"[infer_from_rnaseq --validate] Saved -> {out_json}")
    print(json.dumps(audit_out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true", help="Run bidirectional & real human Kidney Cortex validation audit")
    parser.add_argument("--input_expr", type=str, default=None, help="Sample x Gene-symbol log2(TPM+1) / log2(CPM+1) parquet or csv")
    parser.add_argument("--drugs", type=str, default=None, help="Drug query parquet/csv with inchikey_14, canonical_smiles, dose_uM, time_h")
    parser.add_argument("--out", type=str, default=None, help="Output .npz path")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.validate:
        run_validation(device)
        return

    assert args.input_expr and args.drugs and args.out, "Provide --validate OR (--input_expr, --drugs, --out)"
    expr_p = Path(args.input_expr)
    expr_df = pd.read_parquet(expr_p) if expr_p.suffix == ".parquet" else pd.read_csv(expr_p, index_col=0)
    drug_p = Path(args.drugs)
    drug_df = pd.read_parquet(drug_p) if drug_p.suffix == ".parquet" else pd.read_csv(drug_p)

    store = MolFeatureStore(device)
    predictor = RenCureRNAseqPredictor(device)
    x0_978, cov = predictor.align_gene_matrix(expr_df)
    print(f"[infer_from_rnaseq] Aligned {len(expr_df)} RNA-seq profiles (978 landmark coverage = {cov:.1%})")
    if len(x0_978) == 1 and len(drug_df) > 1:
        x0_978 = np.repeat(x0_978, len(drug_df), axis=0)
    res = predictor.predict_perturbations(x0_978, drug_df, store)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res)
    print(f"[infer_from_rnaseq] Saved 2,112-gene predictions ({res['dx_rna_2112_mean'].shape}) -> {out_p}")


if __name__ == "__main__":
    main()
