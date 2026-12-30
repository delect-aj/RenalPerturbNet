#!/usr/bin/env python3
"""Step 3b: Full 2,689-gene inference for the 4 mined real ZINC20 analog series, Top-15 diverse leads,
and 6-point dose-response trajectories (0.1 -> 30 uM) for RenLead-1..4 using exact frozen scalers.

Runs in conda env `glycolipid`.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch

VS_DIR = pathlib.Path("/public/home/dongb/RenalPerturbNet/results/vitual_screening")
CACHE_DIR = VS_DIR / "cache"
TABLES_DIR = VS_DIR / "tables"
DR_CACHE = pathlib.Path("/public/home/dongb/RenalPerturbNet/results/drug_repurposing/cache")
RPTEC_DIR = pathlib.Path("/public/home/dongb/RenalPerturbNet/data/processed/human_kidney_perturb")
MULTISTATE_NPZ = pathlib.Path("/public/home/dongb/RenalPerturbNet/data/processed/kidney_multistate_v3/multistate_kidney_scheme_b.npz")

sys.path.insert(0, str(VS_DIR / "scripts"))
import importlib.util
_spec = importlib.util.spec_from_file_location("s02", str(VS_DIR / "scripts/02_rencure_batch_inference.py"))
s02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s02)

DOSES_UM = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]


@torch.no_grad()
def predict_dose_block(seed_bundle, ecfp_bits_u8, m978_t, device, ref_stats, dose_um: float):
    N = ecfp_bits_u8.shape[0]
    ecfp4_t = torch.from_numpy(ecfp_bits_u8.astype(np.float32)).to(device)
    ens = {ctx: np.zeros((N, 2689), dtype=np.float32) for ctx in s02.CONTEXTS}
    for sb in seed_bundle:
        s = sb["seed"]
        nl_in_12k = sb["nl_in_12k"].cpu().numpy()
        for ctx in s02.CONTEXTS:
            key = (s, ctx)
            st = ref_stats[key]
            lm_b, lm_r, _, _ = s02.predict_seed_ctx_raw(sb, ctx, ecfp4_t, m978_t, device, bs=512, dose_um=dose_um, time_h=24.0)
            lm_glob = (lm_r - st["lm_r_mu"]) / st["lm_r_sd"]
            lm_z = (lm_b - st["lm_b_mu"]) / st["lm_b_sd"]
            dy_wc, dy_gn = s02.forward_heads_from_lm_glob(sb, ctx, lm_glob, device, bs=512)
            dy_wc_z = (dy_wc - st["wc_mu"]) / st["wc_sd"]
            dy_gn_z = (dy_gn - st["gn_mu"]) / st["gn_sd"]
            dext = dy_wc_z.copy()
            dext[:, nl_in_12k] = s02.W_WC * dy_wc_z[:, nl_in_12k] + s02.W_GEN * dy_gn_z
            dext_z = (dext - st["ex_mu"]) / st["ex_sd"]
            ens[ctx] += np.concatenate([lm_z, dext_z], axis=1) / float(len(seed_bundle))
    return ens


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 3b: Analog Series + Top-15 Leads + Dose-Response Inference ({device}) ===", flush=True)

    dm = np.load(MULTISTATE_NPZ, allow_pickle=True)
    lm_genes = dm["lm_genes"].astype(str).tolist()
    nonlm_genes = dm["nonlm_genes"].astype(str).tolist()
    m978 = np.load(RPTEC_DIR / "measured_mask_978.npy").astype(bool)
    m978_t = torch.from_numpy(m978).to(device)
    genes_2689 = [g for g, ok in zip(lm_genes, m978) if ok] + nonlm_genes
    genes_norm = [s02.norm_sym(g) for g in genes_2689]
    is_lm_mask = np.array([True] * int(m978.sum()) + [False] * len(nonlm_genes), dtype=bool)
    g2i = {g: i for i, g in enumerate(genes_norm)}

    x0_npz = dict(np.load(DR_CACHE / "kpmp_celltype_x0.npz", allow_pickle=True))
    seed_bundle = s02.load_models_and_ctx_features(device, m978, x0_npz)
    frozen = torch.load(CACHE_DIR / "frozen_ref_scalers.pt", map_location="cpu", weights_only=False)
    ref_stats = frozen["ref_stats"]
    mod_scalers = frozen["mod_scalers"]

    # 1. Analog series (~100 compounds across 4 orthogonal scaffolds)
    analog_fps_packed = np.load(CACHE_DIR / "analog_ecfp4_packed.npy")
    analog_bits = np.unpackbits(analog_fps_packed, axis=1)
    ens_an, _, _ = s02.run_block_all_seeds(seed_bundle, analog_bits, m978_t, device, ref_stats=ref_stats, return_per_seed_ctx=False, bs=512)
    np.savez_compressed(
        CACHE_DIR / "analog_preds_2689.npz",
        gene_symbols_2689=np.array(genes_2689, dtype=object),
        is_landmark_mask=is_lm_mask,
        Kidney_Cortex=ens_an["Kidney_Cortex"].astype(np.float32),
        KPMP_aPT=ens_an["KPMP_aPT"].astype(np.float32),
        KPMP_Fibroblast=ens_an["KPMP_Fibroblast"].astype(np.float32),
    )
    print(f"  Analog predictions saved: {ens_an['Kidney_Cortex'].shape}", flush=True)

    # 2. Top-15 diverse leads full profiles
    lead_meta = json.loads((CACHE_DIR / "top_leads_meta.json").read_text())
    top15_idxs = lead_meta["top15_zinc_idxs"]
    z_fps_packed = np.load(CACHE_DIR / "zinc20_ecfp4_packed.npy", mmap_mode="r")
    t15_bits = np.unpackbits(np.asarray(z_fps_packed[top15_idxs]), axis=1)
    ens_t15, _, _ = s02.run_block_all_seeds(seed_bundle, t15_bits, m978_t, device, ref_stats=ref_stats, return_per_seed_ctx=False, bs=512)
    np.savez_compressed(
        CACHE_DIR / "top15_preds_2689.npz",
        zinc_idxs=np.array(top15_idxs, dtype=np.int64),
        gene_symbols_2689=np.array(genes_2689, dtype=object),
        is_landmark_mask=is_lm_mask,
        Kidney_Cortex=ens_t15["Kidney_Cortex"].astype(np.float32),
        KPMP_aPT=ens_t15["KPMP_aPT"].astype(np.float32),
        KPMP_Fibroblast=ens_t15["KPMP_Fibroblast"].astype(np.float32),
    )
    print(f"  Top-15 predictions saved: {ens_t15['Kidney_Cortex'].shape}", flush=True)

    # 3. Six-point dose-response trajectories (0.1, 0.3, 1, 3, 10, 30 uM) for RenLead-1..4 + fedratinib/tranilast/semaxanib
    ds = json.loads((DR_CACHE / "disease_signatures.json").read_text())
    up_ckd = np.unique(np.array([g2i[s02.norm_sym(g)] for g in ds["diseases"]["CKD_Fibrosis"]["up_300"] if s02.norm_sym(g) in g2i], dtype=np.int64))
    dn_ckd = np.unique(np.array([g2i[s02.norm_sym(g)] for g in ds["diseases"]["CKD_Fibrosis"]["down_300"] if s02.norm_sym(g) in g2i], dtype=np.int64))
    mu0, sd0 = s02.exact_uniform_ks_null(len(genes_2689), len(up_ckd), len(dn_ckd), n_perm=3000, seed=2026)
    up_t = torch.from_numpy(up_ckd).to(device)
    dn_t = torch.from_numpy(dn_ckd).to(device)

    dr_bits_list = [t15_bits[i] for i in range(4)]
    dr_names = [f"RenLead-{i+1}" for i in range(4)]
    dr_types = ["Novel"] * 4
    cl_df = pd.read_csv(CACHE_DIR / "clinical_ref_scores.csv.gz")
    cl_mol = np.load(DR_CACHE / "library_mol_features.npz", allow_pickle=True)["ecfp4_2048"].astype(np.uint8)
    for nm in ["fedratinib", "tranilast", "semaxanib"]:
        hit = np.where(cl_df["name_lower"].astype(str).str.lower() == nm)[0]
        if len(hit) > 0:
            dr_bits_list.append(cl_mol[int(hit[0])])
            dr_names.append(nm)
            dr_types.append("Clinical_Ref")
    dr_bits = np.vstack(dr_bits_list)

    key_genes = ["HAVCR1", "LCN2", "COL1A1", "COL3A1", "FN1", "CCL2", "ACTA2", "CPT1A", "PPARGC1A"]
    kim1_i = np.array([g2i[s02.norm_sym(g)] for g in s02.KIM1_GENES if s02.norm_sym(g) in g2i], dtype=np.int64)
    apop_i = np.array([g2i[s02.norm_sym(g)] for g in s02.APOP_GENES if s02.norm_sym(g) in g2i], dtype=np.int64)
    ers_i  = np.array([g2i[s02.norm_sym(g)] for g in s02.ERS_GENES if s02.norm_sym(g) in g2i], dtype=np.int64)

    dr_rows = []
    for d_um in DOSES_UM:
        ens_d = predict_dose_block(seed_bundle, dr_bits, m978_t, device, ref_stats, dose_um=d_um)
        Xc = ens_d["Kidney_Cortex"]
        z_ckd = s02.ks_es_torch(torch.from_numpy(Xc).to(device), up_t, dn_t, mu0, sd0).cpu().numpy()
        kim_z = (Xc[:, kim1_i].mean(1) - mod_scalers["KIM1"][0]) / mod_scalers["KIM1"][1]
        apo_z = (Xc[:, apop_i].mean(1) - mod_scalers["APOP"][0]) / mod_scalers["APOP"][1]
        ers_z = (Xc[:, ers_i].mean(1) - mod_scalers["ERS"][0]) / mod_scalers["ERS"][1]
        for j, (nm, tp) in enumerate(zip(dr_names, dr_types)):
            row = {
                "compound": nm, "type": tp, "dose_uM": d_um, "log10_dose": float(np.log10(d_um)),
                "zrges_CKD": round(float(z_ckd[j]), 4),
                "kim1_z": round(float(kim_z[j]), 4),
                "apop_z": round(float(apo_z[j]), 4),
                "ers_z": round(float(ers_z[j]), 4),
                "stress_mean_z": round(float((kim_z[j] + apo_z[j] + ers_z[j]) / 3.0), 4),
            }
            for kg in key_genes:
                gi = g2i.get(s02.norm_sym(kg))
                row[f"dZ_{kg}"] = round(float(Xc[j, gi]), 4) if gi is not None else np.nan
            dr_rows.append(row)

    df_dr = pd.DataFrame(dr_rows)
    df_dr.to_csv(TABLES_DIR / "vs_dose_response.csv", index=False)
    print(f"  Dose-response saved ({len(df_dr)} rows) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
