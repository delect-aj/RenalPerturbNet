#!/usr/bin/env python3
"""RenCure-v4.2 Step 3: Matched-Scale 3-Branch Ensemble Inference Across Full Clinical Library (N=6,611).

Upgrades over v4.1:
  - Loads Healthy-Ref Bal-6 cortical dual-head checkpoints: delta_causal_v42_seed42..46.pt.
  - Feeds global RMS-scaled landmark perturbations (dx_lm_glob) into Head_WC and Head_Gen so
    low-SNR landmark genes are not amplified 5-10x before causal translation.
  - Keeps dx_lm_z = col_z(dx_lm_raw) for the 972 LM block and matched-scale 3-branch fusion
    (0.65 * dy_wc_z + 0.20 * dy_gen_z + 0.15 * dy_s1_z) on the 1,378 12k-overlap genes.
Saves /public/home/dongb/RenalPerturbNet/results/drug_repurposing/cache_v4/preds_rencure_v4.npz.
"""
from __future__ import annotations

import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path("/public/home/dongb/RenalPerturbNet")
OUT_DIR = ROOT / "results/drug_repurposing"
CACHE_DIR = OUT_DIR / "cache"
CACHE_V4 = OUT_DIR / "cache_v4"
CACHE_V4.mkdir(parents=True, exist_ok=True)
RENCURE_ROOT = ROOT / "RenCure"
CKPT_DIR = RENCURE_ROOT / "outputs/checkpoints"
RENCURE_CACHE = RENCURE_ROOT / "cache"
RPTEC_DIR = ROOT / "data/processed/human_kidney_perturb"
MULTISTATE_NPZ = ROOT / "data/processed/kidney_multistate_v3/multistate_kidney_scheme_b.npz"

sys.path.insert(0, str(RENCURE_ROOT))
from scripts.model import (
    GTExCellStateEncoder,
    RenalPerturbNetCore,
    RenalTransferModelV2,
    ReversePlatformCalibrator,
    StageAConfig,
)
from scripts.model_v3 import DeltaCausalTranslatorV4, DirectPerturb2350V3

SEEDS = [42, 43, 44, 45, 46]
SOUP_LAMBDA = 0.2  # 0.80 * stage2_v2 (anti-collapse) + 0.20 * stage2_holdout (vanilla)
CONTEXTS = [
    "Kidney_Cortex",
    "KPMP_aPT",
    "KPMP_Fibroblast",
    "KPMP_Podocyte",
    "KPMP_Mesangial",
    "KPMP_GEnC",
    "KPMP_Immune",
]
CTX_SPEC = {
    "Kidney_Cortex": {
        "x0_key": "Kidney_Cortex",
        "ctx_w": [0.0, 0.72, 0.18, 0.10],
        "comp_w": [0.42, 0.08, 0.14, 0.10, 0.06, 0.0, 0.0, 0.0, 0.20],
    },
    "KPMP_aPT":        {"x0_key": "KPMP_aPT",        "ctx_id": 1, "comp_id": 0},
    "KPMP_Podocyte":   {"x0_key": "KPMP_Podocyte",   "ctx_id": 1, "comp_id": 1},
    "KPMP_Fibroblast": {"x0_key": "KPMP_Fibroblast", "ctx_id": 1, "comp_id": 2},
    "KPMP_GEnC":       {"x0_key": "KPMP_GEnC",       "ctx_id": 3, "comp_id": 3},
    "KPMP_Mesangial":  {"x0_key": "KPMP_Mesangial",  "ctx_id": 1, "comp_id": 4},
    "KPMP_Immune":     {"x0_key": "Kidney_Cortex",   "ctx_id": 2, "comp_id": 8},
}
DOSE_UM = 10.0
TIME_H = 24.0
W_WC, W_GEN, W_S1 = 0.65, 0.20, 0.15


def col_z_np(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    mu = xf.mean(axis=0, keepdims=True)
    sd = np.maximum(xf.std(axis=0, keepdims=True), 1e-6)
    return ((xf - mu) / sd).astype(np.float32)


def glob_rms_np(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    xc = xf - xf.mean(axis=0, keepdims=True)
    sd = max(float(xc.std()), 1e-6)
    return (xc / sd).astype(np.float32)


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lib_df = pd.read_parquet(CACHE_DIR / "compound_library.parquet")
    mol = dict(np.load(CACHE_DIR / "library_mol_features.npz", allow_pickle=True))
    N = len(lib_df)
    print(f"[RenCure-v4.2] Dual-head ensemble inference (dx_lm_glob input) on {device} (N={N}, 7 contexts, w={W_WC}/{W_GEN}/{W_S1})...", flush=True)

    dm = np.load(MULTISTATE_NPZ, allow_pickle=True)
    lm_genes = dm["lm_genes"].astype(str).tolist()
    nonlm_genes = dm["nonlm_genes"].astype(str).tolist()
    m978 = np.load(RPTEC_DIR / "measured_mask_978.npy").astype(bool)
    m978_t = torch.from_numpy(m978).to(device)
    genes_sb = [g for g, ok in zip(lm_genes, m978) if ok] + nonlm_genes
    is_lm_sb = np.array([True] * int(m978.sum()) + [False] * len(nonlm_genes), dtype=bool)
    D_tot = len(genes_sb)

    gck = torch.load(CKPT_DIR / "gtex_cell_state_encoder.pt", map_location="cpu", weights_only=False)
    gtex_enc = GTExCellStateEncoder(in_dim=978, hidden_dim=384, latent_dim=128).to(device)
    gtex_enc.load_state_dict(gck["state_dict"]); gtex_enc.eval()

    rck = torch.load(CKPT_DIR / "reverse_platform_calibrator.pt", map_location="cpu", weights_only=False)
    rev_cal = ReversePlatformCalibrator(dim=978, hidden_dim=512).to(device)
    rev_cal.load_state_dict(rck["state_dict"]); rev_cal.eval()

    p0_cache = np.load(RENCURE_CACHE / "p0_shared978_cache.npz", allow_pickle=True)
    W_p0 = p0_cache["W_p0"].astype(np.float32) if "W_p0" in p0_cache.files else np.concatenate([p0_cache["W_progeny"], p0_cache["W_collectri"]], axis=1).astype(np.float32)
    p0_mean = p0_cache["p0_mean"].ravel().astype(np.float32)
    p0_std = np.maximum(p0_cache["p0_std"].ravel().astype(np.float32), 1e-6)
    Wc = W_p0 - W_p0.mean(axis=0, keepdims=True)
    Wc_norm = np.maximum(np.linalg.norm(Wc, axis=0, keepdims=True), 1e-12)

    unimol_t = torch.from_numpy(mol["unimol_512"].astype(np.float32)).to(device)
    ecfp4_t = torch.from_numpy(mol["ecfp4_2048"].astype(np.float32)).to(device)
    rdkit_t = torch.from_numpy(mol["rdkit_20"].astype(np.float32)).to(device)
    dose_t = torch.full((N,), DOSE_UM, dtype=torch.float32, device=device)
    time_t = torch.full((N,), TIME_H, dtype=torch.float32, device=device)

    x0_npz = np.load(CACHE_DIR / "kpmp_celltype_x0.npz", allow_pickle=True)
    x0_map = {k: x0_npz[k].astype(np.float32).reshape(1, 978) for k in x0_npz.files if np.issubdtype(x0_npz[k].dtype, np.number)}

    acc = {ctx: np.zeros((N, D_tot), dtype=np.float32) for ctx in CONTEXTS}
    acc_s1_kc = np.zeros((N, D_tot), dtype=np.float32)
    bs = 1024

    for s in SEEDS:
        ts = time.time()
        ck2 = torch.load(CKPT_DIR / f"stage2_v2_seed{s}.pt", map_location="cpu", weights_only=False)
        ck_ho = torch.load(CKPT_DIR / f"stage2_holdout_seed{s}.pt", map_location="cpu", weights_only=False)
        ckb = torch.load(CKPT_DIR / f"stageB_gse92743_b1b2_seed{s}.pt", map_location="cpu", weights_only=False)
        ck1_v3 = torch.load(CKPT_DIR / f"stage1_v3_joint2350_seed{s}.pt", map_location="cpu", weights_only=False)
        ck_v4 = torch.load(CKPT_DIR / f"delta_causal_v42_seed{s}.pt", map_location="cpu", weights_only=False)

        nl_in_12k = ck_v4["nl_in_12k_mask"].astype(bool)

        rm = ckb["rna_mean"].ravel().astype(np.float32)
        rs = np.maximum(ckb["rna_std"].ravel().astype(np.float32), 1e-6)
        lm = ckb["l1_mean"].ravel().astype(np.float32)
        ls = np.maximum(ckb["l1_std"].ravel().astype(np.float32), 1e-6)
        lv = ckb["lm_valid"].ravel().astype(np.float32)
        lv_t = torch.from_numpy(lv).to(device)

        cb_buf = ck2["state_dict"]["core.coexpr_basis"].cpu().numpy()
        gp_buf = ck2["state_dict"]["core.grn_prior"].cpu().numpy()
        base_c = RenalPerturbNetCore(StageAConfig(**ck2["cfg"]), cell_centroids=ck2["cell_centroids"], coexpr_basis=cb_buf, grn_prior=gp_buf)
        lm_model = RenalTransferModelV2(base_c, adapter_rank=int(ck2.get("adapter_rank", 16))).to(device)
        lm_model.load_state_dict(ck2["state_dict"], strict=True)
        lm_model.eval()

        cb_ho = ck_ho["state_dict"]["core.coexpr_basis"].cpu().numpy()
        gp_ho = ck_ho["state_dict"]["core.grn_prior"].cpu().numpy()
        base_ho = RenalPerturbNetCore(StageAConfig(**ck_ho["cfg"]), cell_centroids=ck_ho["cell_centroids"], coexpr_basis=cb_ho, grn_prior=gp_ho)
        from scripts import model as sm
        ho_cls = getattr(sm, 'RenalTransferModel') if hasattr(sm, 'RenalTransferModel') else RenalTransferModelV2
        try:
            ho_model = ho_cls(base_ho, adapter_rank=int(ck_ho.get("adapter_rank", 32))).to(device)
            ho_model.load_state_dict(ck_ho["state_dict"], strict=True)
        except Exception:
            ho_model = ho_cls(base_ho).to(device)
            ho_model.load_state_dict(ck_ho["state_dict"], strict=True)
        ho_model.eval()

        s1_a = DirectPerturb2350V3(
            n_contexts=ck1_v3["n_contexts"], out_dim=ck1_v3["out_dim"],
            hidden_dim=ck1_v3["hidden_dim"], dec_hidden=ck1_v3["dec_hidden"], ctx_dim=ck1_v3["ctx_dim"],
        ).to(device)
        s1_a.load_state_dict(ck1_v3["state_dict"], strict=True)
        s1_a.eval()

        head_wc = DeltaCausalTranslatorV4(**ck_v4["wc_cfg"]).to(device)
        head_wc.load_state_dict(ck_v4["head_wc_state"], strict=True)
        head_wc.eval()

        head_gen = DeltaCausalTranslatorV4(**ck_v4["gen_cfg"]).to(device)
        head_gen.load_state_dict(ck_v4["head_gen_state"], strict=True)
        head_gen.eval()

        for ctx in CONTEXTS:
            sp = CTX_SPEC[ctx]
            x0_raw = x0_map[sp["x0_key"]]
            xz = np.clip((x0_raw - rm) / rs, -10.0, 10.0) * lv[None, :]
            xzt = torch.from_numpy(xz).to(device)
            hg = gtex_enc.encode(xzt)
            xl1_hat = (rev_cal(xzt) * lv_t).cpu().numpy() * ls + lm
            xl1_hat[:, lv < 0.5] = ck2["x0_mean"].ravel()[lv < 0.5]
            Xc = xl1_hat - xl1_hat.mean(axis=1, keepdims=True)
            r = np.clip((Xc @ Wc) / (np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12) @ Wc_norm), -0.999999, 0.999999)
            tstat = r * np.sqrt(976.0 / np.maximum(1.0 - r * r, 1e-12))
            p0_1 = torch.from_numpy(np.clip((tstat - p0_mean) / p0_std, -10.0, 10.0).astype(np.float32)).to(device)
            x0_n1 = torch.from_numpy(np.clip((xl1_hat - ck2["x0_mean"].ravel()) / np.maximum(ck2["x0_std"].ravel(), 1e-6), -10.0, 10.0).astype(np.float32)).to(device)

            dx_lm_raw = np.empty((N, 972), dtype=np.float32)
            dx_lm_blend = np.empty((N, 972), dtype=np.float32)
            s1_2350_raw = np.empty((N, 2350), dtype=np.float32)
            for st in range(0, N, bs):
                ed = min(st + bs, N)
                nb = ed - st
                dx_978_v2 = lm_model(
                    unimol_t[st:ed], ecfp4_t[st:ed], rdkit_t[st:ed], dose_t[st:ed], time_t[st:ed],
                    x0_n1.expand(nb, -1), p0_1.expand(nb, -1), h_gtex=hg.expand(nb, -1),
                )["dx_hat"]
                dx_978_ho = ho_model(
                    unimol_t[st:ed], ecfp4_t[st:ed], rdkit_t[st:ed], dose_t[st:ed], time_t[st:ed],
                    x0_n1.expand(nb, -1), p0_1.expand(nb, -1), h_gtex=hg.expand(nb, -1),
                )["dx_hat"]
                dx_lm_raw[st:ed] = dx_978_v2[:, m978_t].cpu().numpy()
                dx_lm_blend[st:ed] = ((1.0 - SOUP_LAMBDA) * dx_978_v2 + SOUP_LAMBDA * dx_978_ho)[:, m978_t].cpu().numpy()

                if "ctx_w" in sp:
                    cw = torch.tensor(sp["ctx_w"], dtype=torch.float32, device=device).unsqueeze(0).expand(nb, -1)
                    s1_out, _, _ = s1_a(unimol_t[st:ed], ecfp4_t[st:ed], rdkit_t[st:ed], ctx_weights=cw)
                else:
                    s1_out, _, _ = s1_a(
                        unimol_t[st:ed], ecfp4_t[st:ed], rdkit_t[st:ed],
                        ctx_id=torch.full((nb,), sp["ctx_id"], dtype=torch.long, device=device),
                    )
                s1_2350_raw[st:ed] = s1_out.cpu().numpy()

            # Preserve natural pharmacological variance across LM genes entering Head_WC & Head_Gen
            dx_lm_glob = glob_rms_np(dx_lm_raw)
            dx_lm_gt = torch.from_numpy(dx_lm_glob).to(device)
            dx_lm_z = col_z_np(dx_lm_blend)

            dy_wc_raw = np.empty((N, len(nonlm_genes)), dtype=np.float32)
            dy_gen_raw = np.empty((N, int(nl_in_12k.sum())), dtype=np.float32)
            for st in range(0, N, bs):
                ed = min(st + bs, N)
                nb = ed - st
                if "comp_w" in sp:
                    comp_wt = torch.tensor(sp["comp_w"], dtype=torch.float32, device=device).unsqueeze(0).expand(nb, -1)
                    dy_wc_raw[st:ed] = head_wc(dx_lm_gt[st:ed], comp_weights=comp_wt).cpu().numpy()
                else:
                    dy_wc_raw[st:ed] = head_wc(dx_lm_gt[st:ed], comp_id=torch.full((nb,), sp["comp_id"], dtype=torch.long, device=device)).cpu().numpy()
                dy_gen_raw[st:ed] = head_gen(dx_lm_gt[st:ed], comp_id=torch.zeros(nb, dtype=torch.long, device=device)).cpu().numpy()

            # Matched-scale 3-branch perturbation fusion (0.65 WC + 0.20 Gen + 0.15 S1)
            dy_wc_z = col_z_np(dy_wc_raw)
            dy_gen_z = col_z_np(dy_gen_raw)
            dy_s1_z = col_z_np(s1_2350_raw[:, 972:])
            dext = dy_wc_z.copy()
            dext[:, nl_in_12k] = W_WC * dy_wc_z[:, nl_in_12k] + W_GEN * dy_gen_z + W_S1 * dy_s1_z
            dext_z = col_z_np(dext)
            acc[ctx] += np.concatenate([dx_lm_z, dext_z], axis=1) / float(len(SEEDS))

            if ctx == "Kidney_Cortex":
                s1_lm_glob = glob_rms_np(s1_2350_raw[:, :972])
                s1_lm_gt = torch.from_numpy(s1_lm_glob).to(device)
                s1_lm_z = col_z_np(s1_2350_raw[:, :972])
                s1_fb = np.empty((N, len(nonlm_genes)), dtype=np.float32)
                for st in range(0, N, bs):
                    ed = min(st + bs, N)
                    nb = ed - st
                    comp_wt = torch.tensor(sp["comp_w"], dtype=torch.float32, device=device).unsqueeze(0).expand(nb, -1)
                    s1_fb[st:ed] = head_wc(s1_lm_gt[st:ed], comp_weights=comp_wt).cpu().numpy()
                s1_ext = col_z_np(s1_fb)
                s1_ext[:, nl_in_12k] = dy_s1_z
                acc_s1_kc += np.concatenate([s1_lm_z, s1_ext], axis=1) / float(len(SEEDS))

        print(f"  seed {s} done ({time.time() - ts:.1f}s)", flush=True)

    for ctx in CONTEXTS:
        arr = acc[ctx]
        assert np.isfinite(arr).all(), f"Non-finite in {ctx}"
        sub = arr[:1000]
        sub_z = (sub - sub.mean(0, keepdims=True)) / np.maximum(sub.std(0, keepdims=True), 1e-6)
        sv = np.linalg.svd(sub_z, full_matrices=False, compute_uv=False)
        p_sv = (sv ** 2) / np.sum(sv ** 2)
        eff_r = float(np.exp(-np.sum(p_sv * np.log(p_sv + 1e-12))))
        top5 = float(np.sum(sv[:5] ** 2) / np.sum(sv ** 2))
        print(f"  [{ctx:16s}] std={arr.std():.4f}, drug_var={arr.std(0).mean():.4f} | eff_rank={eff_r:.1f}, top5_var={top5:.3f}", flush=True)

    v_apt = acc["KPMP_aPT"].ravel()
    v_pod = acc["KPMP_Podocyte"].ravel()
    v_fib = acc["KPMP_Fibroblast"].ravel()
    print(f"  Cross-cell-type corr: aPT-POD={np.corrcoef(v_apt, v_pod)[0,1]:.4f}, aPT-FIB={np.corrcoef(v_apt, v_fib)[0,1]:.4f}, POD-FIB={np.corrcoef(v_pod, v_fib)[0,1]:.4f}", flush=True)

    save_dict = {
        "inchikey_14": lib_df["inchikey_14"].to_numpy(dtype=object),
        "gene_symbols_2070": np.array(genes_sb, dtype=object),
        "is_landmark_mask": is_lm_sb,
        "contexts": np.array(CONTEXTS, dtype=object),
    }
    for ctx in CONTEXTS:
        save_dict[ctx] = acc[ctx].astype(np.float16)
    save_dict["Stage1_Kidney_Cortex"] = acc_s1_kc.astype(np.float16)

    out_p = CACHE_V4 / "preds_rencure_v4.npz"
    np.savez_compressed(out_p, **save_dict)
    print(f"[RenCure-v4.2] SAVED {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
