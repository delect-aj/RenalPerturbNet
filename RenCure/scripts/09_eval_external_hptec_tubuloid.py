#!/usr/bin/env python3
"""Step 5: Independent external validation of the 3-stage RenCure pipeline.

1. Untouched LINCS Primary Human HPTEC (355 samples, 32 drugs) — 0% seen in Stage 1 or Stage 2.
2. GSE215254 Human RPTEC/TERT1 3D Kidney Tubuloids vs 2D Monolayer (8 DESeq2 RNA-seq contrasts):
   Zero-shot Stage 3 gene expansion (978 -> 1,134 core renal genes) + injury/stress markers.
   (Note: Cisplatin and Cadmium chloride are inorganic, so drug-from-SMILES is out-of-domain;
   Oracle 978->1,134 directly tests cross-platform & 2D->3D renal gene network generalization.)
3. Real Human GTEx v8 Kidney - Cortex deployment audit for the new 3-stage ensemble:
   Organ specificity (Kidney vs Lung/Liver) & dose-response monotonicity (0.01 -> 10.0 uM, 50 drugs).
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

RENCURE_ROOT = Path("/home/dongbiao/RenalPerturbNet/RenCure")
LINCS_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/lincs_clean")
RPTEC_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/human_kidney_perturb")
RAW_GSE = Path("/home/dongbiao/RenalPerturbNet/data/raw/human_kidney_perturb/GSE215254/GSE215254_423_DESEQ.xlsx")
PROC_GTEX_DIR = Path("/home/dongbiao/RenalPerturbNet/data/processed/gse92743_gtex_paired")
sys.path.insert(0, str(RENCURE_ROOT))

from scripts.model import (
    CoreGeneTranslator,
    GTExCellStateEncoder,
    RenalPerturbNetCore,
    RenalTransferModel,
    ReversePlatformCalibrator,
    StageAConfig,
)
from src.data.dataset import MolFeatureStore, standardize_x0
from src.data.features import LANDMARK_DIM, RENCURE_CACHE_DIR, UPSTREAM_CACHE_DIR, load_core_gene_space
from src.models.stage_a_trainer import _row_pearson_np, predict_split

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
HGNC_ALIAS_TO_OLD = {
    "ACP3": "ACPP", "BLTP2": "KIAA0100", "CCNP": "CNTD2", "CFAP144": "FAM183A",
    "COXFA4L2": "NDUFA4L2", "EEIG1": "FAM102A", "ENTREP2": "FAM189A1", "EPCIP": "C21orf62",
    "GARRE1": "KIAA0355", "GFUS": "TSTA3", "IRAG1": "MRVI1", "IRX2-DT": "C5orf38",
    "NHERF2": "SLC9A3R2", "NOPCHAP1": "C12orf45", "ODAD2": "ARMC4", "PALS1": "MPP5",
    "PELATON": "SMIM25", "PRMT2IP": "C15orf39", "SKIC2": "SKIV2L", "SKIC8": "WDR61",
    "SLC60A1": "MFSD4A", "SLC66A1LP": "SLC66A1L", "SLC75A1": "MFSD10", "TASL": "CXorf21",
    "ZBTB35": "ZNF131",
}


def read_xlsx_sheet(path: Path, sheet_name: str) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rmap = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        target = None
        for s in wb.findall(".//m:sheet", NS):
            if s.attrib.get("name") == sheet_name:
                rid = s.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
                t = rmap[rid].lstrip("/")
                target = t if t.startswith("xl/") else "xl/" + t
                break
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall(".//m:si", NS):
                ss.append("".join(t.text or "" for t in si.findall(".//m:t", NS)))
        def cidx(ref):
            n = 0
            for ch in ref:
                if ch.isalpha():
                    n = n * 26 + (ord(ch.upper()) - 64)
                else:
                    break
            return n - 1
        sroot = ET.fromstring(z.read(target))
        rows = []
        for r in sroot.findall(".//m:row", NS):
            d = {}
            for c in r.findall("m:c", NS):
                ci = cidx(c.attrib.get("r", "A1"))
                t = c.attrib.get("t")
                if t == "inlineStr":
                    val = "".join(x.text or "" for x in c.findall(".//m:t", NS))
                else:
                    v = c.find("m:v", NS)
                    val = "" if (v is None or v.text is None) else (ss[int(v.text)] if t == "s" else v.text)
                d[ci] = val
            rows.append(d)
    max_c = max(max(r.keys()) + 1 for r in rows if r)
    mat = [["" for _ in range(max_c)] for _ in range(len(rows))]
    for i, r in enumerate(rows):
        for ci, v in r.items():
            mat[i][ci] = v
    return pd.DataFrame(mat[1:], columns=[str(x).strip() for x in mat[0]])


def eval_hptec(seeds: List[int], device: torch.device) -> pd.DataFrame:
    ckpt_dir = RENCURE_ROOT / "outputs/checkpoints"
    k_obs = pd.read_parquet(LINCS_DIR / "lincs_kidney_obs.parquet")
    k_x0 = np.load(LINCS_DIR / "lincs_kidney_X0_l3_978.npy")
    k_dx = np.load(LINCS_DIR / "lincs_kidney_deltaX_978.npy")
    p0_npz = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
    hg_npz = np.load(RENCURE_CACHE_DIR / "gtex_cell_context_cache.npz", allow_pickle=True)

    m_h = (k_obs["cell_id"].astype(str) == "HPTEC").to_numpy()
    h_obs = k_obs[m_h].reset_index(drop=True)
    h_x0 = k_x0[m_h].astype(np.float32)
    h_dx = k_dx[m_h].astype(np.float32)
    h_p0 = p0_npz["k_p0"][m_h].astype(np.float32)
    h_hg = hg_npz["k_hg"][m_h].astype(np.float32)

    store = MolFeatureStore(device)
    ik_idx, smi_idx, dose, time_h = store.map_obs(h_obs)

    preds_old, preds_s1, preds_s2_core, preds_s2_tr = [], [], [], []
    for s in seeds:
        # Old RenCure
        ck_o = torch.load(ckpt_dir / f"exam1_seed{s}_stepA2.pt", map_location="cpu", weights_only=False)
        m_o = RenalPerturbNetCore(StageAConfig(**ck_o["cfg"]), cell_centroids=ck_o["cell_centroids"]).to(device)
        m_o.load_state_dict(ck_o["state_dict"])
        p_o, _ = predict_split(m_o, standardize_x0(h_x0, ck_o["x0_mean"], ck_o["x0_std"]), h_p0, ik_idx, smi_idx, dose, time_h, store, device, h_gtex=h_hg)
        preds_old.append(p_o)

        # Stage 1 Full-LINCS
        ck_1 = torch.load(ckpt_dir / f"stage1_fulllincs_seed{s}.pt", map_location="cpu", weights_only=False)
        m_1 = RenalPerturbNetCore(StageAConfig(**ck_1["cfg"]), cell_centroids=ck_1["cell_centroids"]).to(device)
        m_1.load_state_dict(ck_1["state_dict"])
        hx1 = standardize_x0(h_x0, ck_1["x0_mean"], ck_1["x0_std"])
        p_1, _ = predict_split(m_1, hx1, h_p0, ik_idx, smi_idx, dose, time_h, store, device, h_gtex=h_hg)
        preds_s1.append(p_1)

        # Stage 2 RPTEC-Transferred (both core dx_l1 and transferred dx_hat)
        ck_2 = torch.load(ckpt_dir / f"stage2_rptec_transfer_full_seed{s}.pt", map_location="cpu", weights_only=False)
        base_c = RenalPerturbNetCore(StageAConfig(**ck_2["cfg"]), cell_centroids=ck_2["cell_centroids"]).to(device)
        m_2 = RenalTransferModel(base_c).to(device)
        m_2.load_state_dict(ck_2["state_dict"])
        m_2.eval()
        with torch.no_grad():
            ik_t = torch.from_numpy(ik_idx).to(device)
            smi_t = torch.from_numpy(smi_idx).to(device)
            out2 = m_2(
                store.unimol_table[ik_t], store.ecfp4_table[smi_t].float(), store.rdkit_table[smi_t],
                torch.from_numpy(dose).to(device), torch.from_numpy(time_h).to(device),
                torch.from_numpy(hx1).to(device), torch.from_numpy(h_p0).to(device),
                h_gtex=torch.from_numpy(h_hg).to(device),
            )
            preds_s2_core.append(out2["dx_l1"].cpu().numpy())
            preds_s2_tr.append(out2["dx_hat"].cpu().numpy())

    m_10_24 = (((h_obs["dose_uM"] - 10.0).abs() < 0.5) & ((h_obs["time_h"] - 24.0).abs() < 0.5)).to_numpy()
    m_tas = (h_obs["tas"] >= 0.3).to_numpy()
    top_idx = np.argsort(np.abs(h_dx), axis=1)[:, -100:]
    ra = np.arange(len(h_dx))[:, None]

    rows = []
    for name, pl in [
        ("Old RenCure (Exam 1 Step A2)", preds_old),
        ("Stage 1 Full-LINCS (Pre-Transfer)", preds_s1),
        ("Stage 2 RPTEC-Transfer (L1000 Core Head)", preds_s2_core),
        ("Stage 2 RPTEC-Transfer (TempO-Seq Head)", preds_s2_tr),
    ]:
        ens = np.mean(np.stack(pl, axis=0), axis=0)
        rv = _row_pearson_np(h_dx.astype(np.float64), ens.astype(np.float64))
        tr = _row_pearson_np(h_dx[ra, top_idx].astype(np.float64), ens[ra, top_idx].astype(np.float64))
        sa = np.mean(np.sign(h_dx[ra, top_idx]) == np.sign(ens[ra, top_idx]), axis=1)
        rows.append({
            "cohort": "LINCS_Primary_HPTEC",
            "model": name,
            "hptec_all355_r": round(float(np.nanmean(rv)), 4),
            "hptec_all355_top100_r": round(float(np.nanmean(tr)), 4),
            "hptec_all355_sign_acc": round(float(np.nanmean(sa)), 4),
            "hptec_10uM24h_r": round(float(np.nanmean(rv[m_10_24])), 4),
            "hptec_10uM24h_top100_r": round(float(np.nanmean(tr[m_10_24])), 4),
            "hptec_tas_ge03_r": round(float(np.nanmean(rv[m_tas])), 4),
        })
    return pd.DataFrame(rows)


def eval_gse215254_stage3(seeds: List[int], device: torch.device) -> pd.DataFrame:
    """Zero-shot Stage 3 gene expansion (978 -> 1,134 renal targets) on GSE215254 2D & 3D kidney tubuloids."""
    df = read_xlsx_sheet(RAW_GSE, "DESEQ_timeControls")
    core_df = load_core_gene_space()
    ckpt_dir = RENCURE_ROOT / "outputs/checkpoints"
    ck_b0 = torch.load(ckpt_dir / "stageB_gse92743_b1b2_seed42.pt", map_location="cpu", weights_only=False)
    lm_genes = core_df.iloc[:LANDMARK_DIM]["gene_symbol"].astype(str).tolist()
    nonlm_genes = core_df.iloc[ck_b0["tgt_idx"].astype(int)]["gene_symbol"].astype(str).tolist()

    df["GeneName"] = df["GeneName"].astype(str).str.strip()
    lfc_cols = [c for c in df.columns if "Log2FoldChange" in c]
    df_num = df.copy()
    for c in lfc_cols:
        df_num[c] = pd.to_numeric(df_num[c], errors="coerce").fillna(0.0)
    # Collapse duplicate gene symbols by mean
    gdf = df_num.groupby("GeneName", as_index=True)[lfc_cols].mean()
    g2r = {g: i for i, g in enumerate(gdf.index.astype(str))}

    def map_cols(targets: List[str]):
        mat = np.zeros((len(lfc_cols), len(targets)), dtype=np.float32)
        mask = np.zeros(len(targets), dtype=bool)
        for j, tg in enumerate(targets):
            key = tg if tg in g2r else HGNC_ALIAS_TO_OLD.get(tg, "")
            if key and key in g2r:
                mat[:, j] = gdf.iloc[g2r[key]].to_numpy(dtype=np.float32)
                mask[j] = True
        return mat, mask

    dx9, m9 = map_cols(lm_genes)
    dx11, m11 = map_cols(nonlm_genes)
    dx9 = np.nan_to_num(dx9, nan=0.0, posinf=10.0, neginf=-10.0)
    dx11 = np.nan_to_num(dx11, nan=0.0, posinf=10.0, neginf=-10.0)

    # Use GTEx Kidney - Cortex basal profile as x0_rna_z
    dg = np.load(PROC_GTEX_DIR / "gse92743_gtex_aligned.npz")
    kid_mask = dg["tissues"].astype(str) == "Kidney - Cortex"
    kid_x0 = dg["Y_gtex_v8_2113"][kid_mask, :LANDMARK_DIM].mean(axis=0, keepdims=True).astype(np.float32)

    # Evaluate Frozen GTEx Stage B vs Perturbation-Calibrated Stage 3
    preds_gtex, preds_s3 = [], []
    for s in seeds:
        ck_b = torch.load(ckpt_dir / f"stageB_gse92743_b1b2_seed{s}.pt", map_location="cpu", weights_only=False)
        rm = ck_b["rna_mean"].ravel().astype(np.float32)
        rs = np.maximum(ck_b["rna_std"].ravel().astype(np.float32), 1e-6)
        lv = ck_b["lm_valid"].ravel().astype(np.float32)
        x0_z = np.clip((kid_x0 - rm) / rs, -10.0, 10.0) * lv
        x0_t = torch.from_numpy(np.repeat(x0_z, len(lfc_cols), axis=0)).to(device)
        dx_t = torch.from_numpy(dx9).to(device)
        dx_z = (dx_t / torch.from_numpy(rs).to(device)) * torch.from_numpy(lv).to(device)

        core = CoreGeneTranslator(in_dim=LANDMARK_DIM, out_dim=len(nonlm_genes)).to(device)
        sd_c = {k[len("core."):]: v for k, v in ck_b["state_dict"].items() if k.startswith("core.")}
        core.load_state_dict(sd_c)
        core.eval()
        with torch.no_grad():
            y0, _ = core(x0_t); y1, _ = core(x0_t + dx_z)
            preds_gtex.append((y1 - y0).cpu().numpy())

        ck_3 = torch.load(ckpt_dir / f"stage3_renal_expand_seed{s}.pt", map_location="cpu", weights_only=False)
        sd3 = ck_3["state_dict"]
        c3 = CoreGeneTranslator(in_dim=LANDMARK_DIM, out_dim=len(nonlm_genes)).to(device)
        c3.load_state_dict({k[len("core."):]: v for k, v in sd3.items() if k.startswith("core.")})
        c3.eval()
        g_out = torch.clamp(sd3["gamma_out"].to(device), min=0.05, max=5.0)
        dW = sd3["delta_res.weight"].to(device)
        db = sd3["delta_res.bias"].to(device)
        with torch.no_grad():
            y0, _ = c3(x0_t); y1, _ = c3(x0_t + dx_z)
            dy = g_out.unsqueeze(0) * (y1 - y0) + (dx_t * torch.from_numpy(lv).to(device)) @ dW.T + db.unsqueeze(0)
            preds_s3.append(dy.cpu().numpy())

    pg = np.mean(np.stack(preds_gtex, axis=0), axis=0)
    p3 = np.mean(np.stack(preds_s3, axis=0), axis=0)

    markers = ["HAVCR1", "LCN2", "GDF15", "ATF3", "HMOX1", "CDKN1A", "NQO1", "DDIT3", "HSPA1A"]
    m_pos = [nonlm_genes.index(g) for g in markers if g in nonlm_genes and m11[nonlm_genes.index(g)]]

    rows = []
    for i, col in enumerate(lfc_cols):
        short = col.replace("-Log2FoldChange", "")
        model_type = "3D_Tubuloid" if short.startswith("D3_") else "2D_Monolayer"
        for mname, pred in [("GTEx Stage B (Zero-Shot)", pg), ("Stage 3 Calibrated (RPTEC->3D/2D)", p3)]:
            yt = dx11[i, m11].astype(np.float64)
            yp = pred[i, m11].astype(np.float64)
            r_all = float(np.corrcoef(yt, yp)[0, 1])
            top_i = np.argsort(np.abs(yt))[-100:]
            r_top = float(np.corrcoef(yt[top_i], yp[top_i])[0, 1])
            sa = float(np.mean(np.sign(yt[top_i]) == np.sign(yp[top_i])))
            msign = float(np.mean(np.sign(dx11[i, m_pos]) == np.sign(pred[i, m_pos]))) if m_pos else float("nan")
            rows.append({
                "contrast": short,
                "culture": model_type,
                "model": mname,
                "n_measured_978": int(m9.sum()),
                "n_measured_1134": int(m11.sum()),
                "r_1134": round(r_all, 4),
                "top100_r": round(r_top, 4),
                "top100_sign_acc": round(sa, 4),
                "injury_marker_sign_acc": round(msign, 4),
            })
    return pd.DataFrame(rows)


def audit_human_kidney_cortex_3stage(seeds: List[int], device: torch.device) -> Dict:
    """Organ specificity & dose-response monotonicity on real human GTEx v8 Kidney - Cortex (2,112 genes)."""
    ckpt_dir = RENCURE_ROOT / "outputs/checkpoints"
    dg = np.load(PROC_GTEX_DIR / "gse92743_gtex_aligned.npz")
    tissues = dg["tissues"].astype(str)
    is_test = dg["is_test"].astype(bool)
    kid_rna = dg["Y_gtex_v8_2113"][(tissues == "Kidney - Cortex") & is_test, :LANDMARK_DIM].mean(axis=0, keepdims=True).astype(np.float32)
    lung_rna = dg["Y_gtex_v8_2113"][(tissues == "Lung") & is_test, :LANDMARK_DIM].mean(axis=0, keepdims=True).astype(np.float32)
    liver_rna = dg["Y_gtex_v8_2113"][(tissues == "Liver") & is_test, :LANDMARK_DIM].mean(axis=0, keepdims=True).astype(np.float32)

    panel_df = pd.read_parquet(UPSTREAM_CACHE_DIR / "cell_specificity_panel.parquet")
    store = MolFeatureStore(device)
    ik_idx, smi_idx, dose_base, time_base = store.map_obs(panel_df)

    gck = torch.load(ckpt_dir / "gtex_cell_state_encoder.pt", map_location="cpu", weights_only=False)
    gtex_enc = GTExCellStateEncoder(in_dim=LANDMARK_DIM, hidden_dim=384, latent_dim=128).to(device)
    gtex_enc.load_state_dict(gck["state_dict"]); gtex_enc.eval()
    rck = torch.load(ckpt_dir / "reverse_platform_calibrator.pt", map_location="cpu", weights_only=False)
    rev_cal = ReversePlatformCalibrator(dim=LANDMARK_DIM, hidden_dim=512).to(device)
    rev_cal.load_state_dict(rck["state_dict"]); rev_cal.eval()
    p0_cache = np.load(RENCURE_CACHE_DIR / "p0_shared978_cache.npz", allow_pickle=True)
    if "W_p0" in p0_cache.files:
        W_p0 = p0_cache["W_p0"].astype(np.float32)
    else:
        W_p0 = np.concatenate([p0_cache["W_progeny"], p0_cache["W_collectri"]], axis=1).astype(np.float32)
    p0_mean = p0_cache["p0_mean"].astype(np.float32).ravel()
    p0_std = np.maximum(p0_cache["p0_std"].astype(np.float32).ravel(), 1e-6)

    def predict_organ(rna_1x978: np.ndarray, dose_arr: np.ndarray, time_arr: np.ndarray) -> np.ndarray:
        preds = []
        for s in seeds:
            ck2 = torch.load(ckpt_dir / f"stage2_rptec_transfer_full_seed{s}.pt", map_location="cpu", weights_only=False)
            ckb = torch.load(ckpt_dir / f"stageB_gse92743_b1b2_seed{s}.pt", map_location="cpu", weights_only=False)
            ck3 = torch.load(ckpt_dir / f"stage3_renal_expand_seed{s}.pt", map_location="cpu", weights_only=False)
            rm = ckb["rna_mean"].ravel().astype(np.float32)
            rs = np.maximum(ckb["rna_std"].ravel().astype(np.float32), 1e-6)
            lm = ckb["l1_mean"].ravel().astype(np.float32)
            ls = np.maximum(ckb["l1_std"].ravel().astype(np.float32), 1e-6)
            lv = ckb["lm_valid"].ravel().astype(np.float32)

            xz = np.clip((rna_1x978 - rm) / rs, -10.0, 10.0) * lv
            with torch.no_grad():
                xzt = torch.from_numpy(xz).to(device)
                lvt = torch.from_numpy(lv).to(device)
                hg = gtex_enc.encode(xzt)
                xl1_hat = (rev_cal(xzt) * lvt).cpu().numpy() * ls + lm
            xl1_hat[:, lv < 0.5] = ck2["x0_mean"][lv < 0.5]
            # P0
            Xc = xl1_hat - xl1_hat.mean(axis=1, keepdims=True)
            Wc = W_p0 - W_p0.mean(axis=0, keepdims=True)
            r = np.clip((Xc @ Wc) / (np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12) @ np.maximum(np.linalg.norm(Wc, axis=0, keepdims=True), 1e-12)), -0.999999, 0.999999)
            ts = r * np.sqrt(976.0 / np.maximum(1.0 - r * r, 1e-12))
            p0_1 = np.clip((ts - p0_mean) / p0_std, -10.0, 10.0).astype(np.float32)
            x0_n1 = np.clip((xl1_hat - ck2["x0_mean"]) / np.maximum(ck2["x0_std"], 1e-6), -10.0, 10.0).astype(np.float32)

            base_c = RenalPerturbNetCore(StageAConfig(**ck2["cfg"]), cell_centroids=ck2["cell_centroids"]).to(device)
            m2 = RenalTransferModel(base_c).to(device)
            m2.load_state_dict(ck2["state_dict"]); m2.eval()

            sd3 = ck3["state_dict"]
            c3 = CoreGeneTranslator(in_dim=LANDMARK_DIM, out_dim=len(ckb["tgt_idx"])).to(device)
            c3.load_state_dict({k[len("core."):]: v for k, v in sd3.items() if k.startswith("core.")}); c3.eval()
            g_out = torch.clamp(sd3["gamma_out"].to(device), min=0.05, max=5.0)
            dW = sd3["delta_res.weight"].to(device); db = sd3["delta_res.bias"].to(device)

            n = len(dose_arr)
            with torch.no_grad():
                ik_t = torch.from_numpy(ik_idx).to(device)
                smi_t = torch.from_numpy(smi_idx).to(device)
                out2 = m2(
                    store.unimol_table[ik_t], store.ecfp4_table[smi_t].float(), store.rdkit_table[smi_t],
                    torch.from_numpy(dose_arr).to(device), torch.from_numpy(time_arr).to(device),
                    torch.from_numpy(np.repeat(x0_n1, n, axis=0)).to(device),
                    torch.from_numpy(np.repeat(p0_1, n, axis=0)).to(device),
                    h_gtex=hg.repeat(n, 1),
                )
                dx9 = out2["dx_hat"]
                x0_rep = xzt.repeat(n, 1)
                dx_z = (dx9 / torch.from_numpy(rs).to(device)) * lvt
                y0, _ = c3(x0_rep); y1, _ = c3(x0_rep + dx_z)
                dx11 = g_out.unsqueeze(0) * (y1 - y0) + (dx9 * lvt) @ dW.T + db.unsqueeze(0)
                preds.append(torch.cat([dx9, dx11], dim=1).cpu().numpy())
        return np.stack(preds, axis=0)

    pk = predict_organ(kid_rna, dose_base, time_base)
    pl = predict_organ(lung_rna, dose_base, time_base)
    pv = predict_organ(liver_rna, dose_base, time_base)
    pkm, plm, pvm = pk.mean(axis=0), pl.mean(axis=0), pv.mean(axis=0)

    doses = [0.01, 0.1, 1.0, 10.0, 30.0]
    t24 = np.full(len(panel_df), 24.0, dtype=np.float32)
    p_zero = predict_organ(kid_rna, np.full(len(panel_df), 1e-4, dtype=np.float32), t24).mean(axis=0)
    preds_d = [
        predict_organ(kid_rna, np.full(len(panel_df), dv, dtype=np.float32), t24).mean(axis=0)
        for dv in doses
    ]
    dn = np.stack([np.linalg.norm(pd_, axis=1) for pd_ in preds_d], axis=1)
    dn_rel = np.stack([np.linalg.norm(pd_ - p_zero, axis=1) for pd_ in preds_d], axis=1)
    strict_pass = float(np.mean(np.all(np.diff(dn, axis=1) >= -1e-6, axis=1)))
    dose_sp = float(np.mean([spearmanr(doses, row).statistic for row in dn]))
    rel_strict_pass = float(np.mean(np.all(np.diff(dn_rel, axis=1) >= -1e-6, axis=1)))
    rel_dose_sp = float(np.mean([spearmanr(doses, row).statistic for row in dn_rel]))

    return {
        "human_organ_specificity_2112": {
            "r_kidney_vs_lung_2112": round(float(np.mean(_row_pearson_np(pkm, plm))), 4),
            "r_kidney_vs_liver_2112": round(float(np.mean(_row_pearson_np(pkm, pvm))), 4),
            "r_kidney_vs_lung_978": round(float(np.mean(_row_pearson_np(pkm[:, :978], plm[:, :978]))), 4),
            "r_kidney_vs_liver_978": round(float(np.mean(_row_pearson_np(pkm[:, :978], pvm[:, :978]))), 4),
            "r_kidney_vs_lung_1134": round(float(np.mean(_row_pearson_np(pkm[:, 978:], plm[:, 978:]))), 4),
            "r_kidney_vs_liver_1134": round(float(np.mean(_row_pearson_np(pkm[:, 978:], pvm[:, 978:]))), 4),
            "mean_epistemic_std_2112_kidney": round(float(pk.std(axis=0).mean()), 4),
        },
        "human_kidney_dose_monotonicity_2112": {
            "doses_uM": doses,
            "n_compounds": int(len(panel_df)),
            "strict_monotonic_pass_rate": round(strict_pass, 4),
            "mean_spearman_r": round(dose_sp, 4),
            "mean_norm_by_dose": [round(float(dn[:, i].mean()), 3) for i in range(len(doses))],
            "rel_strict_monotonic_pass_rate": round(rel_strict_pass, 4),
            "rel_mean_spearman_r": round(rel_dose_sp, 4),
            "rel_mean_norm_by_dose": [round(float(dn_rel[:, i].mean()), 3) for i in range(len(doses))],
        },
    }


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seeds = [42, 43, 44, 45, 46]

    print("=== 1. Untouched LINCS Primary HPTEC ===", flush=True)
    df_hptec = eval_hptec(seeds, device)
    print(df_hptec.to_string(index=False))

    print("\n=== 2. GSE215254 2D & 3D Human Kidney Tubuloids (Stage 3 Zero-Shot) ===", flush=True)
    df_gse = eval_gse215254_stage3(seeds, device)
    print(df_gse.to_string(index=False))

    print("\n=== 3. Real Human GTEx v8 Kidney - Cortex Audit (3-Stage) ===", flush=True)
    audit = audit_human_kidney_cortex_3stage(seeds, device)
    print(json.dumps(audit, indent=2))

    # Save tables
    out_dir = RENCURE_ROOT / "outputs/tables"
    df_hptec.to_csv(out_dir / "external_hptec_3stage.csv", index=False)
    df_gse.to_csv(out_dir / "external_gse215254_tubuloid.csv", index=False)
    # Combined external summary
    comb_rows = []
    for _, r in df_hptec.iterrows():
        comb_rows.append({"cohort": "LINCS_Primary_HPTEC", "subset": "All355", "model": r["model"], "r_primary": r["hptec_all355_r"], "top100_r": r["hptec_all355_top100_r"], "sign_acc": r["hptec_all355_sign_acc"]})
    for (cult, mod), grp in df_gse.groupby(["culture", "model"]):
        comb_rows.append({"cohort": "GSE215254_Stage3_978to1134", "subset": cult, "model": mod, "r_primary": round(float(grp["r_1134"].mean()), 4), "top100_r": round(float(grp["top100_r"].mean()), 4), "sign_acc": round(float(grp["top100_sign_acc"].mean()), 4)})
    pd.DataFrame(comb_rows).to_csv(out_dir / "external_validation_hptec_tubuloid.csv", index=False)
    (out_dir / "stage3_human_kidney_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"\n[09_eval_external] Saved all outputs under {out_dir}", flush=True)


if __name__ == "__main__":
    main()
