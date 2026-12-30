#!/usr/bin/env python3
"""Step 3c: Real deep-learning ADMET-AI predictions for Top-15 diverse novel leads + clinical comparators.

Runs in conda env `nephro_admet`.
"""
from __future__ import annotations

import pathlib
import time

import pandas as pd
from admet_ai import ADMETModel

VS_DIR = pathlib.Path("/public/home/dongb/RenalPerturbNet/results/vitual_screening")
CACHE_DIR = VS_DIR / "cache"
TABLES_DIR = VS_DIR / "tables"


def main() -> None:
    t0 = time.time()
    print("=== Step 3c: Running ADMET-AI on Top-15 Novel Leads + Clinical Comparators ===", flush=True)
    leads = pd.read_csv(TABLES_DIR / "vs_top_diverse_leads.csv")
    cl = pd.read_csv(CACHE_DIR / "clinical_ref_scores.csv.gz")

    rows = []
    for _, r in leads.iterrows():
        rows.append({"label": r["lead_label"], "group": "Novel_Lead", "smiles": r["canonical_smiles"]})

    comp_names = ["fedratinib", "tranilast", "semaxanib", "baricitinib", "vorinostat",
                  "nintedanib", "pirfenidone", "empagliflozin", "losartan", "finerenone"]
    cl_nl = cl["name_lower"].astype(str).str.lower()
    for nm in comp_names:
        hit = cl[cl_nl == nm]
        if len(hit) > 0:
            rows.append({"label": nm, "group": "Clinical_Ref", "smiles": str(hit.iloc[0]["canonical_smiles"])})

    df_in = pd.DataFrame(rows)
    model = ADMETModel()
    preds = model.predict(smiles=df_in["smiles"].tolist())
    # Reset index & merge cleanly
    preds = preds.reset_index(drop=True)
    keep_cols = [c for c in [
        "molecular_weight", "logP", "TPSA", "QED",
        "Solubility_AqSolDB", "Caco2_Wang", "HIA_Hou", "Bioavailability_Ma",
        "BBB_Martins", "PPBR_AZ", "CYP3A4_Veith", "CYP2D6_Veith",
        "hERG", "DILI", "ClinTox", "AMES", "Half_Life_Obach", "Clearance_Hepatocyte_AZ",
        "Lipinski", "PAINS_alert", "BRENK_alert",
    ] if c in preds.columns]
    out = pd.concat([df_in[["label", "group", "smiles"]], preds[keep_cols]], axis=1)
    out.to_csv(TABLES_DIR / "vs_top15_admet_ai.csv", index=False)
    print(f"Saved ADMET-AI predictions ({out.shape}) in {time.time()-t0:.1f}s -> cols={keep_cols}", flush=True)


if __name__ == "__main__":
    main()
