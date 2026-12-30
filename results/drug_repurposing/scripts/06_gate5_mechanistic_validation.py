#!/usr/bin/env python3
"""Gate 5 Mechanistic Validation & Causal Closure for RenCure Figure 4 redesign.

Computes:
  1. PROGENy (14 pathways) & CollecTRI TF activities (decoupleR 2.2.0 ULM) on the 12 curated
     repurposing candidates + 6 clinical SoC comparators in Kidney_Cortex (2,689 genes vs 972 LM).
  2. Flagship 3-layer causal deconstruction table (`panel_4d_mechanistic_deconstruction.csv`)
     for 4 representative candidates (`fedratinib`, `anlotinib`, `tranilast`, `meisoindigo`),
     explicitly tagging each renal driver gene as `[Ext]` (1,717 RenCure non-L1000) vs `[LM]`.
  3. Target–Renal Pathology Module Network Proximity Z-score (Guney et al. Nature Comm 2016)
     using STRING v12 human PPI (cached locally; falls back cleanly to CollecTRI + Reactome)
     merged with undirected CollecTRI regulatory edges, plus human kidney target dysregulation
     (`t_stat_map` across DKD/CKD/LN/FSGS and direct cohort z-shift in GSE142025/GSE211785).
     Saved to `panel_S6b_target_network_proximity.csv`.
  4. Full PROGENy + key CollecTRI summary table (`table_S_gate5_tf_pathway_activities.csv`).

Strict invariant: does NOT touch preds_rencure_v4.npz or panel_4b_tier1_benchmark_metrics.csv.
"""
from __future__ import annotations

import json
import pathlib
import urllib.parse
import urllib.request
from typing import Dict, List, Set, Tuple

import decoupler as dc
import networkx as nx
import numpy as np
import pandas as pd
import yaml

DR = pathlib.Path("/public/home/dongb/RenalPerturbNet/results/drug_repurposing")
CACHE_DIR = DR / "cache"
CACHE_V4 = DR / "cache_v4"
TABLES_V4 = DR / "tables_v4"
RENCURE_CACHE = pathlib.Path("/public/home/dongb/RenalPerturbNet/RenCure/cache")
PROGENY_CSV = pathlib.Path("/public/home/dongb/RenalPerturbNet/data/raw/annotations/progeny.csv")
COLLECTRI_TSV = RENCURE_CACHE / "collectri_human.tsv"
REACTOME_GMT = RENCURE_CACHE / "Reactome_2022.gmt"
MODS_YAML = pathlib.Path("/public/home/dongb/agent/renalkb/config/renal_modules.yaml")
STRING_CACHE = CACHE_V4 / "string_renal_ppi.tsv"

FLAGSHIP_DRUGS = ["fedratinib", "semaxanib", "tranilast", "pacritinib"]
FLAGSHIP_META = {
    "fedratinib": ("Fedratinib", "JAK2/BRD4", "DKD / LN"),
    "semaxanib": ("Semaxanib", "PDGFRB/FGFR1/KDR", "CKD Fib."),
    "tranilast": ("Tranilast", "HPGDS/HRH1", "DKD / FAO"),
    "pacritinib": ("Pacritinib", "JAK1/2/3", "FSGS"),
}

KEY_PROGENY = ["JAK-STAT", "NFkB", "TNFa", "TGFb", "MAPK"]
KEY_TFS = ["RELA", "NFKB1", "SMAD3", "FOS", "IRF1", "PPARA", "PPARG"]
DESIRED_DRIVERS = [
    "COL1A1", "COL3A1", "FN1", "ACTA2",
    "HAVCR1", "LCN2", "SPP1", "CCL2",
    "CPT1A", "PPARGC1A",
    "NPHS1", "NPHS2", "SYNPO",
]
FALLBACK_POD = ["PODXL", "WT1", "CD2AP"]

DISEASE_CORE_MODULES: Dict[str, List[str]] = {
    "DKD": ["ECM_fibrosis", "TGFb_SMAD", "PT_FAO_mito", "Tubular_injury_KIM1"],
    "CKD_Fibrosis": ["ECM_fibrosis", "TGFb_SMAD", "PT_FAO_mito", "Tubular_injury_KIM1"],
    "LN": ["Inflammation_NFkB", "Complement", "ECM_fibrosis"],
    "FSGS": ["Podocyte_slit", "ECM_fibrosis", "Inflammation_NFkB"],
    "SoC": ["ECM_fibrosis", "TGFb_SMAD", "PT_FAO_mito", "Tubular_injury_KIM1"],
}


def load_progeny() -> pd.DataFrame:
    df = pd.read_csv(PROGENY_CSV)
    return df[["source", "target", "weight"]].drop_duplicates(subset=["source", "target"]).reset_index(drop=True)


def load_collectri() -> pd.DataFrame:
    raw = pd.read_csv(
        COLLECTRI_TSV,
        sep="\t",
        usecols=["source_genesymbol", "target_genesymbol", "consensus_stimulation", "consensus_inhibition"],
    )
    raw = raw.dropna(subset=["source_genesymbol", "target_genesymbol"]).copy()
    is_inh = raw["consensus_inhibition"].astype(bool) & ~raw["consensus_stimulation"].astype(bool)
    raw["weight"] = np.where(is_inh, -1.0, 1.0)
    return (
        raw.rename(columns={"source_genesymbol": "source", "target_genesymbol": "target"})[
            ["source", "target", "weight"]
        ]
        .drop_duplicates(subset=["source", "target"])
        .reset_index(drop=True)
    )


def fetch_string_ppi(query_genes: List[str], required_score: int = 700, add_nodes: int = 250) -> pd.DataFrame:
    if STRING_CACHE.exists() and STRING_CACHE.stat().st_size > 1000:
        print(f"Using cached STRING PPI: {STRING_CACHE}")
        return pd.read_csv(STRING_CACHE, sep="\t")
    print(f"Querying STRING v12 API for {len(query_genes)} genes (score>={required_score}, add_nodes={add_nodes})...")
    url = "https://string-db.org/api/tsv/network"
    params = urllib.parse.urlencode(
        {
            "identifiers": "\r".join(sorted(set(query_genes))),
            "species": 9606,
            "required_score": required_score,
            "add_nodes": add_nodes,
            "caller_identity": "rencure_drug_repurposing",
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=params, method="POST")
    with urllib.request.urlopen(req, timeout=45) as resp:
        text = resp.read().decode("utf-8")
    if not text.startswith("stringId_A"):
        raise RuntimeError(f"Unexpected STRING response header: {text[:120]}")
    STRING_CACHE.write_text(text)
    df = pd.read_csv(STRING_CACHE, sep="\t")
    print(f"Saved STRING PPI cache: {len(df)} edges")
    return df


def build_interactome(query_genes: List[str], collectri: pd.DataFrame) -> Tuple[nx.Graph, str]:
    G = nx.Graph()
    source_parts = []
    # 1. Try STRING v12 high-confidence PPI
    try:
        sppi = fetch_string_ppi(query_genes, required_score=700, add_nodes=250)
        for a, b in zip(sppi["preferredName_A"].astype(str), sppi["preferredName_B"].astype(str)):
            if a != b and a != "nan" and b != "nan":
                G.add_edge(a.upper(), b.upper())
        source_parts.append(f"STRING_v12({len(sppi)}e)")
    except Exception as e:
        print(f"STRING API fallback triggered: {e}")
        # Offline fallback: small Reactome pathways (<=60 genes) co-pathway clique edges
        if REACTOME_GMT.exists():
            n_re = 0
            for line in REACTOME_GMT.read_text(errors="ignore").splitlines():
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                gset = sorted({g.upper() for g in parts[2:] if g})
                if 3 <= len(gset) <= 50 and any(g in query_genes for g in gset):
                    for i in range(len(gset)):
                        for j in range(i + 1, len(gset)):
                            G.add_edge(gset[i], gset[j])
                            n_re += 1
            source_parts.append(f"Reactome_fallback({n_re}e)")

    # 2. Merge CollecTRI undirected regulatory network
    for s, t in zip(collectri["source"].astype(str), collectri["target"].astype(str)):
        su, tu = s.upper(), t.upper()
        if su != tu:
            G.add_edge(su, tu)
    source_parts.append(f"CollecTRI({len(collectri)}e)")

    # Restrict to giant connected component for well-defined shortest paths
    lcc_nodes = max(nx.connected_components(G), key=len)
    G = G.subgraph(lcc_nodes).copy()
    desc = "+".join(source_parts)
    print(f"Built interactome [{desc}]: LCC {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G, desc


def guney_network_proximity(
    G: nx.Graph,
    targets: List[str],
    module_genes: List[str],
    deg_bins: Dict[int, List[str]],
    node_to_bin: Dict[str, int],
    sp_to_mod: Dict[str, int],
    n_perm: int = 1000,
    seed: int = 2026,
) -> Tuple[float, float, float, int, int]:
    """Degree-preserving Guney et al. (Nature Comm 2016) closest proximity d_c(T, M)."""
    t_in = sorted({t.upper() for t in targets if t.upper() in G and t.upper() in sp_to_mod})
    m_in = sorted({m.upper() for m in module_genes if m.upper() in G})
    if not t_in or not m_in:
        return np.nan, np.nan, np.nan, len(t_in), len(m_in)

    d_obs = float(np.mean([sp_to_mod[t] for t in t_in]))
    rng = np.random.default_rng(seed)

    # Pre-sample degree-matched random targets for each t in t_in
    t_bins = [deg_bins[node_to_bin[t]] for t in t_in]
    rand_vals = np.empty(n_perm, dtype=np.float64)
    # Use distance-to-module lookup (vectorized over precomputed sp_to_mod)
    for b in range(n_perm):
        ds = []
        for pool in t_bins:
            rn = pool[int(rng.integers(0, len(pool)))]
            ds.append(sp_to_mod[rn])
        rand_vals[b] = float(np.mean(ds))
    mu = float(rand_vals.mean())
    sd = float(rand_vals.std())
    z = (d_obs - mu) / max(sd, 1e-8)
    p = float((np.sum(rand_vals <= d_obs) + 1) / (n_perm + 1))
    return d_obs, z, p, len(t_in), len(m_in)


def make_degree_bins(G: nx.Graph, n_bins: int = 25) -> Tuple[Dict[int, List[str]], Dict[str, int]]:
    nodes = list(G.nodes())
    degs = np.array([G.degree(n) for n in nodes], dtype=np.float64)
    quantiles = np.unique(np.quantile(degs, np.linspace(0, 1, n_bins + 1)))
    node_to_bin: Dict[str, int] = {}
    deg_bins: Dict[int, List[str]] = {}
    for n, dg in zip(nodes, degs):
        bid = int(np.searchsorted(quantiles[1:-1], dg, side="right"))
        node_to_bin[n] = bid
        deg_bins.setdefault(bid, []).append(n)
    return deg_bins, node_to_bin


def main() -> None:
    print("=== Loading data for Gate 5 mechanistic validation ===")
    df_4c = pd.read_csv(TABLES_V4 / "panel_4c_candidates_vs_soc_matrix.csv")
    cl = pd.read_csv(CACHE_DIR / "compound_library.csv")
    p4 = np.load(CACHE_V4 / "preds_rencure_v4.npz", allow_pickle=True)
    genes = [str(g) for g in p4["gene_symbols_2070"]]
    lm_mask = p4["is_landmark_mask"].astype(bool)
    g2i = {g: i for i, g in enumerate(genes)}
    g2lm = {g: bool(lm_mask[i]) for i, g in enumerate(genes)}
    X_cortex = p4["Kidney_Cortex"].astype(np.float32)

    ds = json.loads((CACHE_DIR / "disease_signatures.json").read_text())
    mods = yaml.safe_load(MODS_YAML.read_text())["modules"]
    pc = dict(np.load(CACHE_DIR / "patient_cohorts.npz", allow_pickle=True))

    progeny = load_progeny()
    collectri = load_collectri()
    print(f"Loaded PROGENy ({len(progeny)} edges) and CollecTRI ({len(collectri)} edges)")

    # Extract Kidney_Cortex predicted delta-Z matrix for the 18 drugs in panel_4c
    drug_idxs = [int(cl.index[cl["name_lower"] == nm][0]) for nm in df_4c["name_lower"]]
    drug_names = df_4c["name_lower"].tolist()
    mat_full = pd.DataFrame(X_cortex[drug_idxs], index=drug_names, columns=genes)
    lm_genes = [g for g, is_lm in zip(genes, lm_mask) if is_lm]
    mat_lm = mat_full[lm_genes]

    # --- 1. decoupleR 2.2.0 ULM: Full (2,689) vs LM-only (972) ---
    print("=== Running decoupleR ULM (2,689 full vs 972 LM-only) ===")
    prog_full, prog_full_p = dc.mt.ulm(data=mat_full, net=progeny, tmin=5)
    prog_lm, _ = dc.mt.ulm(data=mat_lm, net=progeny, tmin=5)
    tf_full, tf_full_p = dc.mt.ulm(data=mat_full, net=collectri, tmin=5)
    tf_lm, _ = dc.mt.ulm(data=mat_lm, net=collectri, tmin=5)

    # Save full Gate 5 TF & pathway summary table
    summary_rows = []
    for _, r in df_4c.iterrows():
        nm = r["name_lower"]
        row = {
            "pert_iname": r["pert_iname"],
            "name_lower": nm,
            "group": r["group"],
            "role": r["role"],
            "target": r["target"],
        }
        for pw in prog_full.columns:
            row[f"PROGENy_{pw}"] = round(float(prog_full.loc[nm, pw]), 3)
        for tf in KEY_TFS:
            if tf in tf_full.columns:
                row[f"TF_{tf}"] = round(float(tf_full.loc[nm, tf]), 3)
        # Extended-gene coverage counts for PROGENy & key TFs
        top_dn = tf_full.loc[nm].nsmallest(5).round(2).to_dict()
        top_up = tf_full.loc[nm].nlargest(4).round(2).to_dict()
        row["top_down_TFs"] = "; ".join(f"{k}({v:+.2f})" for k, v in top_dn.items())
        row["top_up_TFs"] = "; ".join(f"{k}({v:+.2f})" for k, v in top_up.items())
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(TABLES_V4 / "table_S_gate5_tf_pathway_activities.csv", index=False)
    print(f"Saved table_S_gate5_tf_pathway_activities.csv ({len(summary_rows)} drugs)")

    # --- 2. Build panel_4d_mechanistic_deconstruction.csv (3 layers x 4 flagship drugs) ---
    driver_genes = [g for g in DESIRED_DRIVERS if g in g2i]
    missing_drivers = [g for g in DESIRED_DRIVERS if g not in g2i]
    if missing_drivers:
        print(f"Driver genes not in 2,689 space: {missing_drivers}; checking fallbacks {FALLBACK_POD}")
        for fg in FALLBACK_POD:
            if fg in g2i and fg not in driver_genes:
                driver_genes.append(fg)
    print(f"Final renal driver genes ({len(driver_genes)}): " + ", ".join(f"{g}[{'LM' if g2lm[g] else 'Ext'}]" for g in driver_genes))

    rows_4d = []
    # Layer 1: PROGENy pathways
    for pw in KEY_PROGENY:
        row = {
            "layer": "PROGENy Pathway",
            "feature": pw,
            "space_tag": "2,689 ULM",
            "is_ext": False,
        }
        for dnm in FLAGSHIP_DRUGS:
            row[dnm] = round(float(prog_full.loc[dnm, pw]), 3)
            row[f"{dnm}_pval"] = float(prog_full_p.loc[dnm, pw])
            row[f"{dnm}_lm972"] = round(float(prog_lm.loc[dnm, pw]), 3) if pw in prog_lm.columns else np.nan
        # Also include empagliflozin reference for contrast in table
        row["empagliflozin_ref"] = round(float(prog_full.loc["empagliflozin", pw]), 3)
        rows_4d.append(row)

    # Layer 2: CollecTRI TFs
    for tf in KEY_TFS:
        if tf not in tf_full.columns:
            continue
        row = {
            "layer": "CollecTRI TF",
            "feature": tf,
            "space_tag": "2,689 ULM",
            "is_ext": False,
        }
        for dnm in FLAGSHIP_DRUGS:
            row[dnm] = round(float(tf_full.loc[dnm, tf]), 3)
            row[f"{dnm}_pval"] = float(tf_full_p.loc[dnm, tf])
            row[f"{dnm}_lm972"] = round(float(tf_lm.loc[dnm, tf]), 3) if tf in tf_lm.columns else np.nan
        row["empagliflozin_ref"] = round(float(tf_full.loc["empagliflozin", tf]), 3)
        rows_4d.append(row)

    # Layer 3: Key Renal Driver Genes (predicted delta-Z in Kidney_Cortex)
    for g in driver_genes:
        is_ext = not g2lm[g]
        row = {
            "layer": "Renal Driver Gene",
            "feature": g,
            "space_tag": "Ext" if is_ext else "LM",
            "is_ext": is_ext,
        }
        for dnm in FLAGSHIP_DRUGS:
            row[dnm] = round(float(mat_full.loc[dnm, g]), 3)
            row[f"{dnm}_pval"] = np.nan
            row[f"{dnm}_lm972"] = np.nan if is_ext else round(float(mat_full.loc[dnm, g]), 3)
        row["empagliflozin_ref"] = round(float(mat_full.loc["empagliflozin", g]), 3)
        rows_4d.append(row)

    df_4d = pd.DataFrame(rows_4d)
    df_4d.to_csv(TABLES_V4 / "panel_4d_mechanistic_deconstruction.csv", index=False)
    print("\n=== panel_4d_mechanistic_deconstruction.csv ===")
    print(df_4d[["layer", "feature", "space_tag"] + FLAGSHIP_DRUGS + ["empagliflozin_ref"]].to_string(index=False))

    # --- 3. Target–Renal Module Network Proximity Z-score + Target Dysregulation ---
    print("\n=== Building biological interactome & computing Guney network proximity ===")
    all_targets: Set[str] = set()
    for tstr in df_4c["target"].fillna(""):
        for t in str(tstr).split("|"):
            tt = t.strip().upper()
            if tt and tt != "NAN":
                all_targets.add(tt)
    all_mod_genes: Set[str] = set()
    for mobj in mods.values():
        glist = mobj["genes"] if isinstance(mobj, dict) else mobj
        for g in glist:
            all_mod_genes.add(str(g).strip().upper())

    query_genes = sorted(all_targets | all_mod_genes)
    G, net_desc = build_interactome(query_genes, collectri)
    deg_bins, node_to_bin = make_degree_bins(G, n_bins=25)

    # Precompute multi-source shortest path lengths from each disease's core module set to all LCC nodes
    sp_cache: Dict[str, Dict[str, int]] = {}
    mod_gene_sets: Dict[str, List[str]] = {}
    for grp, mlist in DISEASE_CORE_MODULES.items():
        mg = sorted({
            str(g).upper()
            for mname in mlist
            for g in (mods[mname]["genes"] if isinstance(mods[mname], dict) else mods[mname])
            if str(g).upper() in G
        })
        mod_gene_sets[grp] = mg
        sp_cache[grp] = nx.multi_source_dijkstra_path_length(G, mg)
        print(f"  Module set [{grp:12s}]: {len(mg)} genes in LCC (avg dist={np.mean(list(sp_cache[grp].values())):.2f})")

    # Build cohort differential expression lookup (Adv vs Early DN in GSE142025; High vs Low Fib in GSE211785)
    g142_g2i = {str(g).upper(): i for i, g in enumerate(pc["gse142_genes"])}
    g142_adv = np.array(["adv" in str(s).lower() for s in pc["gse142_stages"]])
    g142_early = np.array(["early" in str(s).lower() for s in pc["gse142_stages"]])
    g211_g2i = {str(g).upper(): i for i, g in enumerate(pc["gse211_genes"])}
    fib_vals = pc["gse211_fibrosis"].astype(np.float64)
    g211_hi = fib_vals >= np.nanmedian(fib_vals)
    g211_lo = fib_vals < np.nanmedian(fib_vals)

    prox_rows = []
    for _, r in df_4c.iterrows():
        tstr = str(r["target"]) if pd.notna(r["target"]) else ""
        tgts = sorted({t.strip().upper() for t in tstr.split("|") if t.strip() and t.strip().upper() != "NAN"})
        grp = r["group"]
        if not tgts:
            prox_rows.append({
                "pert_iname": r["pert_iname"], "group": grp, "role": r["role"],
                "targets": "", "n_targets_in_net": 0, "n_mod_genes_in_net": len(mod_gene_sets[grp]),
                "d_closest": np.nan, "proximity_z": np.nan, "proximity_p": np.nan,
                "best_dz_gene": "", "best_dz_cohort": "", "best_dz_tstat": np.nan,
                "gse142_adv_minus_early": np.nan, "gse211_hifib_minus_lofib": np.nan,
                "interactome": net_desc,
            })
            continue
        d_obs, z_p, p_p, n_t_in, n_m_in = guney_network_proximity(
            G, tgts, mod_gene_sets[grp], deg_bins, node_to_bin, sp_cache[grp], n_perm=1000, seed=2026
        )
        # Strongest human kidney disease target dysregulation in disease_signatures.json
        check_dz = [grp] if grp in ds["diseases"] else ["DKD", "CKD_Fibrosis", "LN", "FSGS"]
        best_t, best_g, best_d = np.nan, "", ""
        for dd in check_dz:
            tm = ds["diseases"][dd]["t_stat_map"]
            for tg in tgts:
                if tg in tm:
                    tv = float(tm[tg])
                    if not np.isfinite(best_t) or abs(tv) > abs(best_t):
                        best_t, best_g, best_d = tv, tg, dd
        # Cohort expression shift for best_g (or any target present)
        d142 = np.nan
        d211 = np.nan
        probe_tgts = ([best_g] if best_g else []) + [t for t in tgts if t != best_g]
        for tg in probe_tgts:
            if not np.isfinite(d142) and tg in g142_g2i:
                v = pc["gse142_z"][g142_g2i[tg], :]
                d142 = float(np.nanmean(v[g142_adv]) - np.nanmean(v[g142_early]))
            if not np.isfinite(d211) and tg in g211_g2i:
                v = pc["gse211_z"][g211_g2i[tg], :]
                d211 = float(np.nanmean(v[g211_hi]) - np.nanmean(v[g211_lo]))

        prox_rows.append({
            "pert_iname": r["pert_iname"],
            "group": grp,
            "role": r["role"],
            "targets": "|".join(tgts[:6]),
            "n_targets_in_net": n_t_in,
            "n_mod_genes_in_net": n_m_in,
            "d_closest": round(d_obs, 3) if np.isfinite(d_obs) else np.nan,
            "proximity_z": round(z_p, 3) if np.isfinite(z_p) else np.nan,
            "proximity_p": round(p_p, 4) if np.isfinite(p_p) else np.nan,
            "best_dz_gene": best_g,
            "best_dz_cohort": best_d,
            "best_dz_tstat": round(best_t, 2) if np.isfinite(best_t) else np.nan,
            "gse142_adv_minus_early": round(d142, 3) if np.isfinite(d142) else np.nan,
            "gse211_hifib_minus_lofib": round(d211, 3) if np.isfinite(d211) else np.nan,
            "interactome": net_desc,
        })

    df_prox = pd.DataFrame(prox_rows)
    df_prox.to_csv(TABLES_V4 / "panel_S6b_target_network_proximity.csv", index=False)
    print("\n=== panel_S6b_target_network_proximity.csv ===")
    print(df_prox[["pert_iname", "group", "targets", "n_targets_in_net", "d_closest", "proximity_z", "proximity_p", "best_dz_gene", "best_dz_tstat"]].to_string(index=False))

    cand_cov = (df_prox[df_prox["role"] == "Candidate"]["n_targets_in_net"] > 0).mean()
    print(f"\nCandidate target network coverage: {cand_cov*100:.1f}%")
    print("=== Done 06_gate5_mechanistic_validation.py ===")


if __name__ == "__main__":
    main()
