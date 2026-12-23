#!/usr/bin/env python3
"""Builds the 5-model leak-free, pure-LINCS, unseen-cell-type benchmark notebook."""

from pathlib import Path
import nbformat as nbf


NOTEBOOK_PATH = Path("/home/dongbiao/RenalPerturbNet/results/benchmark/benchmark_results_analysis.ipynb")


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


cells = [
    # Cell 0: Title & Executive Summary
    md("""
# LINCS Kidney Drug Response Benchmark: Why Existing Models Fall Short

- **Biological & Data Gap**: Within the cleaned LINCS dataset under identical conditions (`10 uM, 24 h`), the same drugs trigger different gene responses in kidney cells versus cancer cell lines. Meanwhile, `81.2%` of cleaned LINCS samples come from cancer lines, primary kidney (`HPTEC`) has only `355` samples, and L1000's `978` measured genes miss `92.8%` (`1,135 / 1,223`) of kidney-relevant genes.
- **Unseen Cell-Type Evaluation (A549, HA1E, HEK293 & Primary HPTEC)**: All five models (`Drug Average`, `Ridge Regression`, `DLEPS`, `PRnet`, and `UniCure`) are trained strictly on `129,374` non-kidney profiles across `141` cell lines (`0` kidney cells and `0` `A549` cells seen during training) and evaluated on the exact same `200` compounds (`10 uM, 24 h`) in unseen cancer (`A549`) and unseen kidney cells (`HA1E`, `HEK293`), plus all `355` primary kidney (`HPTEC`) samples across `32` drugs. Across all `978` L1000 genes, Pearson `r` drops markedly from cancer into immortalized and primary kidney cells (`DLEPS`: `0.445 -> 0.377 -> 0.293 -> 0.242`; `UniCure`: `0.372 -> 0.337 -> 0.260 -> 0.216`; `Drug Average`: `0.466 -> 0.419 -> 0.318 -> 0.180`; `Ridge Regression`: `0.405 -> 0.387 -> 0.274 -> 0.237`; `PRnet`: `0.232 -> 0.267 -> 0.166 -> 0.164`), while `DLEPS` (`r = 1.00`) and `UniCure` (`r = 0.98–1.00`) generate nearly identical predictions across kidney and cancer cells.
- **Next-Step Modeling Goals**: Future modeling within LINCS must (1) expand predictions from `978` L1000 genes to all `1,223` kidney-relevant genes (`2,113` total target space), and (2) train a kidney-specific LINCS drug response model for virtual screening.
"""),

    # Cell 1: Imports & Data Loading
    code("""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from IPython.display import display, Image

warnings.filterwarnings("ignore", category=FutureWarning)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
})

ROOT = Path("/home/dongbiao/RenalPerturbNet")
DATA_DIR = ROOT / "data/processed/lincs_clean"
BENCH_DIR = ROOT / "results/benchmark"
TABLE_DIR = BENCH_DIR / "tables"
FIG_DIR = BENCH_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

nonkidney_obs = pd.read_parquet(DATA_DIR / "lincs_nonkidney_obs.parquet")
kidney_obs = pd.read_parquet(DATA_DIR / "lincs_kidney_obs.parquet")
kidney_genes = pd.read_parquet(DATA_DIR / "core_gene_space.parquet")

nonkidney_baseline = np.load(DATA_DIR / "lincs_nonkidney_X0_l3_978.npy", mmap_mode="r")
nonkidney_response = np.load(DATA_DIR / "lincs_nonkidney_deltaX_978.npy", mmap_mode="r")
kidney_baseline = np.load(DATA_DIR / "lincs_kidney_X0_l3_978.npy", mmap_mode="r")
kidney_response = np.load(DATA_DIR / "lincs_kidney_deltaX_978.npy", mmap_mode="r")

MODEL_KEYS = ["B1_Drug_Mean", "B2_Ridge_Linear", "B3_DLEPS", "B4_PRnet", "B5_UniCure"]
MODEL_LABELS = {
    "B1_Drug_Mean": "Drug Average",
    "B2_Ridge_Linear": "Ridge Regression",
    "B3_DLEPS": "DLEPS",
    "B4_PRnet": "PRnet",
    "B5_UniCure": "UniCure",
}

cell_tbl = pd.read_csv(TABLE_DIR / "lincs_unseen_cell_summary.csv")
spec_tbl = pd.read_csv(TABLE_DIR / "lincs_cell_specificity_and_coverage.csv")
hptec_tbl = pd.read_csv(TABLE_DIR / "lincs_hptec_all355_eval.csv")

def safe_pearsonr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan
    a, b = a[mask], b[mask]
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.dot(a - a.mean(), b - b.mean()) / (len(a) * sa * sb))

n_kid_genes = int((kidney_genes["is_kpmp_marker"] | kidney_genes["is_renal_panel"]).sum())
print(
    f"Loaded cleaned LINCS dataset: {len(nonkidney_obs):,} non-kidney samples, "
    f"{len(kidney_obs):,} kidney samples (including {int((kidney_obs['cell_id'] == 'HPTEC').sum())} primary HPTEC), "
    f"and {len(kidney_genes):,} total target genes ({n_kid_genes:,} kidney-relevant)."
)
"""),

    # Cell 2: Part 1 Markdown
    md("""
## 1. Kidney Cells Respond Differently from Cancer Lines, and LINCS Has Major Gaps

Even within the same cleaned LINCS platform under matched compound conditions (`10 uM, 24 h`), drug responses drop sharply when moving from cancer cell lines to immortalized (`HA1E`) and primary human kidney cells (`HPTEC`), driven by distinct baseline expression states. Meanwhile, cleaned LINCS is dominated by cancer cell lines, contains only `355` primary `HPTEC` profiles (`0.21%`), and its `978` measured L1000 genes miss `92.8%` (`1,135 / 1,223`) of kidney-relevant genes.
"""),

    # Cell 3: Part 1 Data Computation
    code("""
rng = np.random.default_rng(2025)
CANCER_LINES = ["A549", "MCF7", "PC3", "HT29", "HEPG2", "A375"]

def sample_idx(mask_arr, max_n):
    idx = np.where(mask_arr)[0]
    if len(idx) > max_n:
        idx = rng.choice(idx, size=max_n, replace=False)
    return np.sort(idx)

idx_cancer = sample_idx(nonkidney_obs["is_cancer"].values == True, 900)
idx_ha1e = sample_idx(kidney_obs["cell_id"].values == "HA1E", 400)
idx_hek = sample_idx(kidney_obs["cell_id"].isin(["HEK293", "HEK293T"]).values, 250)
idx_hptec = np.where(kidney_obs["cell_id"].values == "HPTEC")[0]

X_pca_in = np.vstack([
    np.asarray(nonkidney_baseline[idx_cancer, :978], dtype=np.float64),
    np.asarray(kidney_baseline[idx_ha1e, :978], dtype=np.float64),
    np.asarray(kidney_baseline[idx_hek, :978], dtype=np.float64),
    np.asarray(kidney_baseline[idx_hptec, :978], dtype=np.float64),
])
pca_groups = np.array(
    ["LINCS Cancer Lines"] * len(idx_cancer)
    + ["Immortalized Kidney (HA1E/HEK293)"] * (len(idx_ha1e) + len(idx_hek))
    + ["Primary Kidney (HPTEC)"] * len(idx_hptec)
)
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(StandardScaler().fit_transform(X_pca_in))

def matched_drug_profiles(obs_df, resp_mat, cell_list):
    mask = (
        obs_df["cell_id"].isin(cell_list)
        & np.isclose(obs_df["dose_uM"].values, 10.0, atol=0.5)
        & np.isclose(obs_df["time_h"].values, 24.0, atol=0.5)
    )
    sub = obs_df.loc[mask, ["cell_id", "inchikey_14"]].copy()
    sub["row_i"] = np.where(mask)[0]
    out = {}
    for cid, grp in sub.groupby("cell_id"):
        out[cid] = {
            ik: np.asarray(resp_mat[igrp["row_i"].values, :978], dtype=np.float64).mean(axis=0)
            for ik, igrp in grp.groupby("inchikey_14")
        }
    return out

prof = {
    **matched_drug_profiles(nonkidney_obs, nonkidney_response, CANCER_LINES),
    **matched_drug_profiles(kidney_obs, kidney_response, ["HA1E", "HPTEC"]),
}
common_7 = sorted(set.intersection(*[set(prof[c]) for c in CANCER_LINES + ["HA1E"]]))
r_c_vs_c = np.array([
    np.mean([safe_pearsonr(prof[CANCER_LINES[a]][ik], prof[CANCER_LINES[b]][ik])
             for a in range(len(CANCER_LINES)) for b in range(a + 1, len(CANCER_LINES))])
    for ik in common_7
])
r_c_vs_ha1e = np.array([
    np.mean([safe_pearsonr(prof[c][ik], prof["HA1E"][ik]) for c in CANCER_LINES])
    for ik in common_7
])
_, w_pval = stats.wilcoxon(r_c_vs_c, r_c_vs_ha1e)

r_c_vs_hptec = np.array([
    safe_pearsonr(prof["HPTEC"][ik], prof[c][ik])
    for c in CANCER_LINES
    for ik in sorted(set(prof["HPTEC"]).intersection(prof[c]))
])
_, mw_pval = stats.mannwhitneyu(r_c_vs_c, r_c_vs_hptec, alternative="greater")

n_total = len(nonkidney_obs) + len(kidney_obs)
n_cancer = int((nonkidney_obs["is_cancer"] == True).sum())
n_hptec_tot = int((kidney_obs["cell_id"] == "HPTEC").sum())
n_immort_kid = len(kidney_obs) - n_hptec_tot
n_other_noncancer = int((nonkidney_obs["is_cancer"] == False).sum())

is_kid_gene = kidney_genes["is_kpmp_marker"] | kidney_genes["is_renal_panel"]
n_kid_all = int(is_kid_gene.sum())
n_kid_lm = int((is_kid_gene & kidney_genes["is_l1000_landmark"]).sum())
n_kid_miss = n_kid_all - n_kid_lm
"""),

    # Cell 4: Standalone Plot 1 - Baseline Gene Expression (PCA)
    code("""
fig, ax = plt.subplots(figsize=(6.8, 4.8))
pal_pca = {
    "LINCS Cancer Lines": ("#8D99AE", "o", 18, 0.36),
    "Immortalized Kidney (HA1E/HEK293)": ("#E9C46A", "s", 24, 0.62),
    "Primary Kidney (HPTEC)": ("#2A9D8F", "D", 32, 0.85),
}
for gname, (col, mkr, sz, alp) in pal_pca.items():
    m = pca_groups == gname
    ax.scatter(coords[m, 0], coords[m, 1], c=col, marker=mkr, s=sz, alpha=alp, label=gname)
ax.set_xlabel(f"PC1 (Baseline Expression, {100*pca.explained_variance_ratio_[0]:.1f}% var)")
ax.set_ylabel(f"PC2 (Baseline Expression, {100*pca.explained_variance_ratio_[1]:.1f}% var)")
ax.legend(loc="best", frameon=True, fontsize=8.2)

fig_path1_pca = FIG_DIR / "step3_fig1_baseline_pca.png"
fig.savefig(fig_path1_pca, bbox_inches="tight")
plt.close(fig)
display(Image(filename=str(fig_path1_pca)))
"""),

    # Cell 5: Standalone Plot 2 - Same-Drug Response Similarity
    code("""
fig, ax = plt.subplots(figsize=(6.8, 4.8))
box_data = [r_c_vs_c, r_c_vs_ha1e, r_c_vs_hptec]
box_labels = [
    f"Cancer vs. Cancer\\n({len(r_c_vs_c)} drugs)",
    f"Cancer vs. HA1E\\n({len(r_c_vs_ha1e)} drugs)",
    f"Cancer vs. Primary\\nKidney ({len(r_c_vs_hptec)} pairs)",
]
box_cols = ["#457B9D", "#E9C46A", "#D62828"]
bp = ax.boxplot(box_data, patch_artist=True, widths=0.46, showfliers=False)
for patch, col in zip(bp["boxes"], box_cols):
    patch.set_facecolor(col)
    patch.set_alpha(0.78)
for med in bp["medians"]:
    med.set_color("black")
    med.set_linewidth(1.8)
for idx_b, vals in enumerate(box_data, start=1):
    pts = vals if len(vals) <= 80 else rng.choice(vals, 80, replace=False)
    ax.scatter(idx_b + rng.normal(0, 0.055, len(pts)), pts, color="black", alpha=0.28, s=11, zorder=3)
    ax.text(idx_b, np.mean(vals) + 0.015, f"mean={np.mean(vals):.3f}", ha="center", va="bottom",
            fontsize=8.5, fontweight="bold", color="#1D3557",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.86))
ax.axhline(0, color="gray", ls=":", lw=1.0)
ax.set_xticks(range(1, 4))
ax.set_xticklabels(box_labels, fontsize=8.8)
ax.set_ylabel("Drug Response Correlation (r)")
ax.set_ylim(-0.20, 0.72)
ax.text(
    0.98, 0.96,
    f"Cancer vs. HA1E p={w_pval:.1e} | Cancer vs. HPTEC p={mw_pval:.1e}",
    transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
    bbox=dict(boxstyle="round,pad=0.25", fc="#F8F9FA", ec="#DEE2E6")
)

fig_path1_sim = FIG_DIR / "step3_fig1_drug_response_similarity.png"
fig.savefig(fig_path1_sim, bbox_inches="tight")
plt.close(fig)
display(Image(filename=str(fig_path1_sim)))
"""),

    # Cell 6: Standalone Plot 3 - Sample Composition
    code("""
fig, ax = plt.subplots(figsize=(8.6, 4.4))
corp_labels = [
    "Primary Kidney (HPTEC)",
    "Immortalized Kidney (HA1E/HEK293/NKDBA)",
    "Other Non-Cancer Lines",
    "Cancer Cell Lines",
]
corp_vals = [n_hptec_tot, n_immort_kid, n_other_noncancer, n_cancer]
corp_cols = ["#2A9D8F", "#E9C46A", "#457B9D", "#D62828"]
yc = np.arange(len(corp_labels))
ax.barh(yc, [v / 1000.0 for v in corp_vals], height=0.55, color=corp_cols, alpha=0.88)
for y_i, val in zip(yc, corp_vals):
    pct = 100.0 * val / n_total
    ax.text(val / 1000.0 + 3.0, y_i, f"{val:,} ({pct:.2f}%)" if pct < 1 else f"{val:,} ({pct:.1f}%)",
            va="center", fontsize=8.8, fontweight="bold")
ax.set_yticks(yc)
ax.set_yticklabels(corp_labels, fontsize=9.0)
ax.set_xlabel("Number of Samples (Thousands)")
ax.set_xlim(0, 175)

fig_path1_comp = FIG_DIR / "step3_fig1_sample_composition.png"
fig.savefig(fig_path1_comp, bbox_inches="tight")
plt.close(fig)
display(Image(filename=str(fig_path1_comp)))
"""),

    # Cell 7: Standalone Plot 4 - Kidney Gene Coverage
    code("""
fig, ax = plt.subplots(figsize=(4.6, 4.8))
cov_pct = [100.0 * n_kid_lm / n_kid_all]
miss_pct = [100.0 * n_kid_miss / n_kid_all]
xp = np.array([0])
ax.bar(xp, cov_pct, width=0.56, color="#2A9D8F", label="Measured (978 L1000 Genes)")
ax.bar(xp, miss_pct, bottom=cov_pct, width=0.56, color="#E76F51", label="Not Measured (Missing)")
ax.text(0, cov_pct[0] / 2, f"{n_kid_lm} ({cov_pct[0]:.1f}%)", ha="center", va="center", color="white", fontweight="bold", fontsize=8.6)
ax.text(0, cov_pct[0] + miss_pct[0] / 2, f"{n_kid_miss:,} genes\\n({miss_pct[0]:.1f}% Missing)", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
ax.set_xticks(xp)
ax.set_xticklabels([f"All Kidney Genes\\n({n_kid_all:,})"], fontsize=9.5)
ax.set_xlim(-0.70, 0.70)
ax.set_ylabel("Percentage of Genes (%)")
ax.set_ylim(0, 128)
ax.legend(loc="upper center", ncol=1, frameon=True, fontsize=8.2)

fig_path1_cov = FIG_DIR / "step3_fig1_kidney_gene_coverage.png"
fig.savefig(fig_path1_cov, bbox_inches="tight")
plt.close(fig)
display(Image(filename=str(fig_path1_cov)))
"""),

    # Cell 8: Part 2 Markdown
    md("""
## 2. Unseen Cell-Type Benchmark Across Cancer, Immortalized Kidney, and Primary HPTEC

All five models (`Drug Average`, `Ridge Regression`, `DLEPS`, `PRnet`, and `UniCure`) are trained strictly on `129,374` non-kidney profiles across `141` cell lines—rich in diverse cancer lines, with **zero kidney cells** and **zero `A549` cells** seen during training. We evaluate every model on the **exact same `200` compounds (`10 uM, 24 h`)** across **Unseen Cancer (`A549`)**, **Unseen Kidney (`HA1E`)**, and **Unseen Kidney (`HEK293`)**, together with **all `355` primary human kidney (`HPTEC`) samples** (`32` drugs across all doses and `6 h / 24 h` timepoints), measuring All-978 L1000 gene Pearson correlation (`r`).
"""),

    # Cell 9: Part 2 Summary Table & Shared Plot Geometry
    code("""
c_idx = cell_tbl.set_index("model")
s_idx = spec_tbl.set_index("model")
COHORT_ORDER = ["A549_200", "HA1E_200", "HEK293_200", "HPTEC_all355"]
piv_all_r = (
    hptec_tbl[hptec_tbl["cohort"].isin(COHORT_ORDER)]
    .pivot(index="model", columns="cohort", values="pearson_all978_mean")
    .loc[MODEL_KEYS, COHORT_ORDER]
)

summary_df = pd.DataFrame([
    {
        "Model": MODEL_LABELS[k],
        "Unseen Cancer A549 (200 Drugs, r)": float(piv_all_r.loc[k, "A549_200"]),
        "Unseen Kidney HA1E (200 Drugs, r)": float(piv_all_r.loc[k, "HA1E_200"]),
        "Unseen Kidney HEK293 (200 Drugs, r)": float(piv_all_r.loc[k, "HEK293_200"]),
        "Primary Kidney HPTEC (All 355, r)": float(piv_all_r.loc[k, "HPTEC_all355"]),
        "Kidney Gene Coverage (%)": float(c_idx.loc[k, "kidney_1223_cov_pct"]),
    }
    for k in MODEL_KEYS
])
display(summary_df.round(4))

x = np.arange(len(MODEL_KEYS))
labels_x = [MODEL_LABELS[k] for k in MODEL_KEYS]
wb = 0.22
step_b = 0.25
"""),

    # Cell 10: Standalone Plot 5 - Unseen Cell-Type Accuracy (4 Cohorts including HPTEC All 355, All-978 Pearson r)
    code("""
fig, ax = plt.subplots(figsize=(8.4, 5.2))
wb4 = 0.18
step4 = 0.20
offsets4 = [-1.5 * step4, -0.5 * step4, 0.5 * step4, 1.5 * step4]
cohort_specs = [
    ("A549_200", "#457B9D", "Unseen Cancer: A549 (200 drugs)"),
    ("HA1E_200", "#E9C46A", "Unseen Kidney: HA1E (200 drugs)"),
    ("HEK293_200", "#D62828", "Unseen Kidney: HEK293 (200 drugs)"),
    ("HPTEC_all355", "#2A9D8F", "Primary Kidney: HPTEC (all 355 samples)"),
]
for off, (cname, col, lbl) in zip(offsets4, cohort_specs):
    bars = ax.bar(x + off, piv_all_r[cname].to_numpy(), width=wb4, color=col, label=lbl)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.010, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
ax.axhline(0, color="gray", ls=":", lw=1.0)
ax.set_xticks(x)
ax.set_xticklabels(labels_x, rotation=12, ha="right")
ax.set_ylabel("All-978 L1000 Genes Correlation (r)")
ax.set_ylim(0.0, 0.62)
ax.legend(loc="upper right", frameon=True, fontsize=8.0)

fig_path2_acc = FIG_DIR / "step3_fig2_unseen_cell_accuracy.png"
fig.savefig(fig_path2_acc, bbox_inches="tight")
plt.close(fig)
display(Image(filename=str(fig_path2_acc)))
"""),

    # Cell 11: Standalone Plot 6 - Cross-Cell Prediction Similarity
    code("""
fig, ax = plt.subplots(figsize=(7.6, 5.2))
b_hh = ax.bar(x - step_b, s_idx.loc[MODEL_KEYS, "r_HPTEC_vs_HA1E"], width=wb, color="#2A9D8F", label="HPTEC vs. HA1E (Kidney vs. Kidney)")
b_ha = ax.bar(x, s_idx.loc[MODEL_KEYS, "r_HPTEC_vs_A549"], width=wb, color="#E76F51", label="HPTEC vs. A549 (Kidney vs. Cancer)")
b_ia = ax.bar(x + step_b, s_idx.loc[MODEL_KEYS, "r_HA1E_vs_A549"], width=wb, color="#E9C46A", label="HA1E vs. A549 (Kidney vs. Cancer)")
for bars in [b_hh, b_ha, b_ia]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
ax.axhline(0, color="gray", ls=":", lw=1.0)
ax.set_xticks(x)
ax.set_xticklabels(labels_x, rotation=12, ha="right")
ax.set_ylabel("Cross-Cell Prediction Correlation (r)")
ax.set_ylim(0.0, 1.32)
ax.legend(loc="upper center", ncol=1, frameon=True, fontsize=8.0)

fig_path2_sim = FIG_DIR / "step3_fig2_cross_cell_similarity.png"
fig.savefig(fig_path2_sim, bbox_inches="tight")
plt.close(fig)
display(Image(filename=str(fig_path2_sim)))
"""),

    # Cell 12: Part 3 Markdown
    md("""
## 3. Next-Step Modeling Goals

| Current Limitation | Our Next-Step Modeling Goal |
|---|---|
| **Missing Kidney Genes**: All five existing LINCS models predict only `978` L1000 genes, covering just `7.2%` of the `1,223` kidney-relevant genes (`0%` of the `1,135` unmeasured kidney genes). | **Expand to All `1,223` Kidney Genes (`2,113` Total Space)**: Fine-tune a pretrained transcriptome model to extrapolate drug responses from the `978` L1000 genes across the full kidney gene space (`7.2% -> 100%`). |
| **Cancer-to-Kidney Transfer Drop**: Tested on unseen cell types without kidney training data, All-978 Pearson `r` drops steadily from cancer into immortalized and primary `HPTEC` kidney cells (`DLEPS`: `0.445 -> 0.377 -> 0.293 -> 0.242`; `UniCure`: `0.372 -> 0.337 -> 0.260 -> 0.216`; `Drug Average`: `0.466 -> 0.419 -> 0.318 -> 0.180`; `Ridge Regression`: `0.405 -> 0.387 -> 0.274 -> 0.237`; `PRnet`: `0.232 -> 0.267 -> 0.166 -> 0.164`), while `DLEPS` (`r = 1.00`) and `UniCure` (`r = 0.98–1.00`) produce nearly identical profiles across kidney and `A549`. | **Train a Kidney-Specific LINCS Drug Response Model**: Learn general chemical-gene response patterns from cleaned LINCS data and adapt them specifically to kidney cell states for genuine kidney drug screening. |
"""),
]


def main():
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python (renal_bench)",
            "language": "python",
            "name": "renal_bench",
        },
        "language_info": {
            "name": "python",
            "version": "3.10",
        },
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote {len(cells)} cells to {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
