#!/usr/bin/env python3
"""Publication-grade plotting library for RenCure three-stage evaluation.

Generates:
  1. Individual main sub-panels (Fig. 2a - 2f)
  2. Individual supplementary sub-panels:
     - Fig. S1a - S1i (Three-Stage Model Learning Curves)
     - Fig. S2a - S2e (Stage 1 All-978 & HPTEC Audit + Stage 2 Miller 2026 Calibrated State Metrics)
  3. Final A4-width (210 mm = 8.27 in, 300 dpi) composed figures in order:
     - Main Fig. 2 (3 x 2)
     - Fig. S1 (3 x 3 Learning Curves)
     - Fig. S2 (2-row combined: a-b Stage 1 All-978 & HPTEC Audit, c-e Stage 2 Miller/State Metrics)

All metrics are loaded dynamically from live CSV/JSON files in ./tables/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path("/home/dongbiao/RenalPerturbNet/results/rencure_evaluation")
TABLES_DIR = BASE_DIR / "tables"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

A4_WIDTH_MM = 210.0
A4_WIDTH_IN = A4_WIDTH_MM / 25.4  # 8.2677 inches -> 2480 px at 300 dpi
DPI = 300

# Unified 3-tier semantic color palette (Nature / Cell style)
C_PRIMARY = "#C83E37"     # RenCure primary (deep brick red)
C_PRIMARY_DARK = "#8E2420"
C_CONTROL = "#D97706"     # RenCure ablation / internal control (warm amber)
C_UNICURE = "#4E79A7"     # UniCure (muted steel blue)
C_PRNET = "#598F70"       # PRnet (muted sage)
C_RIDGE = "#64748B"       # Ridge (slate)
C_DLEPS = "#94A3B8"       # DLEPS (light slate)
C_DRUGAVG = "#B0BAC5"     # Drug Average (cool gray)
C_TEXT = "#1E293B"        # Dark slate ink
C_MUTED = "#64748B"
C_GRID = "#E2E8F0"
C_BG_TINT = "#F8FAFC"
C_KIDNEY_TINT = "#FEF2F2"


def apply_pub_style() -> None:
    """Configure clean Nature/Cell matplotlib rcParams."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.4,
        "axes.titlesize": 8.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.1,
        "axes.labelcolor": C_TEXT,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "xtick.color": C_TEXT,
        "ytick.color": C_TEXT,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "legend.fontsize": 6.0,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": DPI,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def save_fig(fig: plt.Figure, stem: str, tight: bool = True) -> Tuple[Path, Path]:
    """Save both 300-dpi PNG and vector PDF."""
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    kw = {"dpi": DPI, "facecolor": "white"}
    if tight:
        kw["bbox_inches"] = "tight"
        kw["pad_inches"] = 0.06
    fig.savefig(png_path, **kw)
    fig.savefig(pdf_path, **kw)
    return png_path, pdf_path


# ===========================================================================
# MAIN FIGURE 2 SUB-PANELS (draw functions accept an Axes)
# ===========================================================================

def draw_panel_2a(ax: plt.Axes) -> None:
    """Panel a: Stage 1 Cross-Cell Generalization (PROGENy-14 r across 5 cohorts)."""
    df = pd.read_csv(TABLES_DIR / "stage1_cancer_vs_kidney_benchmark.csv")
    df = df[df["fair_nonkidney_protocol"] == True].copy()

    cohorts = ["A549", "HA1E", "HEK293", "HPTEC_all355", "HPTEC_10uM_24h"]
    cohort_labels = [
        "A549\n(n=200)",
        "HA1E\n(n=200)",
        "HEK293\n(n=200)",
        "HPTEC\nAll (n=192)",
        "HPTEC\n10µM (n=31)",
    ]

    model_order = [
        ("Drug_Average", "Drug Avg", C_DRUGAVG, "o", 3.6, 0.85),
        ("DLEPS", "DLEPS", C_DLEPS, "s", 3.5, 0.85),
        ("Ridge_Regression", "Ridge", C_RIDGE, "^", 3.8, 0.90),
        ("PRnet", "PRnet", C_PRNET, "D", 3.5, 0.90),
        ("UniCure", "UniCure", C_UNICURE, "v", 4.2, 0.95),
        ("RenCure_Stage1_ZeroKidney", "RenCure S1", C_PRIMARY, "o", 5.6, 1.0),
    ]

    x = np.arange(len(cohorts))

    ax.axvspan(2.52, 4.48, color=C_KIDNEY_TINT, alpha=0.85, zorder=0)
    ax.axvline(2.52, color="#FCA5A5", linestyle="--", linewidth=0.7, zorder=1)
    ax.text(3.5, 0.655, "Kidney", ha="center", va="top",
            fontsize=5.9, fontweight="bold", color=C_PRIMARY_DARK)
    ax.text(1.0, 0.655, "Cancer / Immortalized", ha="center", va="top",
            fontsize=5.9, color=C_MUTED)

    ax.grid(axis="y", color=C_GRID, linewidth=0.55, linestyle="--", zorder=0)
    ax.set_axisbelow(True)

    for i, c in enumerate(cohorts):
        sub = df[df["cell_eval"] == c]
        vmin = sub["progeny14_r"].min()
        vmax = sub["progeny14_r"].max()
        ax.plot([i, i], [vmin, vmax], color="#CBD5E1", linewidth=1.2, zorder=1)

    offsets = np.linspace(-0.20, 0.20, len(model_order))
    for idx, (mkey, mlabel, color, marker, ms, alpha) in enumerate(model_order):
        sub = df[df["model_key"] == mkey].set_index("cell_eval")
        vals = [float(sub.loc[c, "progeny14_r"]) for c in cohorts]
        is_main = (mkey == "RenCure_Stage1_ZeroKidney")
        xi = x + (0.0 if is_main else offsets[idx] * 0.72)
        if is_main:
            ax.plot(xi, vals, color=color, linewidth=1.4, linestyle="-", alpha=0.85, zorder=4)
        ax.scatter(
            xi, vals,
            color=color, marker=marker, s=ms**2,
            edgecolor="white" if is_main else "none",
            linewidth=0.6 if is_main else 0.0,
            alpha=alpha, label=mlabel,
            zorder=5 if is_main else 3,
        )
        if is_main:
            for xi_pt, y_pt, c_name in zip(xi, vals, cohorts):
                # Slight vertical adjustment if another point is right above
                sub_c = df[df["cell_eval"] == c_name]
                top_val = float(sub_c["progeny14_r"].max())
                y_off = 0.018 if y_pt >= top_val - 0.005 else -0.042
                va = "bottom" if y_off > 0 else "top"
                ax.text(xi_pt, y_pt + y_off, f"{y_pt:.3f}", ha="center", va=va,
                        fontsize=5.8, fontweight="bold", color=C_PRIMARY_DARK, zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(cohort_labels, fontsize=6.0)
    ax.set_ylabel("PROGENy-14 Pathway Pearson r")
    ax.set_ylim(-0.04, 0.68)
    ax.set_xlim(-0.48, 4.48)
    ax.axhline(0, color="#94A3B8", linewidth=0.6, zorder=1)
    ax.set_title("Stage 1: Cross-Cell Pathway Generalization (Zero-Kidney)", pad=6)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0.0, 0.92),
              columnspacing=0.6, handletextpad=0.18, borderpad=0.12, fontsize=5.4)


def draw_panel_2b(ax: plt.Axes) -> None:
    """Panel b: Stage 1 Accuracy vs Cell-Line Specificity Trade-Off."""
    df_bench = pd.read_csv(TABLES_DIR / "stage1_cancer_vs_kidney_benchmark.csv")
    df_spec = pd.read_csv(TABLES_DIR / "stage1_cross_cell_specificity.csv")

    hptec = df_bench[df_bench["cell_eval"] == "HPTEC_all355"].set_index("model_key")
    spec = df_spec.set_index("model_key")

    # Carefully placed non-overlapping offsets for all 7 points
    rows = []
    style_map = {
        "Drug_Average": ("Drug Avg", C_DRUGAVG, "o", (-10, -14), "right"),
        "DLEPS": ("DLEPS", C_DLEPS, "s", (-10, 8), "right"),
        "PRnet": ("PRnet", C_PRNET, "D", (8, -2), "left"),
        "Ridge_Regression": ("Ridge", C_RIDGE, "^", (-14, -8), "right"),
        "UniCure": ("UniCure", C_UNICURE, "v", (-12, -2), "right"),
        "RenCure_Stage1_ZeroKidney": ("RenCure S1", C_PRIMARY, "o", (-14, 10), "right"),
    }
    for mkey, (label, col, marker, offset, ha) in style_map.items():
        rows.append({
            "key": mkey,
            "label": label,
            "x": float(spec.loc[mkey, "mean_cross_cell_r"]),
            "y": float(hptec.loc[mkey, "top100_deg_r"]),
            "progeny": float(hptec.loc[mkey, "progeny14_r"]),
            "color": col,
            "marker": marker,
            "offset": offset,
            "ha": ha,
            "is_main": mkey == "RenCure_Stage1_ZeroKidney",
        })

    ax.axvspan(0.94, 1.09, color="#FEE2E2", alpha=0.75, zorder=0)
    ax.axvline(0.94, color="#F87171", linestyle=":", linewidth=0.8, zorder=1)
    ax.text(1.015, 0.34, "Cell-Context\nCollapse\n(r = 1.00)", ha="center", va="center",
            fontsize=5.4, color="#991B1B", fontweight="bold")

    rect = mpatches.FancyBboxPatch(
        (0.62, 0.585), 0.25, 0.110,
        boxstyle="round,pad=0.01", facecolor="#F0FDF4", edgecolor="#86EFAC",
        linewidth=0.8, linestyle="--", alpha=0.8, zorder=0,
    )
    ax.add_patch(rect)
    ax.text(0.635, 0.688, "High Accuracy + Cell-Specific", ha="left", va="top",
            fontsize=5.4, color="#166534", fontweight="bold")

    ax.grid(color=C_GRID, linewidth=0.55, linestyle="--", zorder=0)
    ax.set_axisbelow(True)

    for r in rows:
        size = 36 + max(r["progeny"], 0.05) * 140
        if r["is_main"]:
            size = 125
        ax.scatter(
            r["x"], r["y"], s=size, color=r["color"], marker=r["marker"],
            edgecolor="white", linewidth=0.9, zorder=5 if r["is_main"] else 4,
        )
        weight = "bold" if r["is_main"] or r["key"] == "RenCure_Stage1_FullLINCS" else "normal"
        txt_col = C_PRIMARY_DARK if r["is_main"] else ("#B45309" if r["key"] == "RenCure_Stage1_FullLINCS" else C_TEXT)
        ax.annotate(
            f"{r['label']} ({r['y']:.3f})",
            xy=(r["x"], r["y"]),
            xytext=r["offset"],
            textcoords="offset points",
            ha=r["ha"], va="center",
            fontsize=5.45, fontweight=weight, color=txt_col,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6),
            zorder=6,
        )

    ax.set_xlim(0.10, 1.09)
    ax.set_ylim(0.26, 0.72)
    ax.set_xlabel("Mean Cross-Cell Correlation (lower = more cell-specific)")
    ax.set_ylabel("HPTEC Top-100 DEG r")
    ax.set_title("Stage 1: Accuracy vs. Cell-Context Specificity", pad=6)
    ax.text(0.025, 0.035, "Bubble size ∝ HPTEC PROGENy-14 r", transform=ax.transAxes,
            fontsize=5.4, color=C_MUTED, style="italic")


def draw_panel_2c(ax: plt.Axes) -> None:
    """Panel c: Stage 2 Held-Out RPTEC/TERT1 Transfer Benchmark (All_Test, n=247)."""
    df = pd.read_csv(TABLES_DIR / "stage2_holdout_benchmark.csv")
    sub = df[df["test_slice"] == "All_Test"].copy()
    sub = sub.sort_values("all972_r", ascending=True).reset_index(drop=True)

    def _short_s2(lbl: str) -> str:
        if "Transferred" in lbl:
            return "RenCure S2 (Transfer)"
        if "From Scratch" in lbl:
            return "RenCure S2 (Scratch)"
        if "Stage 1" in lbl:
            return "RenCure S1 (No Trans.)"
        if "PRnet" in lbl:
            return "PRnet (No Trans.)"
        if "UniCure" in lbl:
            return "UniCure (No Trans.)"
        if "DLEPS" in lbl:
            return "DLEPS (No Trans.)"
        if "Drug Average" in lbl:
            return "Drug Avg (LINCS)"
        if "Ridge" in lbl:
            return "Ridge (LINCS)"
        return lbl

    y = np.arange(len(sub))
    ax.grid(axis="x", color=C_GRID, linewidth=0.55, linestyle="--", zorder=0)
    ax.set_axisbelow(True)

    ax.axhline(5.5, color="#CBD5E1", linestyle="--", linewidth=0.8, zorder=1)
    ax.axhspan(5.5, 7.6, color=C_KIDNEY_TINT, alpha=0.55, zorder=0)
    ax.text(0.84, 5.28, "LINCS Baselines (Domain Shift)", ha="right", va="top",
            fontsize=5.35, color=C_MUTED, style="italic")
    ax.text(0.84, 5.66, "RPTEC/TERT1 Adapted", ha="right", va="bottom",
            fontsize=5.35, color=C_PRIMARY_DARK, fontweight="bold")

    for i, row in sub.iterrows():
        lbl = row["model_label"]
        if "Transferred" in lbl:
            col = C_PRIMARY
        elif "From Scratch" in lbl:
            col = C_CONTROL
        elif "UniCure" in lbl:
            col = C_UNICURE
        elif "PRnet" in lbl:
            col = C_PRNET
        else:
            col = C_RIDGE

        r_all = float(row["all972_r"])
        ci_lo = float(row["ci_low"])
        ci_hi = float(row["ci_high"])
        r_top = float(row["top100_r"])
        sign = float(row["sign_acc"]) * 100.0

        ax.barh(i, r_all, height=0.46, color=col, alpha=0.85 if "Transferred" in lbl else 0.72, zorder=2)
        ax.errorbar(
            r_all, i,
            xerr=[[max(0.0, r_all - ci_lo)], [max(0.0, ci_hi - r_all)]],
            fmt="none", ecolor=C_TEXT, elinewidth=0.9, capsize=1.9, zorder=4,
        )
        ax.scatter(r_top, i, marker="D", s=23, color="white", edgecolor=col, linewidth=1.2, zorder=5)
        ax.plot([r_all, r_top], [i, i], color=col, linewidth=0.75, linestyle=":", zorder=3)

        x_txt = max(ci_hi, r_top) + 0.014
        fw = "bold" if "Transferred" in lbl else "normal"
        tc = C_PRIMARY_DARK if "Transferred" in lbl else C_TEXT
        ax.text(x_txt, i, f"{r_all:.3f} | {r_top:.3f} ({sign:.0f}%)",
                va="center", ha="left", fontsize=5.3, fontweight=fw, color=tc)

    s_row = sub[sub["model_label"].str.contains("From Scratch")].iloc[0]
    t_row = sub[sub["model_label"].str.contains("Transferred")].iloc[0]
    delta = float(t_row["all972_r"]) - float(s_row["all972_r"])
    ax.annotate(
        f"Transfer Δ = +{delta:.3f}",
        xy=(float(t_row["all972_r"]), 6.92),
        xytext=(0.30, 6.26),
        fontsize=5.6, fontweight="bold", color=C_PRIMARY_DARK,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_PRIMARY, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_PRIMARY, lw=0.8),
        zorder=6,
    )

    ax.set_yticks(y)
    ax.set_yticklabels([_short_s2(m) for m in sub["model_label"]], fontsize=5.8)
    ax.set_xlim(-0.01, 0.87)
    ax.set_ylim(-0.6, 7.65)
    ax.set_xlabel("Pearson r on Held-Out RPTEC/TERT1 (All Test, n=247)")
    ax.set_title("Stage 2: Kidney Transfer Overcomes Domain Shift", pad=6)

    h1 = mpatches.Patch(color=C_PRIMARY, alpha=0.85, label="All-972 r (±95% CI)")
    h2 = plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="white",
                    markeredgecolor=C_TEXT, markersize=4.0, label="Top-100 DEG r")
    ax.legend(handles=[h1, h2], loc="lower right", fontsize=5.35,
              frameon=True, facecolor="white", edgecolor=C_GRID, framealpha=0.95)


def draw_panel_2d(ax: plt.Axes) -> None:
    """Panel d: Stage 2 Stratified Generalization + Miller (2026) State Metrics."""
    df = pd.read_csv(TABLES_DIR / "stage2_holdout_benchmark.csv")

    slices = ["All_Test", "Novel_Drugs_Test", "Active_RC30", "Active_RC40"]
    slice_labels = ["All Test\n(n=247)", "Novel Drugs\n(n=80)", "Active RC30\n(n=22)", "Active RC40\n(n=11)"]
    x = np.arange(len(slices))

    ax.grid(axis="y", color=C_GRID, linewidth=0.55, linestyle="--", zorder=0)
    ax.set_axisbelow(True)

    series = [
        ("RenCure Stage 2 (Transferred)", "all972_r", "RenCure S2 (All-972)", C_PRIMARY, "o", "-", 1.7),
        ("RenCure Stage 2 (Transferred)", "top100_r", "RenCure S2 (Top-100)", C_PRIMARY_DARK, "D", "--", 1.25),
        ("RenCure Stage 2 (From Scratch)", "all972_r", "S2 Scratch (All-972)", C_CONTROL, "s", "-", 1.4),
        ("PRnet (Original, No Transfer)", "all972_r", "PRnet (No Trans.)", C_PRNET, "^", ":", 1.1),
        ("UniCure (Original, No Transfer)", "all972_r", "UniCure (No Trans.)", C_UNICURE, "v", ":", 1.1),
    ]

    for mlabel, col_metric, leg, color, marker, ls, lw in series:
        sub = df[df["model_label"] == mlabel].set_index("test_slice")
        vals = [float(sub.loc[s, col_metric]) for s in slices]
        ax.plot(x, vals, color=color, linestyle=ls, linewidth=lw, marker=marker,
                markersize=4.2, markeredgecolor="white", markeredgewidth=0.5,
                label=leg, zorder=5 if "RenCure" in mlabel else 3)

        if mlabel == "RenCure Stage 2 (Transferred)" and col_metric == "all972_r":
            lo = [float(sub.loc[s, "ci_low"]) for s in slices]
            hi = [float(sub.loc[s, "ci_high"]) for s in slices]
            ax.fill_between(x, lo, hi, color=color, alpha=0.14, zorder=2)
            for xi, v in zip(x, vals):
                ax.text(xi, v - 0.046, f"{v:.3f}", ha="center", va="top",
                        fontsize=5.55, fontweight="bold", color=C_PRIMARY_DARK)
        elif mlabel == "RenCure Stage 2 (Transferred)" and col_metric == "top100_r":
            for xi, v in zip(x, vals):
                ax.text(xi, v + 0.022, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=5.45, color=C_PRIMARY_DARK)
        elif mlabel == "RenCure Stage 2 (From Scratch)":
            for xi, v in zip(x, vals):
                ax.text(xi, v - 0.036, f"{v:.3f}", ha="center", va="top",
                        fontsize=5.3, color="#92400E")

    ax.set_xticks(x)
    ax.set_xticklabels(slice_labels, fontsize=6.0)
    ax.set_ylabel("Pearson r")
    ax.set_ylim(-0.04, 0.86)
    ax.set_xlim(-0.32, 3.32)
    ax.axhline(0, color="#94A3B8", linewidth=0.6, zorder=1)
    ax.set_title("Stage 2: Stratified Generalization", pad=6)
    ax.legend(loc="upper left", ncol=2, fontsize=5.15, columnspacing=0.8,
              frameon=True, facecolor="white", edgecolor=C_GRID, framealpha=0.94, handlelength=1.5)


def draw_panel_2e(ax: plt.Axes) -> None:
    """Panel e: Stage 3 Gene Expansion on 1,098 Non-Landmark Renal Genes (No Broad OLS, No Ridge Delta)."""
    df = pd.read_csv(TABLES_DIR / "stage3_rptec_holdout_expansion.csv")
    sub_all = df[(df["test_slice"] == "All_Test") & (df["gene_subset"] == "All_1098_Measured")].set_index("model")
    sub_act = df[(df["test_slice"] == "Active_RC30") & (df["gene_subset"] == "All_1098_Measured")].set_index("model")

    model_order = [
        ("GeneExpressionGNN (GTEx v8)", "GeneExprGNN"),
        ("GTEx Ridge", "Ridge"),
        ("RenCure Stage 3 Pretrained (GTEx v8)", "RenCure S3\n(Pretrained)"),
        ("RenCure Stage 3 Calibrated (5-Seed)", "RenCure S3\n(Calibrated)"),
    ]

    y = np.arange(len(model_order))
    h = 0.34

    ax.grid(axis="x", color=C_GRID, linewidth=0.55, linestyle="--", zorder=0)
    ax.set_axisbelow(True)

    ax.axhline(2.5, color="#CBD5E1", linestyle="--", linewidth=0.8, zorder=1)
    ax.axhspan(2.5, 3.85, color=C_KIDNEY_TINT, alpha=0.55, zorder=0)
    ax.text(0.87, 2.34, "Static GTEx Co-Expression", ha="right", va="top",
            fontsize=5.2, color=C_MUTED, style="italic")
    ax.text(0.87, 3.74, "RPTEC Perturbation-Adapted", ha="right", va="top",
            fontsize=5.2, color=C_PRIMARY_DARK, fontweight="bold")

    for i, (mkey, short_lbl) in enumerate(model_order):
        r_all = float(sub_all.loc[mkey, "sample_r"])
        r_act = float(sub_act.loc[mkey, "sample_r"])
        is_main = (mkey == "RenCure Stage 3 Calibrated (5-Seed)")
        is_pre = (mkey == "RenCure Stage 3 Pretrained (GTEx v8)")

        c1 = C_PRIMARY if is_main else (C_CONTROL if is_pre else C_RIDGE)
        c2 = "#F87171" if is_main else ("#FBBF24" if is_pre else "#CBD5E1")

        ax.barh(i + h / 2, r_all, height=h, color=c1, edgecolor="none", zorder=3)
        ax.barh(i - h / 2, r_act, height=h, color=c2, edgecolor=c1, linewidth=0.6,
                hatch="///" if not is_main else None, zorder=3)

        fw = "bold" if is_main else "normal"
        tc = C_PRIMARY_DARK if is_main else C_TEXT
        ax.text(r_all + 0.012, i + h / 2, f"{r_all:.3f}", va="center", ha="left",
                fontsize=5.55, fontweight=fw, color=tc)
        ax.text(r_act + 0.012, i - h / 2, f"{r_act:.3f}", va="center", ha="left",
                fontsize=5.4, fontweight=fw, color=tc)

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in model_order], fontsize=5.9)
    ax.set_xlim(0.0, 0.89)
    ax.set_ylim(-0.6, 3.88)
    ax.set_xlabel("Sample-Wise Pearson r (True ΔX₉₇₈ → 1,098 Non-Landmarks)")
    ax.set_title("Stage 3: Gene Expansion (978 → 1,098 Non-Landmarks)", pad=6)

    h1 = mpatches.Patch(facecolor=C_PRIMARY, label="All Test (n=247)")
    h2 = mpatches.Patch(facecolor="#F87171", edgecolor=C_PRIMARY, linewidth=0.6, label="Active RC30 (n=22)")
    ax.legend(handles=[h1, h2], loc="lower right", bbox_to_anchor=(0.985, 0.04),
              fontsize=5.35, frameon=True, facecolor="white", edgecolor=C_GRID)


def draw_panel_2f(ax: plt.Axes) -> None:
    """Panel f: End-to-End Virtual Screening (SMILES -> 2,070 Kidney Genes, No Broad OLS)."""
    df = pd.read_csv(TABLES_DIR / "stage3_end2end_2070_non_ols_benchmark.csv")
    keep = [
        "UniCure (No Transfer) + GTEx Ridge",
        "DLEPS (Original) + GTEx Ridge",
        "Drug Average + GTEx Ridge",
        "Ridge (LINCS) + GTEx Ridge",
        "RenCure Stage 1 + GTEx Ridge",
        "PRnet (Original) + GTEx Ridge",
        "RenCure Stage 2 (Scratch) + Stage 3",
        "RenCure Stage 2 + Stage 3 Pretrained",
        "RenCure Full 3-Stage End-to-End",
    ]
    sub = df[(df["test_slice"] == "All_Test") & (df["pipeline"].isin(keep))].copy()
    sub = sub.sort_values("all2070_sample_r", ascending=True).reset_index(drop=True)

    short_map = {
        "UniCure (No Transfer) + GTEx Ridge": "UniCure + GTEx",
        "DLEPS (Original) + GTEx Ridge": "DLEPS + GTEx",
        "Ridge (LINCS) + GTEx Ridge": "Ridge + GTEx",
        "Drug Average + GTEx Ridge": "Drug Avg + GTEx",
        "RenCure Stage 1 + GTEx Ridge": "RenCure S1 + GTEx",
        "PRnet (Original) + GTEx Ridge": "PRnet + GTEx",
        "RenCure Stage 2 (Scratch) + Stage 3": "S2 Scratch + S3",
        "RenCure Stage 2 + Stage 3 Pretrained": "S2 + S3 Pretrained",
        "RenCure Full 3-Stage End-to-End": "RenCure Full 3-Stage",
    }

    y = np.arange(len(sub))
    ax.grid(axis="x", color=C_GRID, linewidth=0.55, linestyle="--", zorder=0)
    ax.set_axisbelow(True)

    ax.axhline(5.5, color="#CBD5E1", linestyle="--", linewidth=0.8, zorder=1)
    ax.axhspan(5.5, 8.6, color=C_KIDNEY_TINT, alpha=0.55, zorder=0)

    for i, row in sub.iterrows():
        p = row["pipeline"]
        r_all = float(row["all2070_sample_r"])
        r_top = float(row["all2070_top100_r"])
        sign = float(row["all2070_sign_acc"]) * 100.0

        if "Full 3-Stage" in p:
            col = C_PRIMARY
        elif "Stage 2" in p:
            col = C_CONTROL
        elif "UniCure" in p:
            col = C_UNICURE
        elif "PRnet" in p:
            col = C_PRNET
        else:
            col = C_RIDGE

        ax.plot([r_all, r_top], [i, i], color=col, linewidth=2.0 if "Full" in p else 1.25, alpha=0.85, zorder=3)
        ax.scatter(r_all, i, s=40 if "Full" in p else 24, color=col, edgecolor="white", linewidth=0.7, zorder=4)
        ax.scatter(r_top, i, s=34 if "Full" in p else 21, marker="D", color="white", edgecolor=col, linewidth=1.25, zorder=5)

        fw = "bold" if "Full 3-Stage" in p else "normal"
        tc = C_PRIMARY_DARK if "Full 3-Stage" in p else C_TEXT
        ax.text(r_top + 0.015, i, f"{r_all:.3f}→{r_top:.3f} | {sign:.1f}%",
                va="center", ha="left", fontsize=5.15, fontweight=fw, color=tc)

    s2_pre = sub[sub["pipeline"] == "RenCure Stage 2 + Stage 3 Pretrained"].iloc[0]
    full3 = sub[sub["pipeline"] == "RenCure Full 3-Stage End-to-End"].iloc[0]
    gain = float(full3["all2070_sample_r"]) - float(s2_pre["all2070_sample_r"])
    ax.annotate(
        f"S3 Cal. Δ = +{gain:.3f}",
        xy=(float(full3["all2070_sample_r"]), 7.95),
        xytext=(0.02, 7.82),
        fontsize=5.45, fontweight="bold", color=C_PRIMARY_DARK,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_PRIMARY, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_PRIMARY, lw=0.8),
        zorder=6,
    )

    ax.set_yticks(y)
    ax.set_yticklabels([short_map.get(p, p) for p in sub["pipeline"]], fontsize=5.6)
    ax.set_xlim(-0.03, 0.96)
    ax.set_ylim(-0.6, 8.65)
    ax.axvline(0, color="#94A3B8", linewidth=0.6, zorder=1)
    ax.set_xlabel("Pearson r (SMILES → 2,070 Kidney Genes, All Test n=247)")
    ax.set_title("Stage 3: End-to-End 2,070-Gene Screening", pad=6)

    h1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_PRIMARY, markersize=4.5, label="All-2,070 r")
    h2 = plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="white",
                    markeredgecolor=C_PRIMARY, markersize=4.0, label="Top-100 DEG r")
    ax.legend(handles=[h1, h2], loc="lower right", bbox_to_anchor=(0.985, 0.04),
              fontsize=5.3, frameon=True, facecolor="white", edgecolor=C_GRID)


# ===========================================================================
# SUPPLEMENTARY FIGURES (S1 Learning Curves 3x3, S2a, S2b, S2 composed, S3)
# ===========================================================================

STAGE_HISTORY_CFG = {
    1: {
        "name": "Stage 1: LINCS Pretraining",
        "short": "STAGE 1\nLINCS Pretraining",
        "pill_color": "#475569",
        "json": TABLES_DIR / "stage1_fulllincs_summary.json",
        "loss_ylabel": "Weighted MSE Loss",
        "pearson_keys": [
            ("val_top100_r", "Val Top-100 DEG r", C_PRIMARY, "-", "o"),
            ("val_unseen_drug_r", "Val Unseen-Drug r", C_CONTROL, "--", None),
            ("val_all978_r", "Val All-978 r", C_UNICURE, "-", None),
            ("val_unseen_normal_r", "Val Unseen-Cell r", C_PRNET, ":", None),
        ],
    },
    2: {
        "name": "Stage 2: RPTEC/TERT1 Transfer",
        "short": "STAGE 2\nRPTEC/TERT1 Transfer",
        "pill_color": "#B45309",
        "json": TABLES_DIR / "stage2_holdout_training_history.json",
        "loss_ylabel": "Weighted MSE Loss",
        "pearson_keys": [
            ("val_top100_r", "Val Top-100 DEG r", C_PRIMARY, "-", None),
            ("val_all972_r", "Val All-972 r", C_UNICURE, "-", None),
        ],
    },
    3: {
        "name": "Stage 3: Gene Expansion (978→2,070)",
        "short": "STAGE 3\n2,070-Gene Expansion",
        "pill_color": C_PRIMARY_DARK,
        "json": TABLES_DIR / "stage3_holdout_training_history.json",
        "loss_ylabel": "Calibration MSE Loss",
        "pearson_keys": [
            ("val_top100_r", "Val Top-100 DEG r", C_PRIMARY, "-", None),
            ("val_sample_r", "Val All-1,098 r", C_UNICURE, "-", None),
        ],
    },
}


def _extract_metric_matrix(json_path: Path, key: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return (epochs, matrix[n_seeds, n_epochs], mean_best_epoch) for a recorded history key."""
    d = json.load(open(json_path))
    seeds = sorted(d["seeds"].keys())
    # Keep epochs where all seeds contain `key`
    ep_sets = [
        {int(rec["epoch"]): float(rec[key]) for rec in d["seeds"][s]["history"] if key in rec}
        for s in seeds
    ]
    common_eps = sorted(set.intersection(*(set(m.keys()) for m in ep_sets)))
    epochs = np.array(common_eps, dtype=float)
    mat = np.array([[m[ep] for ep in common_eps] for m in ep_sets], dtype=float)
    best_ep = float(np.mean([d["seeds"][s]["best_epoch"] for s in seeds]))
    return epochs, mat, best_ep


def draw_panel_S1_loss(ax: plt.Axes, stage: int, show_title: bool = True) -> None:
    """Learning curve: 5-seed Train & Validation Loss for a given stage."""
    cfg = STAGE_HISTORY_CFG[stage]
    ep_tr, mat_tr, best_ep = _extract_metric_matrix(cfg["json"], "train_loss")
    ep_va, mat_va, _ = _extract_metric_matrix(cfg["json"], "val_loss")

    ax.grid(color=C_GRID, linewidth=0.5, linestyle="--", zorder=0)
    ax.set_axisbelow(True)

    # Individual seed trajectories (subtle)
    for s_idx in range(mat_tr.shape[0]):
        ax.plot(ep_tr, mat_tr[s_idx], color=C_UNICURE, alpha=0.16, linewidth=0.55, zorder=1)
        ax.plot(ep_va, mat_va[s_idx], color=C_PRIMARY, alpha=0.16, linewidth=0.55, zorder=1)

    for ep, mat, lbl, col, ls in [
        (ep_tr, mat_tr, "Train (5-seed mean±SD)", C_UNICURE, "--"),
        (ep_va, mat_va, "Val (5-seed mean±SD)", C_PRIMARY, "-"),
    ]:
        mu, sd = mat.mean(axis=0), mat.std(axis=0)
        ax.plot(ep, mu, color=col, linestyle=ls, linewidth=1.45, label=lbl, zorder=4)
        ax.fill_between(ep, mu - sd, mu + sd, color=col, alpha=0.16, zorder=2)

    ax.axvline(best_ep, color=C_CONTROL, linestyle=":", linewidth=1.0, zorder=3)
    best_idx = int(np.argmin(np.abs(ep_va - best_ep)))
    best_val = float(mat_va.mean(axis=0)[best_idx])
    y_lo, y_hi = ax.get_ylim()
    ha_side = "right" if best_ep > ep_va[-1] * 0.60 else "left"
    dx = -0.025 * ep_va[-1] if ha_side == "right" else 0.025 * ep_va[-1]
    y_txt = best_val + 0.07 * (y_hi - y_lo)
    ax.text(best_ep + dx, y_txt, f"best≈{best_ep:.0f} ({best_val:.3f})",
            fontsize=5.2, color="#92400E", fontweight="bold", va="bottom", ha=ha_side, zorder=6)

    ax.set_ylabel(cfg["loss_ylabel"])
    ax.set_xlabel("Epoch")
    if show_title:
        ax.set_title(f"{cfg['name']} — Loss", pad=5)
    ax.legend(loc="upper right" if stage != 2 else "upper right", fontsize=5.3,
              frameon=True, facecolor="white", edgecolor=C_GRID, framealpha=0.9)


def draw_panel_S1_r2(ax: plt.Axes, stage: int, show_title: bool = True) -> None:
    """Learning curve: 5-seed Train & Validation Global Delta R^2 for a given stage."""
    cfg = STAGE_HISTORY_CFG[stage]
    ep_tr, mat_tr, best_ep = _extract_metric_matrix(cfg["json"], "train_r2")
    ep_va, mat_va, _ = _extract_metric_matrix(cfg["json"], "val_r2")

    ax.grid(color=C_GRID, linewidth=0.5, linestyle="--", zorder=0)
    ax.set_axisbelow(True)

    for s_idx in range(mat_tr.shape[0]):
        ax.plot(ep_tr, mat_tr[s_idx], color=C_UNICURE, alpha=0.16, linewidth=0.55, zorder=1)
        ax.plot(ep_va, mat_va[s_idx], color=C_PRIMARY, alpha=0.16, linewidth=0.55, zorder=1)

    for ep, mat, lbl, col, ls in [
        (ep_tr, mat_tr, "Train ΔR²", C_UNICURE, "--"),
        (ep_va, mat_va, "Val ΔR²", C_PRIMARY, "-"),
    ]:
        mu, sd = mat.mean(axis=0), mat.std(axis=0)
        ax.plot(ep, mu, color=col, linestyle=ls, linewidth=1.45, label=lbl, zorder=4)
        ax.fill_between(ep, mu - sd, mu + sd, color=col, alpha=0.16, zorder=2)

    ax.axvline(best_ep, color=C_CONTROL, linestyle=":", linewidth=1.0, zorder=3)
    ax.axhline(0, color="#94A3B8", linewidth=0.6, zorder=1)
    best_idx = int(np.argmin(np.abs(ep_va - best_ep)))
    best_val = float(mat_va.mean(axis=0)[best_idx])
    ha_side = "right" if best_ep > ep_va[-1] * 0.68 else "left"
    dx = -0.02 * ep_va[-1] if ha_side == "right" else 0.02 * ep_va[-1]
    y_lo, y_hi = ax.get_ylim()
    ax.text(best_ep + dx, y_lo + 0.14 * (y_hi - y_lo), f"val={best_val:.3f}",
            fontsize=5.3, color=C_PRIMARY_DARK, fontweight="bold", va="bottom", ha=ha_side, zorder=6)

    ax.set_ylabel("Global ΔR²")
    ax.set_xlabel("Epoch")
    if show_title:
        ax.set_title(f"{cfg['name']} — Global ΔR²", pad=5)
    ax.legend(loc="lower right", fontsize=5.3, frameon=True, facecolor="white", edgecolor=C_GRID, framealpha=0.9)


def draw_panel_S1_pearson(ax: plt.Axes, stage: int, show_title: bool = True) -> None:
    """Learning curve: 5-seed Validation Pearson r & Top-100 DEG r for a given stage."""
    cfg = STAGE_HISTORY_CFG[stage]
    ax.grid(color=C_GRID, linewidth=0.5, linestyle="--", zorder=0)
    ax.set_axisbelow(True)

    best_ep = 0.0
    best_top_val = 0.0
    ep_ref = None
    for idx, (mkey, lbl, col, ls, _) in enumerate(cfg["pearson_keys"]):
        ep, mat, best_ep = _extract_metric_matrix(cfg["json"], mkey)
        ep_ref = ep
        mu, sd = mat.mean(axis=0), mat.std(axis=0)
        ax.plot(ep, mu, color=col, linestyle=ls, linewidth=1.45 if idx == 0 else 1.25, label=lbl, zorder=4)
        ax.fill_between(ep, mu - sd, mu + sd, color=col, alpha=0.14, zorder=2)
        if idx == 0:
            best_idx = int(np.argmin(np.abs(ep - best_ep)))
            best_top_val = float(mu[best_idx])

    ax.axvline(best_ep, color=C_CONTROL, linestyle=":", linewidth=1.0, zorder=3)
    if ep_ref is not None:
        ha_side = "right" if best_ep > ep_ref[-1] * 0.68 else "left"
        dx = -0.02 * ep_ref[-1] if ha_side == "right" else 0.02 * ep_ref[-1]
        ax.text(best_ep + dx, best_top_val + 0.015, f"{best_top_val:.3f}",
                fontsize=5.3, color=C_PRIMARY_DARK, fontweight="bold", va="bottom", ha=ha_side, zorder=6)

    y_lo, y_hi = ax.get_ylim()
    bot_pad = 0.12 if stage == 1 else 0.05
    ax.set_ylim(max(0.0, y_lo - bot_pad), y_hi + 0.06)
    ax.set_ylabel("Validation Pearson r")
    ax.set_xlabel("Epoch")
    if show_title:
        ax.set_title(f"{cfg['name']} — Val Pearson r", pad=5)
    ax.legend(loc="lower right", fontsize=5.1, ncol=1 if stage != 1 else 2,
              columnspacing=0.6, handlelength=1.4,
              frameon=True, facecolor="white", edgecolor=C_GRID, framealpha=0.92)


def save_individual_s1_panel(stage: int, kind: str, stem: str, letter: str) -> Tuple[Path, Path]:
    """Save one standalone learning curve panel (300 dpi PNG + vector PDF)."""
    apply_pub_style()
    fig, ax = plt.subplots(figsize=(4.4, 3.15))
    if kind == "loss":
        draw_panel_S1_loss(ax, stage, show_title=True)
    elif kind == "r2":
        draw_panel_S1_r2(ax, stage, show_title=True)
    else:
        draw_panel_S1_pearson(ax, stage, show_title=True)
    ax.text(-0.14, 1.07, letter, transform=ax.transAxes,
            fontsize=11.0, fontweight="bold", color=C_TEXT, va="top")
    fig.tight_layout()
    paths = save_fig(fig, stem, tight=True)
    plt.close(fig)
    return paths


def compose_figS1_A4() -> Tuple[Path, Path]:
    """Compose Fig. S1 (3x3 Learning Curves: Loss, ΔR², Val Pearson r) at exact A4 width."""
    apply_pub_style()
    fig = plt.figure(figsize=(A4_WIDTH_IN, 8.15))  # 210 mm x 207 mm

    gs = gridspec.GridSpec(
        3, 3, figure=fig,
        left=0.105, right=0.985, top=0.935, bottom=0.055,
        wspace=0.30, hspace=0.38,
    )

    col_titles = [
        "Optimization Loss (5-Seed Mean ± SD)",
        "Global ΔR² Convergence",
        "Validation Pearson r & Top-100 r",
    ]
    letters = [["a", "b", "c"], ["d", "e", "f"], ["g", "h", "i"]]

    axes_grid = {}
    for r, stage in enumerate([1, 2, 3]):
        ax_l = fig.add_subplot(gs[r, 0])
        ax_r = fig.add_subplot(gs[r, 1])
        ax_p = fig.add_subplot(gs[r, 2])
        draw_panel_S1_loss(ax_l, stage, show_title=False)
        draw_panel_S1_r2(ax_r, stage, show_title=False)
        draw_panel_S1_pearson(ax_p, stage, show_title=False)
        axes_grid[(r, 0)] = ax_l
        axes_grid[(r, 1)] = ax_r
        axes_grid[(r, 2)] = ax_p

        if r == 0:
            ax_l.set_title(col_titles[0], pad=8, fontsize=7.6)
            ax_r.set_title(col_titles[1], pad=8, fontsize=7.6)
            ax_p.set_title(col_titles[2], pad=8, fontsize=7.6)

        cfg = STAGE_HISTORY_CFG[stage]
        pos_l = ax_l.get_position()
        y_mid = 0.5 * (pos_l.y0 + pos_l.y1)
        fig.patches.append(
            mpatches.FancyBboxPatch(
                (0.008, pos_l.y0 + 0.004), 0.025, pos_l.height - 0.008,
                boxstyle="round,pad=0.003", facecolor=cfg["pill_color"], edgecolor="none",
                alpha=0.14, transform=fig.transFigure, zorder=1,
            )
        )
        fig.text(0.0205, y_mid, cfg["short"], rotation=90, ha="center", va="center",
                 fontsize=6.1, fontweight="bold", color=cfg["pill_color"])

        for c in range(3):
            pos = axes_grid[(r, c)].get_position()
            fig.text(pos.x0 - 0.044, pos.y1 + 0.010, letters[r][c],
                     fontsize=10.5, fontweight="bold", color=C_TEXT, ha="left", va="bottom")

    paths = save_fig(fig, "figS1_learning_curves_composed_A4", tight=False)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# SUPPLEMENTARY FIGURE S2: Stage 1 All-978 (5 Cohorts) & Full-LINCS HPTEC Audit
# ---------------------------------------------------------------------------

def draw_panel_S2a(ax: plt.Axes) -> None:
    """Fig. S2a: Stage 1 All-978 Landmark Pearson r across 5 Cell Cohorts."""
    df = pd.read_csv(TABLES_DIR / "stage1_cancer_vs_kidney_benchmark.csv")
    df_fair = df[df["fair_nonkidney_protocol"] == True]

    cohorts = ["A549", "HA1E", "HEK293", "HPTEC_all355", "HPTEC_10uM_24h"]
    c_lbls = ["A549", "HA1E", "HEK293", "HPTEC\n(All)", "HPTEC\n(10µM)"]
    models = [
        ("Drug_Average", "Drug Avg", C_DRUGAVG),
        ("DLEPS", "DLEPS", C_DLEPS),
        ("Ridge_Regression", "Ridge", C_RIDGE),
        ("PRnet", "PRnet", C_PRNET),
        ("UniCure", "UniCure", C_UNICURE),
        ("RenCure_Stage1_ZeroKidney", "RenCure S1", C_PRIMARY),
    ]
    x = np.arange(len(cohorts))
    w = 0.13
    ax.grid(axis="y", color=C_GRID, linewidth=0.5, linestyle="--", zorder=0)
    ax.set_axisbelow(True)
    for idx, (mkey, mlbl, col) in enumerate(models):
        sub = df_fair[df_fair["model_key"] == mkey].set_index("cell_eval")
        vals = [float(sub.loc[c, "all978_r"]) for c in cohorts]
        ax.bar(x + (idx - 2.5) * w, vals, width=w * 0.92, color=col, label=mlbl, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(c_lbls, fontsize=6.4)
    ax.set_ylabel("All-978 Landmark Pearson r")
    ax.set_ylim(0, 0.42)
    ax.set_title("Stage 1: All-978 Pearson r Across 5 Cell Cohorts", pad=6)
    ax.legend(ncol=3, loc="upper left", fontsize=5.6, columnspacing=0.8)


def draw_panel_S2b(ax: plt.Axes) -> None:
    """Fig. S2b: Full-LINCS HPTEC Audit (5-Seed Full-LINCS, HPTEC held out)."""
    audit = json.load(open(TABLES_DIR / "stage1_hptec_zeroshot_audit.json"))
    cats = [
        "HPTEC All\n(n=192)",
        "HPTEC 10µM/24h\n(n=31)",
        f"TAS≥0.3\n(n={audit['hptec_tas_ge03_n']})",
    ]
    all978_vals = [
        float(audit["hptec_all355_all978_r"]),
        float(audit["hptec_10uM24h_all978_r"]),
        float(audit["hptec_tas_ge03_all978_r"]),
    ]
    top100_vals = [
        float(audit["hptec_all355_top100_r"]),
        float(audit["hptec_10uM24h_top100_r"]),
        np.nan,
    ]
    x2 = np.arange(len(cats))
    ax.grid(axis="y", color=C_GRID, linewidth=0.5, linestyle="--", zorder=0)
    ax.set_axisbelow(True)
    b1 = ax.bar(x2 - 0.17, all978_vals, width=0.32, color=C_CONTROL, label="All-978 r", zorder=3)
    b2 = ax.bar(x2[:2] + 0.17, top100_vals[:2], width=0.32, color=C_PRIMARY, label="Top-100 DEG r", zorder=3)
    for bar, v in zip(b1, all978_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom",
                fontsize=6.0, fontweight="bold", color="#92400E")
    for bar, v in zip(b2, top100_vals[:2]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom",
                fontsize=6.0, fontweight="bold", color=C_PRIMARY_DARK)
    ax.text(
        0.975, 0.96,
        f"5-Seed Full-LINCS (HPTEC held out)\n"
        f"Sign Acc: {audit['hptec_all355_top100_sign_acc']*100:.1f}%\n"
        f"Mean Cross-Cell r: {audit['mean_spec']['mean_cross_cell_r']:.3f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.55, color=C_TEXT,
        bbox=dict(boxstyle="round,pad=0.26", facecolor=C_BG_TINT, edgecolor="#CBD5E1", lw=0.7),
    )
    ax.set_xticks(x2)
    ax.set_xticklabels(cats, fontsize=5.8)
    ax.set_xlim(-0.52, 2.28)
    ax.set_ylim(0, 0.88)
    ax.set_ylabel("Pearson r")
    ax.set_title("Full-LINCS HPTEC Audit", pad=6)
    ax.legend(loc="upper left", fontsize=5.7)


# ---------------------------------------------------------------------------
# SUPPLEMENTARY FIGURE S2c-e: Stage 2 Miller (2026) Calibrated State Metrics
# ---------------------------------------------------------------------------

S2_MILLER_MODELS = [
    ("B5_UniCure_NoTransfer", "UniCure (No Trans.)"),
    ("B3_DLEPS", "DLEPS (No Trans.)"),
    ("B4_PRnet", "PRnet (No Trans.)"),
    ("B1_Drug_Average", "Drug Avg (LINCS)"),
    ("B2_Ridge_LINCS", "Ridge (LINCS)"),
    ("Stage1_NoTransfer", "RenCure S1 (No Trans.)"),
    ("Stage2_FromScratch", "RenCure S2 (Scratch)"),
    ("Stage2_RenCure_Transfer", "RenCure S2 (Transfer)"),
]

S2_MILLER_SPECS = {
    "wr2_vs_mean": ("Weighted R² vs. Mean", "c", (-0.115, 0.165), 0.0, "Mean baseline (0.0)"),
    "pds_cos": ("PDS Cosine (Discrimination)", "d", (0.35, 1.06), 0.50, "Random (0.50)"),
    "effect_size_spearman": ("Effect-Size Spearman ρ", "e", (-0.28, 0.38), 0.0, "Zero (0.0)"),
}


def draw_panel_S2_miller(ax: plt.Axes, metric: str, show_ylabels: bool = True, show_legend: bool = True) -> None:
    """Draw one panel of Fig. S2c-e (Miller 2026 / State Calibrated Metrics)."""
    df = pd.read_csv(TABLES_DIR / "stage2_calibrated_miller_state_metrics.csv")
    sub_all = df[df["test_slice"] == "All_Test"].set_index("model_key")
    sub_nov = df[df["test_slice"] == "Novel_Drugs_Test"].set_index("model_key")

    title, _, xlim, ref_x, ref_lbl = S2_MILLER_SPECS[metric]
    y = np.arange(len(S2_MILLER_MODELS))
    h = 0.35

    ax.grid(axis="x", color=C_GRID, linewidth=0.5, linestyle="--", zorder=0)
    ax.set_axisbelow(True)
    ax.axvline(ref_x, color="#64748B", linestyle="--", linewidth=0.85, zorder=2)

    for i, (mkey, _) in enumerate(S2_MILLER_MODELS):
        v_all = float(sub_all.loc[mkey, metric])
        v_nov = float(sub_nov.loc[mkey, metric])
        is_main = (mkey == "Stage2_RenCure_Transfer")
        is_scr = (mkey == "Stage2_FromScratch")

        c1 = C_PRIMARY if is_main else (C_CONTROL if is_scr else C_RIDGE)
        c2 = "#F87171" if is_main else ("#FBBF24" if is_scr else "#CBD5E1")

        ax.barh(i + h / 2, v_all, height=h, color=c1, zorder=3)
        ax.barh(i - h / 2, v_nov, height=h, color=c2, edgecolor=c1, linewidth=0.55, zorder=3)

        if is_main:
            ax.text(v_all + 0.008 * (xlim[1] - xlim[0]), i + h / 2,
                    f"{v_all:+.3f}" if ref_x == 0 else f"{v_all:.3f}",
                    va="center", ha="left", fontsize=5.6, fontweight="bold", color=C_PRIMARY_DARK)
            ax.text(v_nov + 0.008 * (xlim[1] - xlim[0]), i - h / 2,
                    f"{v_nov:+.3f}" if ref_x == 0 else f"{v_nov:.3f}",
                    va="center", ha="left", fontsize=5.4, fontweight="bold", color=C_PRIMARY)

    ax.set_yticks(y)
    if show_ylabels:
        ax.set_yticklabels([lbl for _, lbl in S2_MILLER_MODELS], fontsize=6.0)
    else:
        ax.set_yticklabels([])
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(S2_MILLER_MODELS) - 0.35)
    ax.set_title(title, pad=6, fontsize=7.8)
    ax.set_xlabel(title)
    ax.text(ref_x + 0.015 * (xlim[1] - xlim[0]), 0.15, ref_lbl,
            fontsize=5.2, color=C_MUTED, va="bottom", ha="left", style="italic")

    if show_legend:
        h1 = mpatches.Patch(facecolor=C_PRIMARY, label="All Test (n=247)")
        h2 = mpatches.Patch(facecolor="#F87171", edgecolor=C_PRIMARY, lw=0.55, label="Novel Drugs (n=80)")
        ax.legend(handles=[h1, h2], loc="lower right", bbox_to_anchor=(0.98, 0.14), fontsize=5.4, frameon=True,
                  facecolor="white", edgecolor=C_GRID)


def save_individual_s2_miller_panel(metric: str, stem: str, letter: str) -> Tuple[Path, Path]:
    """Save one standalone Fig. S2c-e Miller/State panel (300 dpi PNG + vector PDF)."""
    apply_pub_style()
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    draw_panel_S2_miller(ax, metric, show_ylabels=True, show_legend=True)
    ax.text(-0.16, 1.07, letter, transform=ax.transAxes,
            fontsize=11.0, fontweight="bold", color=C_TEXT, va="top")
    fig.tight_layout()
    paths = save_fig(fig, stem, tight=True)
    plt.close(fig)
    return paths


def compose_figS2_A4() -> Tuple[Path, Path]:
    """Compose combined Fig. S2 at exact A4 width (210 mm): top a-b (Stage 1), bottom c-e (Stage 2)."""
    apply_pub_style()
    fig = plt.figure(figsize=(A4_WIDTH_IN, 7.65))  # 210 mm x 194 mm

    gs = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.0, 1.08],
        left=0.145, right=0.968, top=0.935, bottom=0.068,
        hspace=0.35,
    )

    # Top row: Stage 1 All-978 across 5 cohorts (a) + Full-LINCS HPTEC Audit (b)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], width_ratios=[1.42, 1.0], wspace=0.26)
    ax_a = fig.add_subplot(gs_top[0])
    ax_b = fig.add_subplot(gs_top[1])
    draw_panel_S2a(ax_a)
    draw_panel_S2b(ax_b)

    # Bottom row: Stage 2 Miller (2026) Calibrated State Metrics (c, d, e)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], width_ratios=[1.15, 1.0, 1.0], wspace=0.18)
    bot_axes = []
    for col_idx, metric in enumerate(["wr2_vs_mean", "pds_cos", "effect_size_spearman"]):
        ax_m = fig.add_subplot(gs_bot[col_idx])
        draw_panel_S2_miller(ax_m, metric, show_ylabels=(col_idx == 0), show_legend=(col_idx == 0))
        bot_axes.append(ax_m)

    # Subtle vertical row pills on the left margin
    for ax_ref, label, pill_col in [
        (ax_a, "STAGE 1\nAll-978 & HPTEC", "#475569"),
        (bot_axes[0], "STAGE 2\nCalibrated Metrics", "#B45309"),
    ]:
        pos = ax_ref.get_position()
        y_mid = 0.5 * (pos.y0 + pos.y1)
        fig.patches.append(
            mpatches.FancyBboxPatch(
                (0.008, pos.y0 + 0.004), 0.026, pos.height - 0.008,
                boxstyle="round,pad=0.003", facecolor=pill_col, edgecolor="none",
                alpha=0.14, transform=fig.transFigure, zorder=1,
            )
        )
        fig.text(0.021, y_mid, label, rotation=90, ha="center", va="center",
                 fontsize=6.1, fontweight="bold", color=pill_col)

    # Panel letters aligned consistently
    pos_a = ax_a.get_position()
    pos_b = ax_b.get_position()
    fig.text(pos_a.x0 - 0.085, pos_a.y1 + 0.014, "a", fontsize=11.0, fontweight="bold", color=C_TEXT, ha="left", va="bottom")
    fig.text(pos_b.x0 - 0.052, pos_b.y1 + 0.014, "b", fontsize=11.0, fontweight="bold", color=C_TEXT, ha="left", va="bottom")

    for col_idx, letter in enumerate(["c", "d", "e"]):
        pos_m = bot_axes[col_idx].get_position()
        dx = -0.085 if col_idx == 0 else -0.018
        fig.text(pos_m.x0 + dx, pos_m.y1 + 0.014, letter, fontsize=11.0, fontweight="bold", color=C_TEXT, ha="left", va="bottom")

    paths = save_fig(fig, "figS2_supplementary_benchmarks_A4", tight=False)
    plt.close(fig)
    return paths


# ===========================================================================
# INDIVIDUAL SUB-PANELS + FINAL A4-WIDTH COMPOSED MAIN FIGURE 2
# ===========================================================================

def save_individual_panel(draw_fn, stem: str, panel_letter: str, figsize=(4.55, 3.45)) -> Tuple[Path, Path]:
    """Render one standalone main panel at 300 dpi PNG + vector PDF."""
    apply_pub_style()
    fig, ax = plt.subplots(figsize=figsize)
    draw_fn(ax)
    ax.text(-0.13, 1.07, panel_letter, transform=ax.transAxes,
            fontsize=11.5, fontweight="bold", color=C_TEXT, va="top")
    fig.tight_layout()
    paths = save_fig(fig, stem, tight=True)
    plt.close(fig)
    return paths


def compose_fig2_A4() -> Tuple[Path, Path]:
    """Compose the final 3x2 Main Figure 2 at exact A4 paper width (210 mm = 8.27 in)."""
    apply_pub_style()
    fig = plt.figure(figsize=(A4_WIDTH_IN, 9.75))  # 210 mm x 247.65 mm

    gs = gridspec.GridSpec(
        3, 2, figure=fig,
        left=0.162, right=0.985, top=0.955, bottom=0.048,
        wspace=0.33, hspace=0.37,
    )

    panels = [
        (0, 0, draw_panel_2a, "a"),
        (0, 1, draw_panel_2b, "b"),
        (1, 0, draw_panel_2c, "c"),
        (1, 1, draw_panel_2d, "d"),
        (2, 0, draw_panel_2e, "e"),
        (2, 1, draw_panel_2f, "f"),
    ]

    axes_grid = {}
    for r, c, fn, letter in panels:
        ax = fig.add_subplot(gs[r, c])
        fn(ax)
        axes_grid[(r, c)] = ax

    stage_meta = [
        (0, "STAGE 1\nLINCS Pretraining", "#475569"),
        (1, "STAGE 2\nRPTEC/TERT1 Transfer", "#B45309"),
        (2, "STAGE 3\n2,070-Gene Expansion", C_PRIMARY_DARK),
    ]

    for r, label, pill_col in stage_meta:
        pos_l = axes_grid[(r, 0)].get_position()
        pos_r = axes_grid[(r, 1)].get_position()
        y_mid = 0.5 * (pos_l.y0 + pos_l.y1)
        fig.patches.append(
            mpatches.FancyBboxPatch(
                (0.008, pos_l.y0 + 0.005), 0.026, pos_l.height - 0.010,
                boxstyle="round,pad=0.003", facecolor=pill_col, edgecolor="none",
                alpha=0.14, transform=fig.transFigure, zorder=1,
            )
        )
        fig.text(
            0.021, y_mid, label,
            rotation=90, ha="center", va="center",
            fontsize=6.3, fontweight="bold", color=pill_col,
        )
        fig.text(pos_l.x0 - 0.092, pos_l.y1 + 0.013, panels[r * 2][3],
                 fontsize=11.5, fontweight="bold", color=C_TEXT, ha="left", va="bottom")
        fig.text(pos_r.x0 - 0.068, pos_r.y1 + 0.013, panels[r * 2 + 1][3],
                 fontsize=11.5, fontweight="bold", color=C_TEXT, ha="left", va="bottom")

    paths = save_fig(fig, "fig2_main_composed_A4", tight=False)
    plt.close(fig)
    return paths


def generate_all() -> Dict[str, Path]:
    """Run full pipeline in order: individual panels -> supplementary -> A4 compositions."""
    outputs: Dict[str, Path] = {}
    for stem, letter, fn, sz in [
        ("fig2a_stage1_cross_cell_benchmark", "a", draw_panel_2a, (4.7, 3.5)),
        ("fig2b_stage1_accuracy_vs_specificity", "b", draw_panel_2b, (4.7, 3.5)),
        ("fig2c_stage2_rptec_transfer", "c", draw_panel_2c, (5.2, 3.6)),
        ("fig2d_stage2_stratified_generalization", "d", draw_panel_2d, (4.7, 3.5)),
        ("fig2e_stage3_ols_blindspot_recovery", "e", draw_panel_2e, (4.9, 3.5)),
        ("fig2f_stage3_end2end_2070_screening", "f", draw_panel_2f, (5.3, 3.6)),
    ]:
        png, _ = save_individual_panel(fn, stem, letter, figsize=sz)
        outputs[stem] = png

    # 2A. Individual Learning Curve Sub-Panels (Fig. S1a - S1i)
    for stage, kind, stem, letter in [
        (1, "loss", "figS1a_stage1_loss_curve", "a"),
        (1, "r2", "figS1b_stage1_r2_curve", "b"),
        (1, "pearson", "figS1c_stage1_pearson_curve", "c"),
        (2, "loss", "figS1d_stage2_loss_curve", "d"),
        (2, "r2", "figS1e_stage2_r2_curve", "e"),
        (2, "pearson", "figS1f_stage2_pearson_curve", "f"),
        (3, "loss", "figS1g_stage3_loss_curve", "g"),
        (3, "r2", "figS1h_stage3_r2_curve", "h"),
        (3, "pearson", "figS1i_stage3_pearson_curve", "i"),
    ]:
        outputs[stem] = save_individual_s1_panel(stage, kind, stem, letter)[0]

    # 2B. Individual Supplementary Sub-Panels (Fig. S2a-S2e)
    outputs["figS2a_stage1_all978_5cohorts"] = save_individual_panel(
        draw_panel_S2a, "figS2a_stage1_all978_5cohorts", "a", figsize=(5.0, 3.55)
    )[0]
    outputs["figS2b_fulllincs_hptec_audit"] = save_individual_panel(
        draw_panel_S2b, "figS2b_fulllincs_hptec_audit", "b", figsize=(4.2, 3.55)
    )[0]
    outputs["figS2c_miller_wr2_vs_mean"] = save_individual_s2_miller_panel(
        "wr2_vs_mean", "figS2c_miller_wr2_vs_mean", "c"
    )[0]
    outputs["figS2d_miller_pds_cos"] = save_individual_s2_miller_panel(
        "pds_cos", "figS2d_miller_pds_cos", "d"
    )[0]
    outputs["figS2e_miller_effect_size"] = save_individual_s2_miller_panel(
        "effect_size_spearman", "figS2e_miller_effect_size", "e"
    )[0]

    # 3. Final A4-Width Composed Figures (in exact sequential order: Fig. 2, Fig. S1, Fig. S2)
    outputs["fig2_main_composed_A4"] = compose_fig2_A4()[0]
    outputs["figS1_learning_curves_composed_A4"] = compose_figS1_A4()[0]
    outputs["figS2_supplementary_benchmarks_A4"] = compose_figS2_A4()[0]
    return outputs


if __name__ == "__main__":
    out = generate_all()
    for k, p in out.items():
        print(f"OK: {k} -> {p}")
