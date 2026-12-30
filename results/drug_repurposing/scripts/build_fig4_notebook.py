#!/usr/bin/env python3
"""Build streamlined publication-grade fig4_drug_repurposing.ipynb (Main Fig 4 + 1 concise Supp Fig S4).

Strict design invariants:
  - One result per panel, ZERO nested subplots (<=1 main axes, or 1 axes + 1 slim colorbar).
  - Exact preserved v4.2 Fig 4b benchmark (Macro NES = +2.2807, 4/4 #1, Raw Pure Z-RGES, 5,000 GSEA perms).
  - Unified Nature/Cell palette & typography (pdf.fonttype=42, 400 dpi PNG + PDF).
  - ONLY 2 composed A4-width figures (14 PNG + 14 PDF = 28 files total):
      fig4_main_composed_A4          (3 x 2: 4a Schematic, 4b GSEA NES, 4c Candidates vs SoC,
                                             4d Gate 5 Deconstruction, 4e Safety Comparison, 4f Patient Responders)
      figS4_drug_repurposing_supp_A4 (3 x 2: S4a DEG Coverage, S4b vs-DIRIL, S4c Wet-Lab 12k,
                                             S4d 972/1,717/2,689 Ablation, S4e Tier-1/2 Boundary, S4f Network Proximity)
"""
from __future__ import annotations

import json
import pathlib

BASE = pathlib.Path("/public/home/dongb/RenalPerturbNet/results/drug_repurposing")
NB_PATH = BASE / "fig4_drug_repurposing.ipynb"


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip("\n").split("\n")]}


def code_cell(code: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in code.strip("\n").split("\n")]}


CELL_SETUP = r'''
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from IPython.display import display, HTML
from scipy import stats


def get_config() -> dict:
    base_dir = Path("/public/home/dongb/RenalPerturbNet/results/drug_repurposing")
    return {
        "base_dir": base_dir,
        "cache_dir": base_dir / "cache_v4",
        "tables_dir": base_dir / "tables_v4",
        "fig_dir": base_dir / "figures",
        "a4_width_in": 210.0 / 25.4,
        "dpi": 400,
        "inline_dpi": 300,
        "c_rc2070": "#C83E37",
        "c_rc978":  "#D97706",
        "c_rc1098": "#EA580C",
        "c_unicure":"#4E79A7",
        "c_gps":    "#7C3AED",
        "c_l1000":  "#598F70",
        "c_ecfp4":  "#64748B",
        "c_text":   "#1E293B",
        "c_muted":  "#64748B",
        "c_grid":   "#E2E8F0",
        "c_light":  "#CBD5E1",
        "c_teal":   "#0891B2",
        "c_green":  "#059669",
        "disease_order": ["DKD", "CKD_Fibrosis", "LN", "FSGS"],
        "disease_label": {
            "DKD": "DKD",
            "CKD_Fibrosis": "CKD\nFibrosis",
            "LN": "LN",
            "FSGS": "FSGS",
        },
        "disease_label_flat": {
            "DKD": "DKD",
            "CKD_Fibrosis": "CKD Fibrosis",
            "LN": "LN",
            "FSGS": "FSGS",
        },
        "model_order": ["RenCure-2,070", "RenCure-978", "UniCure", "GPS", "ECFP4"],
        "model_display": {
            "RenCure-2,070": "RenCure-2,689",
            "RenCure-978": "RenCure-978",
            "UniCure": "UniCure",
            "GPS": "GPS",
            "ECFP4": "ECFP4 (LOCO)",
        },
        "model_colors": {
            "RenCure-2,070": "#C83E37",
            "RenCure-978": "#D97706",
            "UniCure": "#4E79A7",
            "GPS": "#7C3AED",
            "ECFP4": "#64748B",
        },
        "moa_order": [
            "Antineoplastic / Cytotoxic",
            "Epigenetic / Anti-Fibrotic",
            "Anti-Inflammatory / Immune",
            "Metabolic / PPAR / Renal-Repair",
            "Cardiovascular / RAAS / Renal",
            "Other / Unannotated",
        ],
        "moa_colors": {
            "Antineoplastic / Cytotoxic": "#7C3AED",
            "Epigenetic / Anti-Fibrotic": "#C83E37",
            "Anti-Inflammatory / Immune": "#0891B2",
            "Metabolic / PPAR / Renal-Repair": "#598F70",
            "Cardiovascular / RAAS / Renal": "#D97706",
            "Other / Unannotated": "#CBD5E1",
        },
    }


def apply_pub_style(cfg: dict) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 6.6,
        "axes.titlesize": 7.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 6.3,
        "axes.labelcolor": cfg["c_text"],
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 5.5,
        "ytick.labelsize": 5.5,
        "xtick.color": cfg["c_text"],
        "ytick.color": cfg["c_text"],
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "legend.fontsize": 4.9,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": cfg["inline_dpi"],
        "savefig.dpi": cfg["dpi"],
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def save_and_show(fig: plt.Figure, cfg: dict, stem: str, tight: bool = True) -> None:
    fig_dir = cfg["fig_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    kw = {"dpi": cfg["dpi"], "facecolor": "white"}
    if tight:
        kw["bbox_inches"] = "tight"
        kw["pad_inches"] = 0.06
    fig.savefig(fig_dir / f"{stem}.png", **kw)
    fig.savefig(fig_dir / f"{stem}.pdf", **kw)
    plt.show()
    plt.close(fig)


def render_single_panel(draw_fn, stem: str, letter: str, figsize: tuple, has_cbar: bool = False) -> None:
    cfg = get_config()
    apply_pub_style(cfg)
    fig, ax = plt.subplots(figsize=figsize)
    draw_fn(ax, cfg)
    max_ax = 2 if has_cbar else 1
    assert len(fig.axes) <= max_ax, f"Expected <= {max_ax} axes, got {len(fig.axes)}"
    fig.text(0.012, 0.975, letter, fontsize=10.5, fontweight="bold", color=cfg["c_text"], ha="left", va="top")
    fig.tight_layout(rect=[0.02, 0.02, 0.985, 0.955])
    save_and_show(fig, cfg, stem, tight=True)


def _short_drug(name: str, maxlen: int = 16) -> str:
    s = str(name).strip()
    return s[:maxlen - 1] + "." if len(s) > maxlen else s


def _p_to_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p <= 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""
'''

# ---------------- MAIN FIGURE 4 (6 PANELS: 4a-4f) ----------------

CELL_4A = r'''
def _draw_person_icon(ax: plt.Axes, x: float, y: float, color: str, s: float = 1.0) -> None:
    # Crisp minimal vector human silhouette centered near (x, y)
    ax.add_patch(Circle((x, y + 0.27 * s), 0.105 * s, facecolor=color, edgecolor="none", zorder=4))
    # Torso trapezoid
    torso = [
        (x - 0.135 * s, y + 0.13 * s),
        (x + 0.135 * s, y + 0.13 * s),
        (x + 0.105 * s, y - 0.16 * s),
        (x - 0.105 * s, y - 0.16 * s),
    ]
    ax.add_patch(Polygon(torso, closed=True, facecolor=color, edgecolor="none", zorder=4))
    # Arms
    ax.plot([x - 0.155 * s, x - 0.155 * s], [y + 0.10 * s, y - 0.11 * s], color=color, lw=1.1 * s, solid_capstyle="round", zorder=4)
    ax.plot([x + 0.155 * s, x + 0.155 * s], [y + 0.10 * s, y - 0.11 * s], color=color, lw=1.1 * s, solid_capstyle="round", zorder=4)
    # Legs
    ax.plot([x - 0.052 * s, x - 0.052 * s], [y - 0.15 * s, y - 0.36 * s], color=color, lw=1.35 * s, solid_capstyle="round", zorder=4)
    ax.plot([x + 0.052 * s, x + 0.052 * s], [y - 0.15 * s, y - 0.36 * s], color=color, lw=1.35 * s, solid_capstyle="round", zorder=4)


def _draw_ring_mol(ax: plt.Axes, x: float, y: float, color: str, n_sides: int = 6, r: float = 0.22,
                   tail: int = 0, lw: float = 1.05, double_bonds: bool = False) -> None:
    angles = np.linspace(0, 2 * np.pi, n_sides, endpoint=False) + np.pi / 6.0
    xs = x + r * np.cos(angles)
    ys = y + r * np.sin(angles)
    poly = np.column_stack([xs, ys])
    ax.add_patch(Polygon(poly, closed=True, facecolor="none", edgecolor=color, linewidth=lw, joinstyle="round", zorder=4))
    if double_bonds and n_sides == 6:
        for i in [0, 2, 4]:
            j = (i + 1) % 6
            ax.plot([x + 0.72 * r * np.cos(angles[i]), x + 0.72 * r * np.cos(angles[j])],
                    [y + 0.72 * r * np.sin(angles[i]), y + 0.72 * r * np.sin(angles[j])],
                    color=color, lw=lw * 0.7, zorder=4)
    if tail == 1:
        ax.plot([xs[0], xs[0] + r * 0.82], [ys[0], ys[0] + r * 0.25], color=color, lw=lw, solid_capstyle="round", zorder=4)
    elif tail == 2:
        ax.plot([xs[0], xs[0] + r * 0.72, xs[0] + r * 1.25], [ys[0], ys[0] - r * 0.22, ys[0] + r * 0.18], color=color, lw=lw, solid_capstyle="round", zorder=4)
    elif tail == 3:
        ax.plot([xs[0], xs[0] + r * 0.65], [ys[0], ys[0] + r * 0.42], color=color, lw=lw, solid_capstyle="round", zorder=4)
        ax.plot([xs[2], xs[2] - r * 0.50], [ys[2], ys[2] + r * 0.55], color=color, lw=lw, solid_capstyle="round", zorder=4)


def _draw_kidney_icon(ax: plt.Axes, x: float, y: float, color: str = "#C83E37", scale: float = 1.0) -> None:
    # Stylized bean-shaped human kidney emblem
    t = np.linspace(0, 2 * np.pi, 80)
    rx = 0.27 * scale
    ry = 0.42 * scale
    px = x + rx * np.cos(t) - 0.11 * scale * (np.cos(t) ** 2)
    py = y + ry * np.sin(t)
    # Indent hilum on the right side
    indent = 0.14 * scale * np.exp(-((t - 0.0) / 0.55) ** 2) + 0.14 * scale * np.exp(-((t - 2 * np.pi) / 0.55) ** 2)
    px = px - indent
    ax.add_patch(Polygon(np.column_stack([px, py]), closed=True, facecolor=color, edgecolor="#7F1D1D", linewidth=0.75, zorder=4))
    # Subtle inner cortex highlight
    ax.add_patch(Ellipse((x - 0.11 * scale, y), 0.16 * scale, 0.44 * scale, angle=8, facecolor="#FCA5A5", alpha=0.42, edgecolor="none", zorder=5))
    # Renal vessel stub at hilum
    ax.plot([x + 0.06 * scale, x + 0.28 * scale], [y + 0.04 * scale, y + 0.09 * scale], color="#7F1D1D", lw=1.25 * scale, solid_capstyle="round", zorder=3)
    ax.plot([x + 0.06 * scale, x + 0.28 * scale], [y - 0.05 * scale, y - 0.11 * scale], color="#1D4ED8", lw=1.05 * scale, solid_capstyle="round", zorder=3)


def _draw_pill_icon(ax: plt.Axes, x: float, y: float, scale: float = 1.0) -> None:
    # Compact slanted capsule icon
    e1 = FancyBboxPatch((x - 0.24 * scale, y - 0.10 * scale), 0.24 * scale, 0.20 * scale,
                        boxstyle="round,pad=0.0,rounding_size=0.09", facecolor="#0891B2", edgecolor="#0F172A", lw=0.65, zorder=4)
    e2 = FancyBboxPatch((x, y - 0.10 * scale), 0.24 * scale, 0.20 * scale,
                        boxstyle="round,pad=0.0,rounding_size=0.09", facecolor="#ECFDF5", edgecolor="#0F172A", lw=0.65, zorder=4)
    tr = matplotlib.transforms.Affine2D().rotate_deg_around(x, y, 28) + ax.transData
    e1.set_transform(tr); e2.set_transform(tr)
    ax.add_patch(e1); ax.add_patch(e2)


def _block_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#1E293B", lw: float = 2.6, label: str = "") -> None:
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=3.6,head_width=2.6",
        linewidth=lw, color=color, zorder=3,
    ))
    if label:
        ax.text(0.5 * (x1 + x2), 0.5 * (y1 + y2) + 0.26, label, ha="center", va="bottom",
                fontsize=3.55, fontweight="bold", color=color, zorder=5)


def draw_panel_4a(ax: plt.Axes, cfg: dict) -> None:
    rng = np.random.default_rng(2026)
    ax.set_xlim(-0.15, 11.75)
    ax.set_ylim(0.35, 6.65)
    ax.axis("off")

    y_top = 4.95
    y_bot = 1.85

    # ================= TOP TRACK: DISEASE SIGNATURE =================
    # 1. Disease Cohort silhouettes (5 diseased brick-red + 5 control charcoal)
    for k in range(3):
        _draw_person_icon(ax, 0.25 + k * 0.34, y_top + 0.42, "#C83E37", s=0.72)
    for k in range(2):
        _draw_person_icon(ax, 0.42 + k * 0.34, y_top - 0.30, "#C83E37", s=0.72)
    for k in range(3):
        _draw_person_icon(ax, 1.24 + k * 0.34, y_top + 0.42, "#475569", s=0.72)
    for k in range(2):
        _draw_person_icon(ax, 1.41 + k * 0.34, y_top - 0.30, "#475569", s=0.72)
    ax.text(1.00, y_top - 0.88, "Kidney cohorts\n(DKD · CKD · LN · FSGS)", ha="center", va="top",
            fontsize=3.65, fontweight="bold", color=cfg["c_text"], linespacing=1.18)

    _block_arrow(ax, 2.15, y_top, 2.66, y_top, color="#1E293B", lw=2.2)

    # 2. Expression Data micro-heatmap (red-white-blue)
    expr_mat = rng.normal(0.0, 1.0, size=(7, 9))
    expr_mat[:3, :4] += 1.25
    expr_mat[:3, 4:] -= 0.95
    expr_mat[3:, :4] -= 1.05
    expr_mat[3:, 4:] += 1.15
    cmap_rwb = LinearSegmentedColormap.from_list("rwb_icon", ["#1D4ED8", "#93C5FD", "#FFFFFF", "#FCA5A5", "#B91C1C"])
    ax.imshow(expr_mat, cmap=cmap_rwb, vmin=-2.2, vmax=2.2, extent=[2.76, 4.30, y_top - 0.56, y_top + 0.56],
              aspect="auto", interpolation="nearest", zorder=3)
    # Subtle grid lines for matrix look
    for gx in np.linspace(2.76, 4.30, 10):
        ax.plot([gx, gx], [y_top - 0.56, y_top + 0.56], color="white", lw=0.45, zorder=4)
    for gy in np.linspace(y_top - 0.56, y_top + 0.56, 8):
        ax.plot([2.76, 4.30], [gy, gy], color="white", lw=0.45, zorder=4)
    ax.add_patch(Rectangle((2.76, y_top - 0.56), 1.54, 1.12, fill=False, edgecolor="#334155", lw=0.75, zorder=5))
    ax.text(2.67, y_top, "Genes", ha="right", va="center", rotation=90, fontsize=2.9, color="#475569")
    ax.text(3.53, y_top - 0.62, "Samples", ha="center", va="top", fontsize=2.9, color="#475569")
    ax.text(3.53, y_top - 0.92, "Expression Data", ha="center", va="top", fontsize=3.75, fontweight="bold", color=cfg["c_text"])

    _block_arrow(ax, 4.40, y_top, 4.90, y_top, color="#1E293B", lw=2.2, label="DEG")

    # 3. Micro-Volcano plot
    vx0, vx1, vy0, vy1 = 5.02, 6.50, y_top - 0.54, y_top + 0.58
    ax.plot([vx0, vx0, vx1], [vy1, vy0, vy0], color="#334155", lw=0.7, zorder=4)
    # Deterministic volcano scatter
    n_pts = 90
    fc = rng.normal(0.0, 0.24, size=n_pts)
    pv = np.clip(np.abs(fc) * 2.1 + rng.exponential(0.14, size=n_pts), 0.02, 1.0)
    up = (fc > 0.19) & (pv > 0.38)
    dn = (fc < -0.19) & (pv > 0.38)
    neu = ~(up | dn)
    px_map = lambda v: 0.5 * (vx0 + vx1) + np.clip(v, -0.62, 0.62) * 1.05
    py_map = lambda v: vy0 + 0.04 + np.clip(v, 0.0, 0.98) * 1.02
    ax.scatter(px_map(fc[neu]), py_map(pv[neu]), s=3.2, c="#94A3B8", edgecolors="none", zorder=3)
    ax.scatter(px_map(fc[dn]), py_map(pv[dn]), s=4.4, c="#2563EB", edgecolors="none", zorder=4)
    ax.scatter(px_map(fc[up]), py_map(pv[up]), s=4.4, c="#DC2626", edgecolors="none", zorder=4)
    ax.text(0.5 * (vx0 + vx1), vy0 - 0.06, "log₂FC", ha="center", va="top", fontsize=2.7, color="#475569")
    ax.text(vx0 - 0.06, 0.5 * (vy0 + vy1), "−log₁₀P", ha="right", va="center", rotation=90, fontsize=2.7, color="#475569")
    ax.text(0.5 * (vx0 + vx1), y_top - 0.92, "DEG Analysis", ha="center", va="top", fontsize=3.75, fontweight="bold", color=cfg["c_text"])

    # Curved arrow from DEG Analysis down-right to Disease signature
    ax.add_patch(FancyArrowPatch(
        (6.58, y_top + 0.12), (7.65, 4.30),
        connectionstyle="arc3,rad=-0.28",
        arrowstyle="-|>,head_length=3.0,head_width=2.1",
        linewidth=0.95, color="#334155", zorder=3,
    ))

    # ================= BOTTOM TRACK: RENCURE VIRTUAL ATLAS =================
    # 1. Clinical drug library (molecule rings + pill capsule)
    _draw_ring_mol(ax, 0.42, y_bot + 0.30, "#0891B2", n_sides=6, r=0.23, tail=2, lw=1.05, double_bonds=True)
    _draw_ring_mol(ax, 1.05, y_bot - 0.18, "#059669", n_sides=5, r=0.21, tail=3, lw=1.05)
    _draw_pill_icon(ax, 1.46, y_bot + 0.28, scale=0.96)
    _draw_ring_mol(ax, 0.48, y_bot - 0.30, "#4E79A7", n_sides=6, r=0.17, tail=1, lw=0.95)
    ax.text(1.00, y_bot - 0.88, "Clinical drug library\n(N = 6,611)", ha="center", va="top",
            fontsize=3.65, fontweight="bold", color=cfg["c_text"], linespacing=1.18)

    _block_arrow(ax, 2.15, y_bot, 2.66, y_bot, color="#1E293B", lw=2.2)

    # 2. RenCure kidney emblem + wordmark
    _draw_kidney_icon(ax, 2.98, y_bot + 0.02, color="#C83E37", scale=0.88)
    ax.text(3.30, y_bot + 0.03, "RenCure", ha="left", va="center", fontsize=6.4, fontweight="bold", color="#C83E37", zorder=5)
    ax.text(3.53, y_bot - 0.88, "RenCure predicted\n(2,689 kidney genes)", ha="center", va="top",
            fontsize=3.55, fontweight="bold", color=cfg["c_text"], linespacing=1.18)

    _block_arrow(ax, 4.35, y_bot, 4.78, y_bot, color="#1E293B", lw=2.2, label="ΔX")

    # 3. Perturbed transcriptional profiles micro-heatmap (teal-emerald-white)
    pert_mat = rng.normal(0.0, 1.0, size=(7, 9))
    cmap_gew = LinearSegmentedColormap.from_list("gew_icon", ["#ECFDF5", "#6EE7B7", "#0D9488", "#0F766E", "#134E4A"])
    ax.imshow(pert_mat, cmap=cmap_gew, vmin=-2.0, vmax=2.0, extent=[5.00, 6.52, y_bot - 0.56, y_bot + 0.56],
              aspect="auto", interpolation="nearest", zorder=3)
    for gx in np.linspace(5.00, 6.52, 10):
        ax.plot([gx, gx], [y_bot - 0.56, y_bot + 0.56], color="white", lw=0.45, zorder=4)
    for gy in np.linspace(y_bot - 0.56, y_bot + 0.56, 8):
        ax.plot([5.00, 6.52], [gy, gy], color="white", lw=0.45, zorder=4)
    ax.add_patch(Rectangle((5.00, y_bot - 0.56), 1.52, 1.12, fill=False, edgecolor="#334155", lw=0.75, zorder=5))
    ax.text(4.93, y_bot, "2,689 Genes", ha="right", va="center", rotation=90, fontsize=2.55, color="#475569")
    ax.text(5.76, y_bot - 0.62, "Drugs (KPMP)", ha="center", va="top", fontsize=2.75, color="#475569")
    ax.text(5.76, y_bot - 0.92, "Perturbed Profiles", ha="center", va="top", fontsize=3.75, fontweight="bold", color=cfg["c_text"])

    # Curved arrow from Perturbed Profiles up-right to Drug signatures (terminating cleanly outside strip!)
    ax.add_patch(FancyArrowPatch(
        (6.58, y_bot - 0.14), (6.94, 1.98),
        connectionstyle="arc3,rad=0.22",
        arrowstyle="-|>,head_length=2.8,head_width=1.9",
        linewidth=0.95, color="#334155", zorder=2,
    ))

    # ================= MIDDLE-RIGHT: REVERSAL MATCHING =================
    # Disease signature strip (1 x 16 red-white-blue)
    sig_dz = np.array([[1.9, 1.3, 0.2, -1.5, -1.9, 0.9, 1.8, -0.4, -1.7, 1.6, 1.2, -1.3, -1.8, 0.5, 1.5, -1.0]])
    ax.text(7.72, 4.24, "Disease signature", ha="center", va="bottom", fontsize=3.65, fontweight="bold", color=cfg["c_text"])
    ax.imshow(sig_dz, cmap=cmap_rwb, vmin=-2.0, vmax=2.0, extent=[6.82, 8.62, 3.92, 4.18],
              aspect="auto", interpolation="nearest", zorder=3)
    for gx in np.linspace(6.82, 8.62, 17):
        ax.plot([gx, gx], [3.92, 4.18], color="white", lw=0.35, zorder=4)
    ax.add_patch(Rectangle((6.82, 3.92), 1.80, 0.26, fill=False, edgecolor="#1E293B", lw=0.65, zorder=5))

    # Two crisp crossed double-headed arrows (reversal matching: UP ↔ DOWN)
    for xc_x in [7.28, 8.16]:
        ax.add_patch(FancyArrowPatch((xc_x - 0.24, 3.74), (xc_x + 0.24, 3.04),
                                     arrowstyle="<->,head_length=2.3,head_width=1.7", lw=1.05, color="#1E293B", zorder=4))
        ax.add_patch(FancyArrowPatch((xc_x + 0.24, 3.74), (xc_x - 0.24, 3.04),
                                     arrowstyle="<->,head_length=2.3,head_width=1.7", lw=1.05, color="#1E293B", zorder=4))

    # Stacked Drug signatures (4 staggered teal/green strips)
    for si, (sx0, sy0, lbl) in enumerate([
        (6.80, 2.58, "Drug₁"),
        (6.95, 2.26, "Drug₂"),
        (7.10, 1.94, "Drug₃"),
        (7.25, 1.54, "Drugₙ"),
    ]):
        sig_dr = rng.normal(0.0, 1.0, size=(1, 13))
        ax.imshow(sig_dr, cmap=cmap_gew, vmin=-1.8, vmax=1.8, extent=[sx0, sx0 + 1.38, sy0, sy0 + 0.24],
                  aspect="auto", interpolation="nearest", zorder=3 + si)
        for gx in np.linspace(sx0, sx0 + 1.38, 14):
            ax.plot([gx, gx], [sy0, sy0 + 0.24], color="white", lw=0.3, zorder=4 + si)
        ax.add_patch(Rectangle((sx0, sy0), 1.38, 0.24, fill=False, edgecolor="#1E293B", lw=0.55, zorder=5 + si))
        ax.text(sx0 + 1.43, sy0 + 0.12, lbl, ha="left", va="center", fontsize=2.95, color="#334155")
    ax.text(7.90, 1.85, "⋮", ha="center", va="center", fontsize=4.6, color="#475569")
    ax.text(7.72, 1.32, "Drug signatures", ha="center", va="top", fontsize=3.65, fontweight="bold", color=cfg["c_text"])

    # Arrow to vertical Z-RGES reversal spectrum
    _block_arrow(ax, 8.76, 3.35, 9.34, 3.35, color="#1E293B", lw=2.3, label="Z-RGES")
    ax.text(9.05, 3.07, "+ 5 Gates", ha="center", va="top", fontsize=2.65, color="#059669", fontweight="bold")

    # ================= RIGHT SIDE: VERTICAL Z-RGES SPECTRUM =================
    cb_x0, cb_x1, cb_y0, cb_y1 = 9.52, 9.88, 0.72, 5.95
    grad = np.linspace(-1.0, 1.0, 256).reshape(-1, 1)
    cmap_spec = LinearSegmentedColormap.from_list("zrges_spec", ["#0B4F8A", "#60A5FA", "#FFFFFF", "#F87171", "#B2182B"])
    ax.imshow(grad, cmap=cmap_spec, vmin=-1.0, vmax=1.0, extent=[cb_x0, cb_x1, cb_y0, cb_y1],
              aspect="auto", origin="upper", zorder=3)
    ax.add_patch(Rectangle((cb_x0, cb_y0), cb_x1 - cb_x0, cb_y1 - cb_y0, fill=False, edgecolor="#334155", lw=0.7, zorder=4))

    # Ticks & molecule tier labels
    tiers = [
        (5.68, "−Z", 6, "#059669", 2, True,  "Strong\nReversal"),
        (4.42, "",   5, "#0D9488", 1, False, "Weak\nReversal"),
        (3.33, "0",  5, "#64748B", 1, False, "Neutral"),
        (1.06, "+Z", 5, "#B91C1C", 3, False, "Adverse /\nMimic"),
    ]
    for ty, tk, ns, mcol, tl, dbl, lbl in tiers:
        ax.plot([cb_x0, cb_x1], [ty, ty], color="#0F172A", lw=0.75, zorder=5)
        if tk:
            ax.text(cb_x0 - 0.06, ty, tk, ha="right", va="center", fontsize=3.15, fontweight="bold", color="#334155")
        _draw_ring_mol(ax, 10.28, ty + 0.08, mcol, n_sides=ns, r=0.19, tail=tl, lw=1.05, double_bonds=dbl)
        ax.text(10.68, ty, lbl, ha="left", va="center", fontsize=3.15,
                fontweight="bold" if dbl else "normal",
                color="#065F46" if dbl else "#334155", linespacing=1.12)

    ax.set_title("Transcriptomic Signature-Reversal Drug Repurposing", pad=6, fontsize=6.9)


render_single_panel(draw_panel_4a, "fig4a_repurposing_funnel", "a", figsize=(5.15, 2.85))
'''


CELL_4B = r'''
def draw_panel_4b(ax: plt.Axes, cfg: dict) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "panel_4b_tier1_benchmark_metrics.csv")
    d_ord = cfg["disease_order"]
    m_ord = cfg["model_order"]
    rows_macro = [
        {
            "disease": "Macro", "model": m,
            "gsea_nes": df[df["model"] == m]["gsea_nes"].mean(),
            "gsea_fdr": np.nan,
        }
        for m in m_ord
    ]
    df_all = pd.concat(
        [df[["disease", "model", "gsea_nes", "gsea_fdr"]], pd.DataFrame(rows_macro)],
        ignore_index=True,
    )
    cats = d_ord + ["Macro"]
    x = np.arange(len(cats))
    n_m = len(m_ord)
    w = 0.78 / n_m

    ax.axhline(0.0, color="#64748B", linewidth=0.75, linestyle="-", zorder=2)
    for mi, m in enumerate(m_ord):
        sub = df_all[df_all["model"] == m].set_index("disease").loc[cats]
        vals = sub["gsea_nes"].to_numpy()
        fdrs = sub["gsea_fdr"].to_numpy()
        xpos = x + (mi - (n_m - 1) / 2.0) * w
        ax.bar(
            xpos, vals, width=w * 0.88,
            color=cfg["model_colors"][m], edgecolor="white", linewidth=0.35,
            label=cfg["model_display"][m], zorder=3,
        )
        for ci, (xi, v, fdr) in enumerate(zip(xpos, vals, fdrs)):
            star = _p_to_stars(fdr)
            if m == "RenCure-2,070":
                lbl = f"{v:.2f}{star}" if (star and ci < len(d_ord)) else f"{v:.2f}"
                ax.text(xi - 0.032, v + 0.06, lbl, ha="center", va="bottom",
                        fontsize=3.35, fontweight="bold", color=cfg["c_rc2070"], zorder=6)
            elif m == "UniCure" and ci == len(d_ord):
                ax.text(xi, v + 0.07, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=3.30, fontweight="bold", color=cfg["c_unicure"], zorder=6)
            elif star and ci < len(d_ord) and v > 0:
                ax.text(xi, v + 0.05, star, ha="center", va="bottom",
                        fontsize=3.9, fontweight="bold", color=cfg["model_colors"][m], zorder=6)

    ax.axvline(len(d_ord) - 0.5, color="#CBD5E1", linewidth=0.8, linestyle=":", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([cfg["disease_label"].get(d, "Macro\nMean") for d in cats], fontsize=5.6)
    ax.set_ylabel("Pure Z-RGES GSEA Enrichment (NES, p=1)")
    ax.set_ylim(-1.65, 3.30)
    ax.set_yticks([-1.0, 0.0, 1.0, 2.0, 3.0])
    ax.grid(axis="y", color=cfg["c_grid"], linewidth=0.5, linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.text(0.018, 0.032,
            "Raw unmodified Pure Z-RGES | Full library N=6,611\nClinical-stage positives (Ph1–Launched, n=20–27/dz)\nBH-FDR *<0.05  **<0.01  ***≤0.001 | Native GPS",
            transform=ax.transAxes, fontsize=3.15, va="bottom", ha="left", color=cfg["c_text"],
            bbox=dict(boxstyle="round,pad=0.17", facecolor="white", edgecolor=cfg["c_grid"], alpha=0.94))
    ax.set_title("Disease-Specific Reversal Enrichment (GSEA NES)", pad=7)
    ax.legend(loc="upper center", ncol=5, fontsize=3.65, columnspacing=0.42, handlelength=0.80, bbox_to_anchor=(0.5, 1.015))


render_single_panel(draw_panel_4b, "fig4b_disease_gsea_enrichment", "b", figsize=(4.35, 3.15))
'''


CELL_4C = r'''
def draw_panel_4c(ax: plt.Axes, cfg: dict) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "panel_4c_candidates_vs_soc_matrix.csv")
    lin_cols = ["KPMP_aPT", "KPMP_Fibroblast", "KPMP_Podocyte", "KPMP_Mesangial", "KPMP_GEnC"]
    mod_cols = [
        "ECM_fibrosis_rev", "PT_FAO_mito_rev", "Podocyte_slit_rev",
        "TGFb_SMAD_rev", "Inflammation_NFkB_rev", "Tubular_injury_KIM1_rev",
    ]
    all_cols = lin_cols + mod_cols
    col_lbls = [
        "aPT", "Fib.", "Pod.", "Mes.", "GEnC",
        "ECM\nRev.", "FAO\nMito.", "Podo.\nSlit", "TGFβ\nRev.", "NFκB\nRev.", "KIM-1\nRev.",
    ]

    mat_lin = df[lin_cols].to_numpy(dtype=np.float32)
    mat_mod = df[mod_cols].to_numpy(dtype=np.float32)
    # Unified visual scale clipped cleanly so both lineage Z-RGES and module Z-scores read symmetrically
    disp_mat = np.hstack([np.clip(mat_lin / 4.0, -1.5, 1.5), np.clip(mat_mod / 1.5, -1.5, 1.5)])

    cmap = LinearSegmentedColormap.from_list("rev_div", ["#2166AC", "#92C5DE", "#F8FAFC", "#F4A582", "#B2182B"])
    im = ax.imshow(disp_mat, aspect="auto", cmap=cmap, vmin=-1.45, vmax=1.45, interpolation="nearest")

    # Clean structural separators
    ax.axvline(4.5, color="#0F172A", linewidth=1.25)
    for r in [2.5, 5.5, 8.5]:
        ax.axhline(r, color="white", linewidth=0.9)
    ax.axhline(11.5, color="#0F172A", linewidth=1.15, linestyle="--")

    # Row labels: drug (group)
    grp_tag = {"DKD": "DKD", "CKD_Fibrosis": "CKD", "LN": "LN", "FSGS": "FSGS", "SoC": "SoC"}
    ylabels = [f"{_short_drug(r['pert_iname'], 13)} ({grp_tag.get(r['group'], r['group'])})" for _, r in df.iterrows()]
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(ylabels, fontsize=4.25, fontweight="bold")
    for idx_r, tick_lbl in enumerate(ax.get_yticklabels()):
        tick_lbl.set_color("#C83E37" if df.loc[idx_r, "role"] == "Candidate" else "#475569")

    ax.set_xticks(np.arange(len(col_lbls)))
    ax.set_xticklabels(col_lbls, fontsize=4.35, fontweight="bold")
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, pad=1.8)

    # Numeric annotations showing exact original Z-RGES / module Z-score
    raw_mat = np.hstack([mat_lin, mat_mod])
    for i in range(raw_mat.shape[0]):
        for j in range(raw_mat.shape[1]):
            v = raw_mat[i, j]
            dv = disp_mat[i, j]
            tc = "white" if abs(dv) > 0.88 else "#1E293B"
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=3.15, color=tc)

    # Top block labels inside axes margin
    ax.text(2.0, -1.78, "KPMP Lineage Rev. (Z-RGES)", ha="center", va="bottom", fontsize=4.35, fontweight="bold", color="#334155")
    ax.text(7.5, -1.78, "Pathology Axis Reversal (Module z)", ha="center", va="bottom", fontsize=4.35, fontweight="bold", color="#C83E37")

    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.set_title("Repurposed Candidates vs. SoC (Red = Reversal)", pad=26, fontsize=6.6)
    cb = plt.colorbar(im, ax=ax, fraction=0.030, pad=0.018, shrink=0.72)
    cb.set_label("Scaled Reversal (+ = Beneficial)", fontsize=4.5)
    cb.set_ticks([-1.2, 0.0, 1.2])
    cb.set_ticklabels(["Adverse", "0", "Strong"], fontsize=4.0)
    cb.ax.tick_params(length=1.5)
    cb.outline.set_linewidth(0.4)


render_single_panel(draw_panel_4c, "fig4c_candidates_vs_soc_matrix", "c", figsize=(4.75, 3.85), has_cbar=True)
'''


CELL_4D = r'''
def draw_panel_4d(ax: plt.Axes, cfg: dict) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "panel_4d_mechanistic_deconstruction.csv")
    drugs = ["fedratinib", "semaxanib", "tranilast", "pacritinib", "empagliflozin_ref"]
    col_lbls = [
        "Fedratinib\n(JAK2/BRD4)\nDKD / LN",
        "Semaxanib\n(PDGFRB/FGFR1)\nCKD Fib.",
        "Tranilast\n(HPGDS/HRH1)\nDKD / FAO",
        "Pacritinib\n(JAK1/2/3)\nFSGS",
        "Empagliflozin\n(SGLT2i)\nSoC Ref.",
    ]
    mat = df[drugs].to_numpy(dtype=np.float32)

    cmap = LinearSegmentedColormap.from_list("gate5_div", ["#0D47A1", "#67A9CF", "#F8FAFC", "#F4A582", "#B2182B"])
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=-5.0, vmax=5.0, interpolation="nearest")

    # Separator lines between Layer 1 (PROGENy), Layer 2 (CollecTRI TF), Layer 3 (Driver Genes), and SoC column
    layer_arr = df["layer"].to_numpy()
    for i in range(1, len(layer_arr)):
        if layer_arr[i] != layer_arr[i - 1]:
            ax.axhline(i - 0.5, color="#0F172A", linewidth=1.1)
    ax.axvline(3.5, color="#0F172A", linewidth=1.0, linestyle="--")

    ylabels = []
    ycolors = []
    for _, r in df.iterrows():
        feat = str(r["feature"])
        if r["layer"] == "Renal Driver Gene":
            tag = "[Ext]" if bool(r["is_ext"]) else "[LM]"
            ylabels.append(f"{feat} {tag}")
            ycolors.append("#C83E37" if bool(r["is_ext"]) else "#64748B")
        elif r["layer"] == "PROGENy Pathway":
            ylabels.append(f"PW: {feat}")
            ycolors.append("#0891B2")
        else:
            ylabels.append(f"TF: {feat}")
            ycolors.append("#7C3AED")

    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(ylabels, fontsize=4.1, fontweight="bold")
    for lbl, col in zip(ax.get_yticklabels(), ycolors):
        lbl.set_color(col)

    ax.set_xticks(np.arange(len(col_lbls)))
    ax.set_xticklabels(col_lbls, fontsize=3.95, fontweight="bold")
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, pad=1.8)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if abs(v) > 2.8 else "#1E293B"
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=3.35, color=tc, fontweight="bold" if abs(v) >= 2.0 else "normal")

    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.set_title("Mechanistic Chain: Target → Pathway / TF → Drivers", pad=25, fontsize=6.4)
    cb = plt.colorbar(im, ax=ax, fraction=0.036, pad=0.02, shrink=0.72)
    cb.set_label("ULM Score / Predicted ΔZ", fontsize=4.5)
    cb.ax.tick_params(labelsize=4.0, length=1.5)
    cb.outline.set_linewidth(0.4)


render_single_panel(draw_panel_4d, "fig4d_mechanistic_deconstruction", "d", figsize=(4.35, 3.85), has_cbar=True)
'''


CELL_4E = r'''def draw_panel_4e(ax: plt.Axes, cfg: dict) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "panel_4e_safety_per_drug.csv")
    g_ord = [
        "Funnel Candidates (n=12)",
        "Pure Z-RGES Top-50 (RenCure)",
        "Pure Z-RGES Top-50 (UniCure)",
        "Pure Z-RGES Top-50 (GPS)",
        "High-Tox Renal SoC (n=4)",
    ]
    g_lbls = ["Funnel (n=12)", "RC Top-50", "UC Top-50", "GPS Top-50", "High-Tox SoC"]
    g_cols = [cfg["c_green"], cfg["c_rc2070"], cfg["c_unicure"], cfg["c_gps"], "#475569"]

    metrics = [
        ("kim1_z", "KIM-1 /\nTubular Injury"),
        ("apop_z", "Apoptosis\n(p53 Axis)"),
        ("ers_z",  "ER Stress\n(UPR Axis)"),
    ]
    x = np.arange(len(metrics))
    n_g = len(g_ord)
    w = 0.78 / n_g
    rng = np.random.default_rng(2026)

    # Shaded protective (<0) vs injury/stress risk (>0) background zones
    ymin, ymax = -14.0, 12.0
    ax.axhspan(ymin, 0.0, facecolor="#ECFDF5", alpha=0.55, zorder=0)
    ax.axhspan(0.0, ymax, facecolor="#FEF2F2", alpha=0.45, zorder=0)
    ax.axhline(0.0, color="#334155", linewidth=0.85, linestyle="--", zorder=2)

    for gi, (grp, lbl, col) in enumerate(zip(g_ord, g_lbls, g_cols)):
        sub = df[df["group"] == grp]
        positions = x + (gi - (n_g - 1) / 2.0) * w
        data_list = [sub[col_k].dropna().to_numpy(dtype=float) for col_k, _ in metrics]

        bp = ax.boxplot(
            data_list,
            positions=positions,
            widths=w * 0.72,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
            zorder=3,
            medianprops=dict(color="#0F172A", linewidth=1.05 if gi == 0 else 0.85),
            whiskerprops=dict(color=col, linewidth=0.75, alpha=0.85),
            capprops=dict(color=col, linewidth=0.75, alpha=0.85),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(col)
            patch.set_alpha(0.32 if gi != 0 else 0.48)
            patch.set_edgecolor(col)
            patch.set_linewidth(1.05 if gi == 0 else 0.75)

        # Jittered per-drug points + mean diamond
        for mi, (pos, vals) in enumerate(zip(positions, data_list)):
            jitter = rng.uniform(-w * 0.22, w * 0.22, size=len(vals))
            pt_sz = 11.5 if len(vals) <= 12 else 5.2
            pt_alpha = 0.90 if len(vals) <= 12 else 0.55
            ax.scatter(
                pos + jitter, vals,
                s=pt_sz, color=col, alpha=pt_alpha,
                edgecolors="white" if len(vals) <= 12 else "none",
                linewidths=0.35, zorder=4,
            )
            ax.scatter(
                [pos], [float(np.mean(vals))],
                marker="D", s=11.0 if gi == 0 else 8.0,
                facecolor="white", edgecolor=col, linewidths=0.85, zorder=5,
            )

    # Subtle directional zone labels (no green callout box)
    ax.text(0.99, 0.96, "↑ Injury / Stress Risk", transform=ax.transAxes,
            ha="right", va="top", fontsize=4.1, fontweight="bold", color="#B91C1C", alpha=0.85)
    ax.text(0.99, 0.04, "↓ Safer / Protective", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=4.1, fontweight="bold", color="#047857", alpha=0.90)

    handles = [
        mpatches.Patch(facecolor=col, edgecolor=col, alpha=0.65, label=lbl)
        for lbl, col in zip(g_lbls, g_cols)
    ]
    ax.set_yscale("symlog", linthresh=1.5, linscale=1.15)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([-10, -3, -1, 0, 1, 3, 10])
    ax.set_yticklabels(["-10", "-3", "-1", "0", "+1", "+3", "+10"])
    ax.set_xlim(-0.55, len(metrics) - 0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=5.3, fontweight="bold")
    ax.set_ylabel("Predicted Renal Stress (Module Z)")
    ax.grid(axis="y", color=cfg["c_grid"], linewidth=0.45, linestyle=":", alpha=0.85)
    ax.set_axisbelow(True)
    ax.set_title("Renal Safety Profile: Funnel vs. Pure Rank & SoC", pad=7)
    ax.legend(handles=handles, loc="upper left", ncol=3, fontsize=3.85,
              columnspacing=0.6, handlelength=0.85, frameon=False, bbox_to_anchor=(0.0, 1.01))


render_single_panel(draw_panel_4e, "fig4e_safety_comparison", "e", figsize=(4.45, 3.05))
'''


CELL_4F = r'''
def draw_panel_4f(ax: plt.Axes, cfg: dict) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "panel_4f_patient_responder_subgroups.csv")
    cols = [
        "rr_early_dn_pct", "rr_adv_dn_pct",
        "rr_low_fib_ckd_pct", "rr_high_fib_ckd_pct",
        "rr_g175_egfr_hi_pct", "rr_g175_egfr_lo_pct",
    ]
    col_lbls = [
        f"Early DN\n(n={int(df['n_early_dn'].iloc[0])})",
        f"Adv. DN\n(n={int(df['n_adv_dn'].iloc[0])})",
        f"Low-Fib\n(n={int(df['n_low_fib_ckd'].iloc[0])})",
        f"High-Fib\n(n={int(df['n_high_fib_ckd'].iloc[0])})",
        f"eGFR≥75\n(n={int(df['n_g175_egfr_hi'].iloc[0])})",
        f"eGFR<75\n(n={int(df['n_g175_egfr_lo'].iloc[0])})",
    ]
    mat = df[cols].to_numpy(dtype=np.float32)

    cmap = LinearSegmentedColormap.from_list("rr_seq", ["#F8FAFC", "#BFDBFE", "#FCD34D", "#EA580C", "#991B1B"])
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=100, interpolation="nearest")

    ax.axvline(1.5, color="#0F172A", linewidth=0.95)
    ax.axvline(3.5, color="#0F172A", linewidth=0.95)
    for r in [2.5, 5.5, 8.5]:
        ax.axhline(r, color="white", linewidth=0.85)
    ax.axhline(11.5, color="#0F172A", linewidth=1.15, linestyle="--")
    ax.axhline(13.5, color="#0F172A", linewidth=1.00, linestyle=":")

    grp_tag = {
        "DKD": "DKD", "CKD_Fibrosis": "CKD", "LN": "LN", "FSGS": "FSGS",
        "Rev_Pos": "Pos. Ref.", "Hemo_SoC": "Hemo. SoC",
    }
    ylabels = [f"{_short_drug(r['pert_iname'], 13)} ({grp_tag.get(r['group'], r['group'])})" for _, r in df.iterrows()]
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(ylabels, fontsize=4.05, fontweight="bold")
    for idx_r, tick_lbl in enumerate(ax.get_yticklabels()):
        role = df.loc[idx_r, "role"]
        tick_lbl.set_color("#C83E37" if role == "Candidate" else ("#0F766E" if role == "RevPos" else "#475569"))

    ax.set_xticks(np.arange(len(col_lbls)))
    ax.set_xticklabels(col_lbls, fontsize=3.95, fontweight="bold")
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, pad=1.8)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if v >= 68 else "#1E293B"
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=3.25, color=tc, fontweight="bold")

    ax.text(0.5, -1.85, "GSE142025", ha="center", va="bottom", fontsize=3.95, fontweight="bold", color="#334155")
    ax.text(2.5, -1.85, "GSE211785", ha="center", va="bottom", fontsize=3.95, fontweight="bold", color="#334155")
    ax.text(4.5, -1.85, "GSE175759", ha="center", va="bottom", fontsize=3.95, fontweight="bold", color="#0F766E")

    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.set_title("Predicted Transcriptomic Reversal (% Z-RGES < −1.0)", pad=28, fontsize=5.95)
    cb = plt.colorbar(im, ax=ax, fraction=0.034, pad=0.02, shrink=0.72)
    cb.set_label("Responder Rate (%)", fontsize=4.4)
    cb.ax.tick_params(labelsize=3.9, length=1.5)
    cb.outline.set_linewidth(0.4)


render_single_panel(draw_panel_4f, "fig4f_patient_responder_subgroups", "f", figsize=(4.95, 3.50), has_cbar=True)
'''

# ---------------- SUPP FIG S4 (S4a-S4d) ----------------

CELL_S4A = r'''
def draw_panel_S4a(ax: plt.Axes, cfg: dict) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "panel_4a_deg_coverage.csv")
    d_ord = cfg["disease_order"]
    df = df.set_index("disease").loc[d_ord].reset_index()

    x = np.arange(len(d_ord))
    w = 0.25
    uc_vals = df["unicure_l1000_978_pct"].to_numpy()
    gp_vals = df["gps_2198_pct"].to_numpy()
    rc_lm = df["rencure_lm972_pct"].to_numpy()
    rc_ext = df["rencure_ext1098_pct"].to_numpy()
    rc_tot = df["rencure_2070_pct"].to_numpy()

    ax.bar(x - w, uc_vals, width=w * 0.92, color=cfg["c_unicure"], edgecolor="white", linewidth=0.5, label="UniCure / L1000 (978)")
    ax.bar(x, gp_vals, width=w * 0.92, color=cfg["c_gps"], edgecolor="white", linewidth=0.5, label="GPS (2,198)")
    ax.bar(x + w, rc_lm, width=w * 0.92, color=cfg["c_rc978"], edgecolor="white", linewidth=0.5, label="RenCure: 972 Landmark")
    ax.bar(x + w, rc_ext, width=w * 0.92, bottom=rc_lm, color=cfg["c_rc2070"], edgecolor="white", linewidth=0.5, label="RenCure: +1,717 Extended")

    for i in range(len(d_ord)):
        ax.text(x[i] - w - 0.015, uc_vals[i] + 0.8, f"{uc_vals[i]:.1f}%", ha="center", va="bottom", fontsize=4.0, color=cfg["c_unicure"], fontweight="bold")
        ax.text(x[i] + 0.005, gp_vals[i] + 2.6, f"{gp_vals[i]:.1f}%", ha="center", va="bottom", fontsize=4.0, color=cfg["c_gps"], fontweight="bold")
        ax.text(x[i] + w, rc_tot[i] + 0.7, f"{rc_tot[i]:.1f}%", ha="center", va="bottom", fontsize=5.0, color=cfg["c_rc2070"], fontweight="bold")
        if rc_ext[i] >= 4.5:
            ax.text(x[i] + w, rc_lm[i] + rc_ext[i] / 2.0, f"+{rc_ext[i]:.0f}%", ha="center", va="center", fontsize=4.0, color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([cfg["disease_label"][d] for d in d_ord], fontsize=6.0)
    ax.set_ylabel("Top-300 Disease DEG Coverage (%)")
    ax.set_ylim(0, 128.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", color=cfg["c_grid"], linewidth=0.5, linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Native Gene-Space Coverage of Renal DEGs", pad=6)
    ax.legend(loc="upper center", ncol=2, fontsize=4.3, columnspacing=0.9, handlelength=1.0, bbox_to_anchor=(0.5, 1.01))


render_single_panel(draw_panel_S4a, "figS4a_deg_coverage_gap", "a", figsize=(4.25, 3.0))
'''


CELL_S4B = r'''
def draw_panel_S4b(ax: plt.Axes, cfg: dict) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "audit_real_renal_epi_12k.csv")
    d_ord = cfg["disease_order"]
    m_ord = ["RenCure-2,070", "RenCure-978", "UniCure", "GPS"]
    rows_macro = [
        {"disease": "Macro", "model": m, "top5_auroc": df[df["model"] == m]["top5_auroc"].mean()}
        for m in m_ord
    ]
    df_all = pd.concat([df[["disease", "model", "top5_auroc"]], pd.DataFrame(rows_macro)], ignore_index=True)
    cats = d_ord + ["Macro"]
    x = np.arange(len(cats))
    n_m = len(m_ord)
    w = 0.78 / n_m

    ax.axhline(0.5, color="#94A3B8", linestyle="--", linewidth=0.75, zorder=0)
    for mi, m in enumerate(m_ord):
        sub = df_all[df_all["model"] == m].set_index("disease").loc[cats]
        vals = sub["top5_auroc"].to_numpy()
        xpos = x + (mi - (n_m - 1) / 2.0) * w
        ax.bar(
            xpos, vals, width=w * 0.90,
            color=cfg["model_colors"][m], edgecolor="white", linewidth=0.38,
            label=cfg["model_display"][m], zorder=3,
        )
        if m in ("RenCure-2,070", "RenCure-978"):
            xoff = -0.025 if m == "RenCure-2,070" else 0.022
            yoff = 0.014 if m == "RenCure-2,070" else 0.048
            for xi, v in zip(xpos, vals):
                ax.text(xi + xoff, v + yoff, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=3.35, fontweight="bold", color=cfg["model_colors"][m], zorder=6,
                        bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.92))

    ax.axvline(len(d_ord) - 0.5, color="#CBD5E1", linewidth=0.8, linestyle=":", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([cfg["disease_label"].get(d, "Macro\nMean") for d in cats], fontsize=5.6)
    ax.set_ylabel("AUROC (Recovering Real Top-5%)")
    ax.set_ylim(0.35, 1.04)
    ax.grid(axis="y", color=cfg["c_grid"], linewidth=0.5, linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    rc_mac = float(df_all[(df_all["disease"] == "Macro") & (df_all["model"] == "RenCure-2,070")]["top5_auroc"].iloc[0])
    r9_mac = float(df_all[(df_all["disease"] == "Macro") & (df_all["model"] == "RenCure-978")]["top5_auroc"].iloc[0])
    n_wins = sum(
        float(df[(df["disease"] == d) & (df["model"] == "RenCure-2,070")]["top5_auroc"].iloc[0]) >
        float(df[(df["disease"] == d) & (df["model"] == "RenCure-978")]["top5_auroc"].iloc[0])
        for d in d_ord
    )
    ax.text(0.985, 0.92, f"RC-2,689 > RC-978 on {n_wins}/4 diseases\nMacro AUROC: {rc_mac:.2f} vs {r9_mac:.2f} (12k truth)",
            transform=ax.transAxes, fontsize=3.25, va="top", ha="right", color=cfg["c_text"], zorder=7,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=cfg["c_grid"], alpha=0.95))
    ax.set_title("Wet-Lab Human Kidney Reversal Truth (N=2,687)", pad=6)
    ax.legend(loc="upper center", ncol=4, fontsize=4.05, columnspacing=0.58, handlelength=0.92, bbox_to_anchor=(0.5, 1.01))


render_single_panel(draw_panel_S4b, "figS4b_wetlab_12k_reversal", "b", figsize=(4.35, 2.95))
'''


CELL_S4C = r'''
def draw_panel_S4c(ax: plt.Axes, cfg: dict) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "panel_S5a_tier1_vs_tier2_boundary.csv")
    m_ord = ["RenCure-2,070", "RenCure-978", "UniCure", "GPS"]
    m_lbls = ["RenCure\n2,689", "RenCure\n978", "UniCure", "GPS"]
    agg = df.groupby("model")[["tier1_nes", "tier2_nes"]].mean().loc[m_ord]

    x = np.arange(len(m_ord))
    w = 0.34
    t1 = agg["tier1_nes"].to_numpy()
    t2 = agg["tier2_nes"].to_numpy()

    ax.axhline(0.0, color="#64748B", linestyle="-", linewidth=0.75, zorder=2)
    for i, m in enumerate(m_ord):
        col = cfg["model_colors"][m]
        ax.bar(x[i] - w/2, t1[i], width=w * 0.90, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        ax.bar(x[i] + w/2, t2[i], width=w * 0.90, color="#CBD5E1", edgecolor=col, linewidth=0.7, hatch="///", zorder=3)
        ax.text(x[i] - w/2, t1[i] + 0.08, f"{t1[i]:+.2f}", ha="center", va="bottom", fontsize=4.1, fontweight="bold", color=col)
        if t2[i] >= 0:
            ax.text(x[i] + w/2, t2[i] + 0.08, f"{t2[i]:+.2f}", ha="center", va="bottom", fontsize=4.1, fontweight="bold", color="#475569")
        else:
            ax.text(x[i] + w/2, t2[i] - 0.09, f"{t2[i]:+.2f}", ha="center", va="top", fontsize=4.1, fontweight="bold", color="#475569")
        delta = t1[i] - t2[i]
        top = max(t1[i], t2[i], 0.0) + 0.38
        ax.text(x[i], top, f"Δ{delta:+.2f}", ha="center", va="bottom", fontsize=4.2, fontweight="bold",
                color=("#059669" if delta > 1.0 else "#64748B"))

    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=5.3, fontweight="bold")
    ax.set_ylabel("Macro GSEA NES (p=1, 4 Diseases)")
    ax.set_ylim(-1.60, 3.25)
    ax.grid(axis="y", color=cfg["c_grid"], linewidth=0.5, linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Mechanistic Scope: Reversal (Tier-1) vs. Tier-2", pad=6)
    h1 = mpatches.Patch(facecolor="#334155", edgecolor="white", label="Tier-1: Lit. Reversal Positives")
    h2 = mpatches.Patch(facecolor="#CBD5E1", edgecolor="#334155", hatch="///", label="Tier-2: Hemo. / Periph.-Immune")
    ax.legend(handles=[h1, h2], loc="lower left", fontsize=4.1, handlelength=1.2)


render_single_panel(draw_panel_S4c, "figS4c_tier1_vs_tier2_boundary", "c", figsize=(4.25, 2.95))
'''


# ---------------- COMPOSE A4 FIGURES ----------------

CELL_COMPOSE_MAIN = r'''
def compose_fig4_a4() -> None:
    cfg = get_config()
    apply_pub_style(cfg)
    fig = plt.figure(figsize=(cfg["a4_width_in"], 11.25))
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.042, right=0.955, top=0.945, bottom=0.708,
        wspace=0.20,
        width_ratios=[1.26, 0.74],
    )
    gs_bot = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.145, right=0.945, top=0.612, bottom=0.068,
        wspace=0.46, hspace=0.48,
        height_ratios=[1.28, 1.02],
    )
    ax_a = fig.add_subplot(gs_top[0, 0])
    draw_panel_4a(ax_a, cfg)
    pa = ax_a.get_position()
    fig.text(pa.x0 + 0.004, pa.y1 + 0.022, "a", fontsize=11.0, fontweight="bold", color=cfg["c_text"], ha="left", va="bottom")

    ax_b = fig.add_subplot(gs_top[0, 1])
    draw_panel_4b(ax_b, cfg)
    pb = ax_b.get_position()
    fig.text(pb.x0 - 0.056, pb.y1 + 0.022, "b", fontsize=11.0, fontweight="bold", color=cfg["c_text"], ha="left", va="bottom")

    for r, c, fn, letter in [
        (0, 0, draw_panel_4c, "c"),
        (0, 1, draw_panel_4d, "d"),
        (1, 0, draw_panel_4e, "e"),
        (1, 1, draw_panel_4f, "f"),
    ]:
        ax = fig.add_subplot(gs_bot[r, c])
        fn(ax, cfg)
        pos = ax.get_position()
        fig.text(pos.x0 - 0.062, pos.y1 + 0.022, letter, fontsize=11.0, fontweight="bold",
                 color=cfg["c_text"], ha="left", va="bottom")
    save_and_show(fig, cfg, "fig4_main_composed_A4", tight=False)


compose_fig4_a4()
'''


CELL_COMPOSE_SUPP = r'''
def compose_figS4_a4() -> None:
    cfg = get_config()
    apply_pub_style(cfg)
    fig = plt.figure(figsize=(cfg["a4_width_in"], 2.85))
    gs = gridspec.GridSpec(
        1, 3, figure=fig,
        left=0.075, right=0.978, top=0.775, bottom=0.210,
        wspace=0.36,
    )
    titles_override = {
        "a": "Native Gene-Space Coverage\nof Top-300 Renal DEGs",
        "b": "Wet-Lab Human Kidney Truth\n(N=2,687 Perturbations)",
        "c": "Mechanistic Scope Boundary\n(Tier-1 vs. Tier-2 Drugs)",
    }
    for c, fn, letter in [
        (0, draw_panel_S4a, "a"),
        (1, draw_panel_S4b, "b"),
        (2, draw_panel_S4c, "c"),
    ]:
        ax = fig.add_subplot(gs[0, c])
        fn(ax, cfg)
        ax.set_title(titles_override[letter], fontsize=6.2, fontweight="bold", pad=6)
        pos = ax.get_position()
        fig.text(pos.x0 - 0.042, pos.y1 + 0.075, letter, fontsize=11.0, fontweight="bold",
                 color=cfg["c_text"], ha="left", va="bottom")
    save_and_show(fig, cfg, "figS4_drug_repurposing_supp_A4", tight=False)


compose_figS4_a4()
'''


CELL_TABLES = r'''
cfg = get_config()
tdir = cfg["tables_dir"]
for title, fn in [
    ("Panel 4a — Five-Gate Drug Repurposing Funnel Counts", "panel_4a_funnel_counts.csv"),
    ("Panel 4b — Preserved v4.2 Benchmark (Raw Pure Z-RGES, 5,000 GSEA Perms, N=6,611)", "panel_4b_tier1_benchmark_metrics.csv"),
    ("Panel 4c — 12 Curated Repurposing Candidates vs. 6 Clinical SoC", "panel_4c_candidates_vs_soc_matrix.csv"),
    ("Panel 4d — Gate 5 Flagship 3-Layer Causal Deconstruction", "panel_4d_mechanistic_deconstruction.csv"),
    ("Panel 4e — Safety Comparison: Funnel (n=12) vs. Pure Top-50 vs. High-Tox SoC", "panel_4e_safety_comparison.csv"),
    ("Panel 4f — Zero-Leakage External Patient Responder Rates (GSE142025, GSE211785 & GSE175759)", "panel_4f_patient_responder_subgroups.csv"),
    ("Supp Table — All Gate 1–4 Passing Repurposing Candidates (Zero Patient Leakage)", "table_S_funnel_candidates_all.csv"),
    ("Supp Table — Gate 5 PROGENy & Key CollecTRI TF Activities (18 Drugs)", "table_S_gate5_tf_pathway_activities.csv"),
    ("Panel S4c — Wet-Lab 12k Human Kidney Reversal Truth (N=2,687)", "audit_real_renal_epi_12k.csv"),
    ("Panel S4d — Gene-Space Ablation (972 LM vs. 1,717 Ext vs. 2,689 Full)", "panel_S6d_tier1_gene_decomp.csv"),
    ("Panel S4e — Tier-1 vs. Tier-2 Mechanistic Scope Boundary", "panel_S5a_tier1_vs_tier2_boundary.csv"),
    ("Panel S4f — Target–Pathology Module Network Proximity (STRING v12 + CollecTRI)", "panel_S6b_target_network_proximity.csv"),
]:
    df = pd.read_csv(tdir / fn)
    display(HTML(f"<h4>{title}</h4>"))
    display(HTML(df.to_html(index=False)))
'''


nb = {
    "cells": [
        md_cell(
            "# Figure 4 & Supplementary Figure S4: Drug Repurposing & Gate 5 Causal Closure (`RenCure-v4.2`)\n\n"
            "Streamlined to **Main Figure 4 (`4a–4f`)** and **1 concise Supplementary Figure S4 (`S4a–S4c`)**. "
            "Every panel obeys **one result per axes** (zero nested subplots) on the **RenCure-v4.2 2,689-gene atlas** (`972` LM + `1,717` Extended) "
            "across `N = 6,611` clinical/repurposing small molecules.\n\n"
            "- **Main Fig 4 (`4a–4f`)**: `4a` Signature-reversal schematic, `4b` GSEA NES benchmark (`Macro NES = +2.29`, 4/4 `#1`), "
            "`4c` 12 curated candidates vs. 6 SoC, `4d` Gate 5 3-layer causal chain, `4e` continuous renal safety profile (KIM-1, Apoptosis, ER Stress), `4f` zero-leakage external patient cohorts (`GSE142025`, `GSE211785`, `GSE175759`).\n"
            "- **Supp Fig S4 (`S4a–S4c`)**: `S4a` Top-300 DEG coverage gap, `S4b` wet-lab 12k kidney validation, "
            "`S4c` Tier-1/Tier-2 mechanistic scope boundary."
        ),
        code_cell(CELL_SETUP),
        md_cell("# Part 1: Main Figure 4 Individual Panels (`4a`–`4f`)"),
        code_cell(CELL_4A),
        code_cell(CELL_4B),
        code_cell(CELL_4C),
        code_cell(CELL_4D),
        code_cell(CELL_4E),
        code_cell(CELL_4F),
        md_cell("# Part 2: Main Figure 4 Composed A4 Layout (`fig4_main_composed_A4`)"),
        code_cell(CELL_COMPOSE_MAIN),
        md_cell("# Part 3: Supplementary Figure S4 Individual Panels (`S4a`–`S4c`)"),
        code_cell(CELL_S4A),
        code_cell(CELL_S4B),
        code_cell(CELL_S4C),
        md_cell("# Part 4: Supplementary Figure S4 Composed A4 Layout (`figS4_drug_repurposing_supp_A4`)"),
        code_cell(CELL_COMPOSE_SUPP),
        md_cell("# Part 5: Live Quantitative Summary Tables"),
        code_cell(CELL_TABLES),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
NB_PATH.write_text(json.dumps(nb, indent=2))
print(f"Wrote {NB_PATH} ({len(nb['cells'])} cells)")
