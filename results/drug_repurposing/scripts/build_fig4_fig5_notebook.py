#!/usr/bin/env python3
"""Build publication-grade fig4_fig5_drug_repurposing.ipynb following Plan A:
  - Main Figure 4 (4a-4f): Strategy Optimization, Cross-Lineage Audit & Simulated Closed-Loop ASL
  - Main Figure 5 (5a-5f): Clinical Drug Repurposing, Real-World Safety Anchoring, Patient Stratification & Human Genetics
  - Supplementary Figure S4 (S4a-S4d): Supporting Benchmarks, Scope Boundary & Continuous Renal Stress

Strict design invariants:
  - Every individual panel is drawn and saved independently (PNG 400 dpi + PDF fonttype=42).
  - Every composite A4 figure (Fig 4, Fig 5, Fig S4) is composed and saved independently in its own cell.
  - Preserves exact v4.2 styling, typography, and verified existing panel implementations.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

BASE = pathlib.Path("/public/home/dongb/RenalPerturbNet/results/drug_repurposing")
SCRIPTS = BASE / "scripts"
NB_PATH = BASE / "fig4_fig5_drug_repurposing.ipynb"

# Import existing build_fig4_notebook.py to reuse exact polished setup & panels cleanly
spec = importlib.util.spec_from_file_location("orig_fig4", SCRIPTS / "build_fig4_notebook.py")
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip("\n").split("\n")]}



# ==============================================================================
# UNIFIED PRNET / NATURE-STYLE PASTEL-SCIENTIFIC THEME PALETTE
# ==============================================================================
PRNET_CMAP_REPLACEMENTS = [
    # Diverging heatmaps -> smooth PRNet coral-white-sky-blue spectrum
    (
        '["#2166AC", "#92C5DE", "#F8FAFC", "#F4A582", "#B2182B"]',
        '["#5B9BD5", "#A6CBEB", "#FAFBFD", "#F4ABA2", "#DE645D"]',
    ),
    (
        '["#0D47A1", "#67A9CF", "#F8FAFC", "#F4A582", "#B2182B"]',
        '["#5B9BD5", "#A6CBEB", "#FAFBFD", "#F4ABA2", "#DE645D"]',
    ),
    (
        '["#1D4ED8", "#93C5FD", "#FFFFFF", "#FCA5A5", "#B91C1C"]',
        '["#5B9BD5", "#A6CBEB", "#FFFFFF", "#F4ABA2", "#DE645D"]',
    ),
    (
        '["#0B4F8A", "#60A5FA", "#FFFFFF", "#F87171", "#B2182B"]',
        '["#5B9BD5", "#A6CBEB", "#FFFFFF", "#F4ABA2", "#DE645D"]',
    ),
    (
        '["#1E1B4B", "#7E22CE", "#EA580C", "#FACC15"]',
        '["#5B9BD5", "#A6CBEB", "#FAFBFD", "#F4ABA2", "#DE645D"]',
    ),
    # Sequential responder heatmap (Fig 5d) -> airy peach-to-coral gradient
    (
        '["#F8FAFC", "#BFDBFE", "#FCD34D", "#EA580C", "#991B1B"]',
        '["#F7FAFC", "#FCEBD8", "#F5B885", "#EA836B", "#D95F59"]',
    ),
    # Perturbed profile mini-heatmap (Fig 4a) -> soft PRNet sage-mint gradient
    (
        '["#ECFDF5", "#6EE7B7", "#0D9488", "#0F766E", "#134E4A"]',
        '["#F2F9F4", "#C8E8D2", "#88CCA0", "#55A676", "#357A54"]',
    ),
]

PRNET_HEX_REPLACEMENTS = {
    # Primary model & data palette (PRNet Nature Communications pastel-scientific)
    "#C83E37": "#E06B65",   # RenCure-2,689: soft coral / salmon red
    "#D97706": "#F0A45D",   # RenCure-978: warm apricot / peach-orange
    "#EA580C": "#E8855E",   # Warm terracotta-peach accent
    "#4E79A7": "#6CA6DA",   # UniCure: soft sky / cornflower blue
    "#7C3AED": "#9A8AC4",   # GPS: soft lavender / periwinkle
    "#598F70": "#67B37F",   # L1000 / Metabolic: soft sage green
    "#64748B": "#8D99A6",   # ECFP4 / Muted slate
    "#0891B2": "#5EB5B2",   # Soft mint-teal
    "#059669": "#56A873",   # Fresh sage-leaf green
    # Secondary & schematic accents (soften harsh reds/blues/teals/greens)
    "#DC2626": "#DF6B65",
    "#B91C1C": "#D65E58",
    "#B2182B": "#D65E58",
    "#991B1B": "#C95550",
    "#7F1D1D": "#B84C47",
    "#F87171": "#ED8D87",
    "#FCA5A5": "#F5B8B3",
    "#FEF2F2": "#FDF2F0",
    "#FFF7ED": "#FEF5EC",
    "#FDBA74": "#F5BE8B",
    "#B45309": "#C87D3E",
    "#2563EB": "#5D9AD4",
    "#1D4ED8": "#4E89C4",
    "#0B4F8A": "#4A86C0",
    "#60A5FA": "#8ABBE6",
    "#93C5FD": "#B2D5F2",
    "#16A34A": "#58AD76",
    "#047857": "#489866",
    "#065F46": "#3D855A",
    "#0F5257": "#4A968E",
    "#0F766E": "#4D9E94",
    "#0D9488": "#5BB0A6",
    "#134E4A": "#3D7E76",
    "#ECFDF5": "#EEF7F0",
    "#F0FDFA": "#EDF7F5",
    "#6EE7B7": "#9BD6B0",
    # Text, axes, grid refinement (softer editorial charcoal-slate)
    "#0F172A": "#243240",
    "#1E293B": "#243240",
    "#334155": "#3B4A59",
    "#475569": "#5B6B7C",
    "#E2E8F0": "#E8EEF3",
    "#F8FAFC": "#F7FAFC",
}


def apply_prnet_theme(code: str) -> str:
    # Apply colormap replacements first so exact stop lists match cleanly
    for old_cm, new_cm in PRNET_CMAP_REPLACEMENTS:
        code = code.replace(old_cm, new_cm)
    # Apply case-insensitive hex replacements
    for old_h, new_h in PRNET_HEX_REPLACEMENTS.items():
        code = code.replace(old_h, new_h).replace(old_h.lower(), new_h)
    return code


def code_cell(code: str) -> dict:
    code = apply_prnet_theme(code)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in code.strip("\n").split("\n")]}


# Reuse setup cell as-is
CELL_SETUP = orig.CELL_SETUP

# ==============================================================================
# FIGURE 4 PANELS (4a - 4f): Strategy Optimization & Simulated Closed-Loop ASL
# ==============================================================================

CELL_4A_NEW = r'''
def _draw_person_icon(ax: plt.Axes, x: float, y: float, color: str, s: float = 1.0) -> None:
    ax.add_patch(Circle((x, y + 0.27 * s), 0.105 * s, facecolor=color, edgecolor="none", zorder=4))
    torso = [
        (x - 0.135 * s, y + 0.13 * s),
        (x + 0.135 * s, y + 0.13 * s),
        (x + 0.105 * s, y - 0.16 * s),
        (x - 0.105 * s, y - 0.16 * s),
    ]
    ax.add_patch(Polygon(torso, closed=True, facecolor=color, edgecolor="none", zorder=4))
    ax.plot([x - 0.155 * s, x - 0.155 * s], [y + 0.10 * s, y - 0.11 * s], color=color, lw=1.25 * s, solid_capstyle="round", zorder=4)
    ax.plot([x + 0.155 * s, x + 0.155 * s], [y + 0.10 * s, y - 0.11 * s], color=color, lw=1.25 * s, solid_capstyle="round", zorder=4)
    ax.plot([x - 0.052 * s, x - 0.052 * s], [y - 0.15 * s, y - 0.36 * s], color=color, lw=1.45 * s, solid_capstyle="round", zorder=4)
    ax.plot([x + 0.052 * s, x + 0.052 * s], [y - 0.15 * s, y - 0.36 * s], color=color, lw=1.45 * s, solid_capstyle="round", zorder=4)


def _draw_ring_mol(ax: plt.Axes, x: float, y: float, color: str, n_sides: int = 6, r: float = 0.22,
                   tail: int = 0, lw: float = 1.15, double_bonds: bool = False) -> None:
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
                    color=color, lw=lw * 0.72, zorder=4)
    if tail == 1:
        ax.plot([xs[0], xs[0] + r * 0.82], [ys[0], ys[0] + r * 0.25], color=color, lw=lw, solid_capstyle="round", zorder=4)
    elif tail == 2:
        ax.plot([xs[0], xs[0] + r * 0.72, xs[0] + r * 1.25], [ys[0], ys[0] - r * 0.22, ys[0] + r * 0.18], color=color, lw=lw, solid_capstyle="round", zorder=4)
    elif tail == 3:
        ax.plot([xs[0], xs[0] + r * 0.65], [ys[0], ys[0] + r * 0.42], color=color, lw=lw, solid_capstyle="round", zorder=4)
        ax.plot([xs[2], xs[2] - r * 0.50], [ys[2], ys[2] + r * 0.55], color=color, lw=lw, solid_capstyle="round", zorder=4)


def _draw_kidney_icon(ax: plt.Axes, x: float, y: float, color: str = "#C83E37", scale: float = 1.0) -> None:
    t = np.linspace(0, 2 * np.pi, 80)
    rx = 0.27 * scale
    ry = 0.42 * scale
    px = x + rx * np.cos(t) - 0.11 * scale * (np.cos(t) ** 2)
    py = y + ry * np.sin(t)
    indent = 0.14 * scale * np.exp(-((t - 0.0) / 0.55) ** 2) + 0.14 * scale * np.exp(-((t - 2 * np.pi) / 0.55) ** 2)
    px = px - indent
    ax.add_patch(Polygon(np.column_stack([px, py]), closed=True, facecolor=color, edgecolor="#7F1D1D", linewidth=0.8, zorder=4))
    ax.add_patch(Ellipse((x - 0.11 * scale, y), 0.16 * scale, 0.44 * scale, angle=8, facecolor="#FCA5A5", alpha=0.42, edgecolor="none", zorder=5))
    ax.plot([x + 0.06 * scale, x + 0.28 * scale], [y + 0.04 * scale, y + 0.09 * scale], color="#7F1D1D", lw=1.35 * scale, solid_capstyle="round", zorder=3)
    ax.plot([x + 0.06 * scale, x + 0.28 * scale], [y - 0.05 * scale, y - 0.11 * scale], color="#1D4ED8", lw=1.15 * scale, solid_capstyle="round", zorder=3)


def _draw_pill_icon(ax: plt.Axes, x: float, y: float, scale: float = 1.0) -> None:
    e1 = FancyBboxPatch((x - 0.24 * scale, y - 0.10 * scale), 0.24 * scale, 0.20 * scale,
                        boxstyle="round,pad=0.0,rounding_size=0.09", facecolor="#0891B2", edgecolor="#0F172A", lw=0.75, zorder=4)
    e2 = FancyBboxPatch((x, y - 0.10 * scale), 0.24 * scale, 0.20 * scale,
                        boxstyle="round,pad=0.0,rounding_size=0.09", facecolor="#ECFDF5", edgecolor="#0F172A", lw=0.75, zorder=4)
    tr = matplotlib.transforms.Affine2D().rotate_deg_around(x, y, 28) + ax.transData
    e1.set_transform(tr); e2.set_transform(tr)
    ax.add_patch(e1); ax.add_patch(e2)


def _draw_mini_bars(ax: plt.Axes, x0: float, y0: float, w: float, h: float, heights: list, color: str) -> None:
    # Draw crisp mini phenotype bar chart matching Science DrugReflector style
    ax.plot([x0, x0, x0 + w], [y0 + h, y0, y0], color="#334155", lw=0.75, zorder=4)
    n = len(heights)
    bw = (w - 0.08) / n * 0.68
    xs = np.linspace(x0 + 0.08, x0 + w - 0.08 - bw, n)
    for bx, bh in zip(xs, heights):
        ax.add_patch(Rectangle((bx, y0 + 0.01), bw, bh * (h - 0.05), facecolor=color, edgecolor="none", zorder=4))


def _draw_mini_heatmap(ax: plt.Axes, x0: float, y0: float, w: float, h: float, rng: np.random.Generator) -> None:
    # Draw crisp mini purple-orange-yellow expression matrix (paired scRNA / renal profile)
    mat = rng.uniform(0.0, 1.0, size=(4, 6))
    cmap_inf = LinearSegmentedColormap.from_list("mini_inf", ["#1E1B4B", "#7E22CE", "#EA580C", "#FACC15"])
    ax.imshow(mat, cmap=cmap_inf, vmin=0.0, vmax=1.0, extent=[x0, x0 + w, y0, y0 + h],
              aspect="auto", interpolation="nearest", zorder=3)
    for gx in np.linspace(x0, x0 + w, 7):
        ax.plot([gx, gx], [y0, y0 + h], color="white", lw=0.32, zorder=4)
    for gy in np.linspace(y0, y0 + h, 5):
        ax.plot([x0, x0 + w], [gy, gy], color="white", lw=0.32, zorder=4)
    ax.add_patch(Rectangle((x0, y0), w, h, fill=False, edgecolor="#334155", lw=0.55, zorder=5))


def _draw_gene_scatter(ax: plt.Axes, x0: float, y0: float, w: float, h: float,
                       positive: bool, xlabel: str, rng: np.random.Generator) -> None:
    # Draw mini Gene vs Reversal scatter-regression plot + bold green check or red X
    ax.plot([x0, x0, x0 + w], [y0 + h, y0, y0], color="#0F172A", lw=1.05, zorder=4)
    xs = np.linspace(0.10, 0.90, 16)
    if positive:
        ys = np.clip(0.12 + 0.80 * xs + rng.normal(0.0, 0.08, size=len(xs)), 0.08, 0.94)
        ax.plot([x0 + 0.06 * w, x0 + 0.94 * w], [y0 + 0.14 * h, y0 + 0.90 * h], color="#DC2626", lw=1.25, zorder=5)
    else:
        ys = np.clip(0.50 - 0.05 * xs + rng.normal(0.0, 0.07, size=len(xs)), 0.25, 0.72)
        ax.plot([x0 + 0.06 * w, x0 + 0.94 * w], [y0 + 0.52 * h, y0 + 0.46 * h], color="#DC2626", lw=1.25, zorder=5)
    ax.scatter(x0 + xs * w, y0 + ys * h, s=6.5, c="#94A3B8", edgecolors="none", zorder=4)
    ax.text(x0 + 0.5 * w, y0 - 0.08, xlabel, ha="center", va="top", fontsize=4.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(x0 - 0.07, y0 + 0.5 * h, "Reversal", ha="right", va="center", rotation=90, fontsize=4.0, color="#334155", zorder=5)
    # Bold checkmark or red X beside plot (exact Science DrugReflector style)
    sx, sy = x0 + w + 0.28, y0 + 0.52 * h
    if positive:
        ax.plot([sx - 0.14, sx - 0.02, sx + 0.18], [sy - 0.02, sy - 0.16, sy + 0.18],
                color="#16A34A", lw=2.5, solid_capstyle="round", solid_joinstyle="round", zorder=6)
    else:
        ax.plot([sx - 0.14, sx + 0.14], [sy - 0.15, sy + 0.15], color="#DC2626", lw=2.5, solid_capstyle="round", zorder=6)
        ax.plot([sx - 0.14, sx + 0.14], [sy + 0.15, sy - 0.15], color="#DC2626", lw=2.5, solid_capstyle="round", zorder=6)


def _block_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#1E293B", lw: float = 2.4, label: str = "") -> None:
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.2,head_width=3.0",
        linewidth=lw, color=color, zorder=3,
    ))
    if label:
        ax.text(0.5 * (x1 + x2), 0.5 * (y1 + y2) + 0.28, label, ha="center", va="bottom",
                fontsize=5.2, fontweight="bold", color=color, zorder=5)


def draw_panel_4a(ax: plt.Axes, cfg: dict) -> None:
    # Panel 4a: Vivid RenCure Signature-Reversal + Science-style Closed-Loop Active Signature Learning (ASL)
    rng = np.random.default_rng(2026)
    ax.set_xlim(-0.20, 16.35)
    ax.set_ylim(0.18, 6.90)
    ax.axis("off")

    y_top = 4.65
    y_bot = 1.65

    # ================= TOP TRACK: DISEASE SIGNATURE (S0) =================
    for k in range(3):
        _draw_person_icon(ax, 0.24 + k * 0.34, y_top + 0.42, "#C83E37", s=0.74)
    for k in range(2):
        _draw_person_icon(ax, 0.41 + k * 0.34, y_top - 0.30, "#C83E37", s=0.74)
    for k in range(3):
        _draw_person_icon(ax, 1.24 + k * 0.34, y_top + 0.42, "#475569", s=0.74)
    for k in range(2):
        _draw_person_icon(ax, 1.41 + k * 0.34, y_top - 0.30, "#475569", s=0.74)
    ax.text(1.01, y_top - 0.88, "Kidney cohorts\n(DKD · CKD · LN · FSGS)", ha="center", va="top",
            fontsize=5.1, fontweight="bold", color=cfg["c_text"], linespacing=1.18)

    _block_arrow(ax, 2.16, y_top, 2.66, y_top, color="#1E293B", lw=2.2)

    # Expression micro-heatmap
    expr_mat = rng.normal(0.0, 1.0, size=(7, 9))
    expr_mat[:3, :4] += 1.25; expr_mat[:3, 4:] -= 0.95
    expr_mat[3:, :4] -= 1.05; expr_mat[3:, 4:] += 1.15
    cmap_rwb = LinearSegmentedColormap.from_list("rwb_icon", ["#1D4ED8", "#93C5FD", "#FFFFFF", "#FCA5A5", "#B91C1C"])
    ax.imshow(expr_mat, cmap=cmap_rwb, vmin=-2.2, vmax=2.2, extent=[2.76, 4.26, y_top - 0.55, y_top + 0.55],
              aspect="auto", interpolation="nearest", zorder=3)
    for gx in np.linspace(2.76, 4.26, 10):
        ax.plot([gx, gx], [y_top - 0.55, y_top + 0.55], color="white", lw=0.45, zorder=4)
    for gy in np.linspace(y_top - 0.55, y_top + 0.55, 8):
        ax.plot([2.76, 4.26], [gy, gy], color="white", lw=0.45, zorder=4)
    ax.add_patch(Rectangle((2.76, y_top - 0.55), 1.50, 1.10, fill=False, edgecolor="#334155", lw=0.8, zorder=5))
    ax.text(2.67, y_top, "Genes", ha="right", va="center", rotation=90, fontsize=4.2, color="#475569")
    ax.text(3.51, y_top - 0.61, "Samples", ha="center", va="top", fontsize=4.2, color="#475569")
    ax.text(3.51, y_top - 0.91, "Expression Data", ha="center", va="top", fontsize=5.2, fontweight="bold", color=cfg["c_text"])

    _block_arrow(ax, 4.36, y_top, 4.86, y_top, color="#1E293B", lw=2.2, label="DEG")

    # Micro-Volcano plot
    vx0, vx1, vy0, vy1 = 4.98, 6.42, y_top - 0.53, y_top + 0.56
    ax.plot([vx0, vx0, vx1], [vy1, vy0, vy0], color="#334155", lw=0.75, zorder=4)
    n_pts = 90
    fc = rng.normal(0.0, 0.24, size=n_pts)
    pv = np.clip(np.abs(fc) * 2.1 + rng.exponential(0.14, size=n_pts), 0.02, 1.0)
    up = (fc > 0.19) & (pv > 0.38)
    dn = (fc < -0.19) & (pv > 0.38)
    neu = ~(up | dn)
    px_map = lambda v: 0.5 * (vx0 + vx1) + np.clip(v, -0.62, 0.62) * 1.03
    py_map = lambda v: vy0 + 0.04 + np.clip(v, 0.0, 0.98) * 1.00
    ax.scatter(px_map(fc[neu]), py_map(pv[neu]), s=4.8, c="#94A3B8", edgecolors="none", zorder=3)
    ax.scatter(px_map(fc[dn]), py_map(pv[dn]), s=6.2, c="#2563EB", edgecolors="none", zorder=4)
    ax.scatter(px_map(fc[up]), py_map(pv[up]), s=6.2, c="#DC2626", edgecolors="none", zorder=4)
    ax.text(0.5 * (vx0 + vx1), vy0 - 0.06, "log₂FC", ha="center", va="top", fontsize=4.1, color="#475569")
    ax.text(vx0 - 0.06, 0.5 * (vy0 + vy1), "−log₁₀P", ha="right", va="center", rotation=90, fontsize=4.1, color="#475569")
    ax.text(0.5 * (vx0 + vx1), y_top - 0.91, "DEG & KPMP", ha="center", va="top", fontsize=5.2, fontweight="bold", color=cfg["c_text"])

    ax.add_patch(FancyArrowPatch(
        (6.50, y_top + 0.06), (7.52, 4.18),
        connectionstyle="arc3,rad=-0.26",
        arrowstyle="-|>,head_length=3.6,head_width=2.5",
        linewidth=1.2, color="#334155", zorder=3,
    ))

    # ================= BOTTOM TRACK: RENCURE VIRTUAL ATLAS =================
    _draw_ring_mol(ax, 0.41, y_bot + 0.30, "#0891B2", n_sides=6, r=0.23, tail=2, lw=1.15, double_bonds=True)
    _draw_ring_mol(ax, 1.05, y_bot - 0.18, "#059669", n_sides=5, r=0.21, tail=3, lw=1.15)
    _draw_pill_icon(ax, 1.46, y_bot + 0.28, scale=1.00)
    _draw_ring_mol(ax, 0.47, y_bot - 0.30, "#4E79A7", n_sides=6, r=0.17, tail=1, lw=1.05)
    ax.text(1.01, y_bot - 0.88, "Clinical drug library\n(N = 6,611)", ha="center", va="top",
            fontsize=5.1, fontweight="bold", color=cfg["c_text"], linespacing=1.18)

    _block_arrow(ax, 2.16, y_bot, 2.66, y_bot, color="#1E293B", lw=2.2)

    _draw_kidney_icon(ax, 2.96, y_bot + 0.02, color="#C83E37", scale=0.90)
    ax.text(3.30, y_bot + 0.03, "RenCure", ha="left", va="center", fontsize=8.0, fontweight="bold", color="#C83E37", zorder=5)
    ax.text(3.51, y_bot - 0.88, "RenCure predicted\n(2,689 kidney genes)", ha="center", va="top",
            fontsize=5.1, fontweight="bold", color=cfg["c_text"], linespacing=1.18)

    _block_arrow(ax, 4.42, y_bot, 4.86, y_bot, color="#1E293B", lw=2.2, label="ΔX")

    pert_mat = rng.normal(0.0, 1.0, size=(7, 9))
    cmap_gew = LinearSegmentedColormap.from_list("gew_icon", ["#ECFDF5", "#6EE7B7", "#0D9488", "#0F766E", "#134E4A"])
    ax.imshow(pert_mat, cmap=cmap_gew, vmin=-2.0, vmax=2.0, extent=[4.96, 6.44, y_bot - 0.55, y_bot + 0.55],
              aspect="auto", interpolation="nearest", zorder=3)
    for gx in np.linspace(4.96, 6.44, 10):
        ax.plot([gx, gx], [y_bot - 0.55, y_bot + 0.55], color="white", lw=0.45, zorder=4)
    for gy in np.linspace(y_bot - 0.55, y_bot + 0.55, 8):
        ax.plot([4.96, 6.44], [gy, gy], color="white", lw=0.45, zorder=4)
    ax.add_patch(Rectangle((4.96, y_bot - 0.55), 1.48, 1.10, fill=False, edgecolor="#334155", lw=0.8, zorder=5))
    ax.text(4.88, y_bot, "2,689 Genes", ha="right", va="center", rotation=90, fontsize=3.9, color="#475569")
    ax.text(5.70, y_bot - 0.61, "Drugs (KPMP)", ha="center", va="top", fontsize=4.1, color="#475569")
    ax.text(5.70, y_bot - 0.91, "Perturbed Profiles", ha="center", va="top", fontsize=5.2, fontweight="bold", color=cfg["c_text"])

    ax.add_patch(FancyArrowPatch(
        (6.50, y_bot - 0.10), (6.88, 1.80),
        connectionstyle="arc3,rad=0.22",
        arrowstyle="-|>,head_length=3.3,head_width=2.2",
        linewidth=1.15, color="#334155", zorder=2,
    ))

    # ================= MIDDLE: REVERSAL MATCHING (S0 / S_ref <-> Drugs) =================
    sig_dz = np.array([[1.9, 1.3, 0.2, -1.5, -1.9, 0.9, 1.8, -0.4, -1.7, 1.6, 1.2, -1.3, -1.8, 0.5, 1.5, -1.0]])
    ax.text(7.68, 4.05, "Disease signature", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=cfg["c_text"])
    ax.imshow(sig_dz, cmap=cmap_rwb, vmin=-2.0, vmax=2.0, extent=[6.78, 8.58, 3.72, 4.00],
              aspect="auto", interpolation="nearest", zorder=3)
    for gx in np.linspace(6.78, 8.58, 17):
        ax.plot([gx, gx], [3.72, 4.00], color="white", lw=0.35, zorder=4)
    ax.add_patch(Rectangle((6.78, 3.72), 1.80, 0.28, fill=False, edgecolor="#1E293B", lw=0.75, zorder=5))

    for xc_x in [7.24, 8.12]:
        ax.add_patch(FancyArrowPatch((xc_x - 0.23, 3.55), (xc_x + 0.23, 2.86),
                                     arrowstyle="<->,head_length=2.9,head_width=2.1", lw=1.2, color="#1E293B", zorder=4))
        ax.add_patch(FancyArrowPatch((xc_x + 0.23, 3.55), (xc_x - 0.23, 2.86),
                                     arrowstyle="<->,head_length=2.9,head_width=2.1", lw=1.2, color="#1E293B", zorder=4))

    for si, (sx0, sy0, lbl) in enumerate([
        (6.76, 2.40, "Drug₁"),
        (6.90, 2.08, "Drug₂"),
        (7.04, 1.76, "Drug₃"),
        (7.18, 1.36, "Drugₙ"),
    ]):
        sig_dr = rng.normal(0.0, 1.0, size=(1, 13))
        ax.imshow(sig_dr, cmap=cmap_gew, vmin=-1.8, vmax=1.8, extent=[sx0, sx0 + 1.36, sy0, sy0 + 0.24],
                  aspect="auto", interpolation="nearest", zorder=3 + si)
        for gx in np.linspace(sx0, sx0 + 1.36, 14):
            ax.plot([gx, gx], [sy0, sy0 + 0.24], color="white", lw=0.3, zorder=4 + si)
        ax.add_patch(Rectangle((sx0, sy0), 1.36, 0.24, fill=False, edgecolor="#1E293B", lw=0.6, zorder=5 + si))
        ax.text(sx0 + 1.41, sy0 + 0.12, lbl, ha="left", va="center", fontsize=4.4, color="#334155")
    ax.text(7.84, 1.67, "⋮", ha="center", va="center", fontsize=5.8, color="#475569")
    ax.text(7.68, 1.10, "Drug signatures", ha="center", va="top", fontsize=5.1, fontweight="bold", color=cfg["c_text"])

    _block_arrow(ax, 8.70, 3.16, 9.26, 3.16, color="#1E293B", lw=2.3, label="Z-RGES")
    ax.text(8.98, 2.86, "+ 5 Gates", ha="center", va="top", fontsize=4.5, color="#059669", fontweight="bold")

    # ================= RIGHT-MIDDLE: VERTICAL Z-RGES SPECTRUM =================
    cb_x0, cb_x1, cb_y0, cb_y1 = 9.44, 9.80, 0.62, 5.45
    grad = np.linspace(-1.0, 1.0, 256).reshape(-1, 1)
    cmap_spec = LinearSegmentedColormap.from_list("zrges_spec", ["#0B4F8A", "#60A5FA", "#FFFFFF", "#F87171", "#B2182B"])
    ax.imshow(grad, cmap=cmap_spec, vmin=-1.0, vmax=1.0, extent=[cb_x0, cb_x1, cb_y0, cb_y1],
              aspect="auto", origin="upper", zorder=3)
    ax.add_patch(Rectangle((cb_x0, cb_y0), cb_x1 - cb_x0, cb_y1 - cb_y0, fill=False, edgecolor="#334155", lw=0.75, zorder=4))

    tiers = [
        (5.16, "−Z", 6, "#059669", 2, True,  "Strong\nReversal"),
        (4.02, "",   5, "#0D9488", 1, False, "Weak\nReversal"),
        (3.04, "0",  5, "#64748B", 1, False, "Neutral"),
        (0.95, "+Z", 5, "#B91C1C", 3, False, "Adverse /\nMimic"),
    ]
    for ty, tk, ns, mcol, tl, dbl, lbl in tiers:
        ax.plot([cb_x0, cb_x1], [ty, ty], color="#0F172A", lw=0.8, zorder=5)
        if tk:
            ax.text(cb_x0 - 0.06, ty, tk, ha="right", va="center", fontsize=4.7, fontweight="bold", color="#334155")
        _draw_ring_mol(ax, 10.18, ty + 0.06, mcol, n_sides=ns, r=0.18, tail=tl, lw=1.1, double_bonds=dbl)
        ax.text(10.55, ty, lbl, ha="left", va="center", fontsize=4.65,
                fontweight="bold" if dbl else "normal",
                color="#065F46" if dbl else "#334155", linespacing=1.10)

    # ================= ENTIRE RIGHT SIDE: SCIENCE-STYLE CLOSED-LOOP ASL BOX =================
    # Clean deep-teal rounded frame matching Science DrugReflector Box 4 aesthetic
    arl_box = FancyBboxPatch((11.96, 0.50), 4.22, 5.82,
                             boxstyle="round,pad=0.05,rounding_size=0.22",
                             facecolor="#FFFFFF", edgecolor="#0F5257", lw=1.65, zorder=1)
    ax.add_patch(arl_box)
    ax.text(14.07, 6.20, "Closed-Loop Active Signature Learning (ASL)", ha="center", va="top",
            fontsize=5.35, fontweight="bold", color="#0F5257", zorder=4)

    # Entry arrow from Z-RGES -> Bottom of ASL box (Real Kidney Oracle: Hits vs Non-hits)
    ax.add_patch(FancyArrowPatch(
        (11.35, 1.45), (12.02, 1.45),
        arrowstyle="-|>,head_length=4.2,head_width=2.9",
        linewidth=2.0, color="#0F5257", zorder=5,
    ))
    ax.text(11.68, 1.66, "Query\n30 drugs", ha="center", va="bottom", fontsize=4.25, fontweight="bold", color="#0F5257", linespacing=1.06)

    # --- SECTION 1 (Bottom of ASL box): Hits vs Non-hits paired renal profiles + mini bar charts ---
    # Left half: Hits (2 mini heatmaps + 2 green bar charts)
    ax.text(13.02, 2.02, "Hits (n = 15)", ha="center", va="bottom", fontsize=4.6, fontweight="bold", color="#16A34A", zorder=5)
    _draw_mini_heatmap(ax, 12.22, 1.50, 0.80, 0.42, rng)
    _draw_mini_bars(ax, 13.12, 1.50, 0.62, 0.42, [0.85, 0.65, 0.95, 0.78], "#16A34A")
    _draw_mini_heatmap(ax, 12.22, 0.96, 0.80, 0.42, rng)
    _draw_mini_bars(ax, 13.12, 0.96, 0.62, 0.42, [0.92, 0.72, 0.88, 0.95], "#16A34A")

    # Right half: Non-hits (2 mini heatmaps + 2 gray bar charts)
    ax.text(15.10, 2.02, "Non-hits (n = 15)", ha="center", va="bottom", fontsize=4.6, fontweight="bold", color="#64748B", zorder=5)
    _draw_mini_heatmap(ax, 14.28, 1.50, 0.80, 0.42, rng)
    _draw_mini_bars(ax, 15.18, 1.50, 0.62, 0.42, [0.18, 0.25, 0.14, 0.20], "#94A3B8")
    _draw_mini_heatmap(ax, 14.28, 0.96, 0.80, 0.42, rng)
    _draw_mini_bars(ax, 15.18, 0.96, 0.62, 0.42, [0.22, 0.12, 0.20, 0.15], "#94A3B8")

    ax.text(14.07, 0.60, "Real human kidney perturbation oracle (N = 2,687)", ha="center", va="bottom",
            fontsize=4.35, color="#334155", zorder=5)

    # Upward arrow: Section 1 -> Section 2
    ax.add_patch(FancyArrowPatch(
        (14.07, 2.22), (14.07, 2.66),
        arrowstyle="-|>,head_length=3.6,head_width=2.5",
        linewidth=1.6, color="#0F5257", zorder=5,
    ))

    # --- SECTION 2 (Middle of ASL box): Gene A (steep slope + ✓) vs Gene B (flat slope + ✗) ---
    _draw_gene_scatter(ax, 12.42, 2.94, 1.15, 0.96, positive=True,  xlabel="Gene A", rng=rng)
    _draw_gene_scatter(ax, 14.48, 2.94, 1.15, 0.96, positive=False, xlabel="Gene B", rng=rng)

    # Upward arrow: Section 2 -> Section 3
    ax.add_patch(FancyArrowPatch(
        (14.07, 3.96), (14.07, 4.38),
        arrowstyle="-|>,head_length=3.6,head_width=2.5",
        linewidth=1.6, color="#0F5257", zorder=5,
    ))

    # --- SECTION 3 (Top of ASL box): Initial + Learned -> Refined signature (3 stacked strips) ---
    strip_x0, strip_x1 = 12.26, 15.88
    # 1. Initial signature (S0)
    s0_bar = np.array([[0.7, 0.4, -0.5, -0.8, 0.4, 0.6, -0.4, 0.3, -0.5, 0.6, -0.3, 0.5, 0.4, -0.6]])
    ax.text(strip_x0, 5.76, "Initial signature (S₀)", ha="left", va="bottom", fontsize=4.4, fontweight="bold", color="#334155", zorder=5)
    ax.imshow(s0_bar, cmap=cmap_rwb, vmin=-2.0, vmax=2.0, extent=[strip_x0, strip_x1, 5.52, 5.72],
              aspect="auto", interpolation="nearest", zorder=4)
    for gx in np.linspace(strip_x0, strip_x1, 15):
        ax.plot([gx, gx], [5.52, 5.72], color="white", lw=0.35, zorder=5)
    ax.add_patch(Rectangle((strip_x0, 5.52), strip_x1 - strip_x0, 0.20, fill=False, edgecolor="#64748B", lw=0.6, zorder=5))

    ax.text(14.07, 5.45, "+", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#0F5257", zorder=5)

    # 2. Learned signature (from Gene A ✓ / Gene B ✗)
    sl_bar = np.array([[1.4, 1.2, 0.0, -1.5, -0.1, 1.5, -1.3, 1.1, 0.0, 1.4, -0.1, 1.3, 0.0, -1.4]])
    ax.text(strip_x0, 5.21, "Learned signature (α · S_learned)", ha="left", va="bottom", fontsize=4.4, fontweight="bold", color="#0F5257", zorder=5)
    ax.imshow(sl_bar, cmap=cmap_rwb, vmin=-2.0, vmax=2.0, extent=[strip_x0, strip_x1, 5.00, 5.20],
              aspect="auto", interpolation="nearest", zorder=4)
    for gx in np.linspace(strip_x0, strip_x1, 15):
        ax.plot([gx, gx], [5.00, 5.20], color="white", lw=0.35, zorder=5)
    ax.add_patch(Rectangle((strip_x0, 5.00), strip_x1 - strip_x0, 0.20, fill=False, edgecolor="#0F5257", lw=0.65, zorder=5))

    # Downward arrow to Refined signature
    ax.annotate("", xy=(14.07, 4.74), xytext=(14.07, 4.98),
                arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.22", lw=1.35, color="#0F5257"), zorder=5)

    # 3. Refined signature (S_ref, 2,689 kidney genes)
    sr_bar = np.array([[2.0, 1.8, -0.2, -2.0, 0.1, 2.0, -1.8, 1.7, -0.2, 1.9, -0.1, 1.8, 0.1, -1.9]])
    ax.text(strip_x0, 4.66, "Refined signature (S_ref)", ha="left", va="bottom", fontsize=4.5, fontweight="bold", color="#B45309", zorder=5)
    ax.text(strip_x1, 4.66, "2,689 kidney genes", ha="right", va="bottom", fontsize=4.1, color="#475569", zorder=5)
    ax.imshow(sr_bar, cmap=cmap_rwb, vmin=-2.0, vmax=2.0, extent=[strip_x0, strip_x1, 4.42, 4.62],
              aspect="auto", interpolation="nearest", zorder=4)
    for gx in np.linspace(strip_x0, strip_x1, 15):
        ax.plot([gx, gx], [4.42, 4.62], color="white", lw=0.35, zorder=5)
    ax.add_patch(Rectangle((strip_x0, 4.42), strip_x1 - strip_x0, 0.20, fill=False, edgecolor="#B45309", lw=0.9, zorder=5))

    # --- CLOSING THE LOOP: Sweeping return arc from ASL Box back to Disease signature ---
    ax.add_patch(FancyArrowPatch(
        (11.96, 5.45), (7.68, 4.38),
        connectionstyle="arc3,rad=0.27",
        arrowstyle="-|>,head_length=4.8,head_width=3.2",
        linewidth=2.3, color="#0F5257", zorder=5,
    ))
    ax.text(9.78, 6.26, "Closed-Loop Update:  S₀ → S_ref  (Re-rank Library)",
            ha="center", va="center", fontsize=5.1, fontweight="bold", color="#0F5257",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDFA", edgecolor="#0F5257", lw=0.9), zorder=6)

    ax.set_title("RenCure Transcriptomic Signature-Reversal & Closed-Loop Active Learning Framework",
                 pad=6, fontsize=8.0, fontweight="bold")


render_single_panel(draw_panel_4a, "fig4a_arl_closed_loop_schematic", "a", figsize=(8.6, 3.45))
'''

# Panel 4b: reuse exact preserved v4.2 GSEA NES benchmark from orig.CELL_4B
CELL_4B_KEEP = orig.CELL_4B

# Panel 4c: Simulated Lab-in-the-Loop ASL Hit-Rate Curves (Clean 3-line FSGS showcase)
CELL_4C_NEW = r'''
def draw_panel_4c(ax: plt.Axes, cfg: dict) -> None:
    """Panel 4c: Simulated Closed-Loop ASL Top-K Hit-Rate Curve (FSGS Held-Out 20 Splits)."""
    df_c = pd.read_csv(cfg["tables_dir"] / "planA_arl_hitrate_curves.csv")
    df_s = pd.read_csv(cfg["tables_dir"] / "planA_arl_summary.csv").set_index("disease")

    dname = "FSGS"
    sub = df_c[df_c["disease"] == dname].sort_values("cutoff")
    x = sub["cutoff"].to_numpy()
    y_ref = sub["hr_ref_mean"].to_numpy() * 100.0
    sd_ref = sub["hr_ref_sd"].to_numpy() * 100.0
    y_orig = sub["hr_orig_mean"].to_numpy() * 100.0
    sd_orig = sub["hr_orig_sd"].to_numpy() * 100.0

    hr50_ref = df_s.loc[dname, "hr50_ref"] * 100.0
    hr50_orig = df_s.loc[dname, "hr50_orig"] * 100.0

    # Only 2 core curves (ASL Refined vs Static Original) + Random Baseline = ultra-clean
    ax.plot(x, y_ref, color="#C83E37", lw=2.1, label=f"ASL Refined (Top-50 = {hr50_ref:.1f}%)")
    ax.fill_between(x, y_ref - sd_ref, y_ref + sd_ref, color="#C83E37", alpha=0.14, lw=0)

    ax.plot(x, y_orig, color="#4E79A7", lw=1.65, ls="--", label=f"Static Original (Top-50 = {hr50_orig:.1f}%)")
    ax.fill_between(x, y_orig - sd_orig, y_orig + sd_orig, color="#4E79A7", alpha=0.10, lw=0)

    ax.axhline(10.0, color="#64748B", lw=1.0, ls=":", label="Random Baseline (10.0%)")

    # Crisp Top-50 highlight marker + gain annotation
    ax.scatter([50, 50], [hr50_ref, hr50_orig], s=26, color=["#C83E37", "#4E79A7"], edgecolor="white", lw=0.7, zorder=6)
    ax.annotate(
        f"+{hr50_ref - hr50_orig:.1f}% at Top-50",
        xy=(50, hr50_ref), xytext=(115, hr50_ref + 4.5),
        fontsize=5.6, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.7),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color="#C83E37", lw=1.0),
        zorder=7,
    )

    ax.set_xlim(10, 500)
    ax.set_ylim(0, 92)
    ax.set_xlabel("Top-K Rank Cutoff (Held-Out Real Human Kidney Perturbations)", fontsize=6.2)
    ax.set_ylabel("True 12k-Gene Reversal Hit-Rate (%)", fontsize=6.2)
    ax.set_title("Simulated Lab-in-the-Loop ASL Improves Top-K Hit-Rate (FSGS)", fontsize=7.0, fontweight="bold", pad=6)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=cfg["c_grid"], fontsize=5.5)
    ax.grid(color=cfg["c_grid"], linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


render_single_panel(draw_panel_4c, "fig4c_simulated_arl_hitrate_curves", "c", figsize=(5.0, 3.2))
'''

# Panel S4e: Paired Hit Rank Improvement Scatter (Original vs. ASL Refined, mirroring Science Fig. 4E)

# Panel S4f: Simulated ASL Gain Across All 4 Kidney Diseases (AP & AUROC vs. Scrambled Control)

# ==============================================================================
# FIGURE 5 PANELS (5a - 5f): Clinical Repurposing, Real-World Safety, Genetics & Stratification
# ==============================================================================

# 5a: reuse original 4c (Candidates vs SoC matrix), relabeled as draw_panel_5a & fig5a
CELL_5A = (
    orig.CELL_4C
    .replace("def draw_panel_4c", "def draw_panel_5a")
    .replace("render_single_panel(draw_panel_4c, \"fig4c_candidates_vs_soc_matrix\", \"c\"",
             "render_single_panel(draw_panel_5a, \"fig5a_candidates_vs_soc_matrix\", \"a\"")
)

# 5b: reuse original 4d (Mechanistic chain deconstruction), relabeled as draw_panel_5b & fig5c
CELL_5B = (
    orig.CELL_4D
    .replace("def draw_panel_4d", "def draw_panel_5b")
    .replace("render_single_panel(draw_panel_4d, \"fig4d_mechanistic_deconstruction\", \"d\"",
             "render_single_panel(draw_panel_5b, \"fig5c_mechanistic_deconstruction\", \"c\"")
)

# 5c: Patient-Level aPT / Tubular Injury Burden vs. Reversal Depth (Tier-1 vs Tier-2 Complementarity)
CELL_5C_NEW = r'''
def draw_panel_5c(ax: plt.Axes, cfg: dict) -> None:
    """Panel 5c: Patient Tubular Injury / aPT Burden vs. Individual Reversal Z-RGES (GSE142025 DN, n=27)."""
    df_sc = pd.read_csv(cfg["tables_dir"] / "planA_patient_burden_scatter.csv")
    df_cr = pd.read_csv(cfg["tables_dir"] / "planA_patient_burden_correlation.csv")

    sub_sc = df_sc[df_sc["cohort"] == "GSE142025_DN"]
    sub_cr = df_cr[df_cr["cohort"] == "GSE142025_DN"].set_index("drug")

    drug_styles = [
        ("semaxanib", "#C83E37", "o", "semaxanib (Tier-1)"),
        ("fedratinib", "#0891B2", "s", "fedratinib (Tier-1)"),
        ("tranilast", "#059669", "^", "tranilast (Tier-1)"),
        ("empagliflozin", "#64748B", "D", "empagliflozin (Tier-2 SoC)"),
    ]
    for d, col, mk, lbl in drug_styles:
        dsub = sub_sc[sub_sc["drug"] == d].sort_values("x_val")
        if len(dsub) == 0:
            continue
        rho = sub_cr.loc[d, "spearman_rho"]
        pv = sub_cr.loc[d, "p_value"]
        ax.scatter(dsub["x_val"], dsub["z_rges"], s=14, color=col, marker=mk, alpha=0.72, edgecolors="white", lw=0.3)
        # Linear trend line
        m, b = np.polyfit(dsub["x_val"], dsub["z_rges"], 1)
        xs = np.linspace(dsub["x_val"].min(), dsub["x_val"].max(), 50)
        p_str = f"p={pv:.1e}" if pv < 0.001 else f"p={pv:.3f}"
        ax.plot(xs, m * xs + b, color=col, lw=1.6, ls="--" if d == "empagliflozin" else "-",
                label=f"{lbl}: rho={rho:+.2f} ({p_str})")

    ax.axhline(-1.0, color="#334155", ls=":", lw=0.9, alpha=0.75)
    ax.text(0.98, 0.96, "Lower Z-RGES = Stronger Reversal\nTier-1 tracks aPT severity; complements Tier-2 SoC",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.2, color=cfg["c_text"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor=cfg["c_grid"], lw=0.7))

    ax.set_xlabel("Patient Tubular Injury / aPT Module Score (GSE142025, n=27)", fontsize=6.2)
    ax.set_ylabel("Individual Patient Reversal Score (Z-RGES)", fontsize=6.2)
    ax.set_title("Tier-1 Reversal Tracks aPT Burden & Complements Tier-2 SoC", fontsize=7.1, fontweight="bold", pad=6)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=cfg["c_grid"], fontsize=5.1)
    ax.grid(color=cfg["c_grid"], linestyle="--", linewidth=0.5, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


render_single_panel(draw_panel_5c, "fig5c_patient_apt_burden_complementarity", "c", figsize=(5.0, 3.2))
'''

# 5d: reuse original 4f (External patient responder subgroups), relabeled as draw_panel_5d & fig5f
CELL_5D = (
    orig.CELL_4F
    .replace("def draw_panel_4f", "def draw_panel_5d")
    .replace("render_single_panel(draw_panel_4f, \"fig4f_patient_responder_subgroups\", \"f\"",
             "render_single_panel(draw_panel_5d, \"fig5f_patient_responder_subgroups\", \"f\"")
)

# ==============================================================================
# SUPPLEMENTARY FIGURE S4 PANELS (S4a - S4d)
# ==============================================================================
CELL_S4A_KEEP = orig.CELL_S4A
CELL_S4B_KEEP = orig.CELL_S4B
CELL_S4C_KEEP = orig.CELL_S4C
CELL_S4D_FROM_4E = (
    orig.CELL_4E
    .replace("def draw_panel_4e", "def draw_panel_S4d")
    .replace("render_single_panel(draw_panel_4e, \"fig4e_safety_comparison\", \"e\"",
             "render_single_panel(draw_panel_S4d, \"figS4d_continuous_renal_stress_profile\", \"d\"")
)

# ==============================================================================
# SEPARATE COMPOSED A4 LAYOUTS (Each composite figure drawn & saved independently)
# ==============================================================================

CELL_COMPOSE_FIG4 = r'''
def compose_fig4_a4() -> None:
    """Compose Main Figure 4 alone (Top full-width schematic 4a + Bottom 1x2 grid 4b-4c)."""
    cfg = get_config()
    apply_pub_style(cfg)
    W = cfg["a4_width_in"]
    H = W * 0.80
    fig = plt.figure(figsize=(W, H))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.0, 1.0],
        height_ratios=[1.02, 1.0],
        left=0.085, right=0.985, top=0.950, bottom=0.080,
        wspace=0.28, hspace=0.36,
    )
    panels = [
        (gs[0, :], draw_panel_4a, "a", -0.055),
        (gs[1, 0], draw_panel_4b, "b", -0.12),
        (gs[1, 1], draw_panel_4c, "c", -0.12),
    ]
    for spec, fn, letter, lx in panels:
        ax = fig.add_subplot(spec)
        fn(ax, cfg)
        ax.text(lx, 1.08, letter, transform=ax.transAxes,
                fontsize=10.5, fontweight="bold", color=cfg["c_text"], va="top", ha="left")
    save_and_show(fig, cfg, "fig4_main_composed_A4", tight=False)


compose_fig4_a4()
'''

CELL_COMPOSE_FIG5 = r'''
def compose_fig5_a4() -> None:
    """Compose Main Figure 5 alone (2 x 2 A4 layout: 5a-5d)."""
    cfg = get_config()
    apply_pub_style(cfg)
    W = cfg["a4_width_in"]
    H = W * 0.96
    fig = plt.figure(figsize=(W, H))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.08, 1.02],
        height_ratios=[1.15, 1.0],
        left=0.105, right=0.975, top=0.935, bottom=0.065,
        wspace=0.38, hspace=0.36,
    )
    panels = [
        (gs[0, 0], draw_panel_5a, "a"),
        (gs[0, 1], draw_panel_5b, "b"),
        (gs[1, 0], draw_panel_5c, "c"),
        (gs[1, 1], draw_panel_5d, "d"),
    ]
    for spec, fn, letter in panels:
        ax = fig.add_subplot(spec)
        fn(ax, cfg)
        ax.text(-0.13, 1.08, letter, transform=ax.transAxes,
                fontsize=10.5, fontweight="bold", color=cfg["c_text"], va="top", ha="left")
    save_and_show(fig, cfg, "fig5_main_composed_A4", tight=False)


compose_fig5_a4()
'''

CELL_COMPOSE_FIGS4 = r'''
def compose_figS4_a4() -> None:
    """Compose Supplementary Figure S4 alone (2 x 2 A4 layout: S4a-S4d)."""
    cfg = get_config()
    apply_pub_style(cfg)
    W = cfg["a4_width_in"]
    H = W * 0.88
    fig = plt.figure(figsize=(W, H))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.085, right=0.98, top=0.945, bottom=0.075,
        wspace=0.28, hspace=0.38,
    )
    panels = [
        (gs[0, 0], draw_panel_S4a, "a"),
        (gs[0, 1], draw_panel_S4b, "b"),
        (gs[1, 0], draw_panel_S4c, "c"),
        (gs[1, 1], draw_panel_S4d, "d"),
    ]
    for spec, fn, letter in panels:
        ax = fig.add_subplot(spec)
        fn(ax, cfg)
        ax.text(-0.11, 1.08, letter, transform=ax.transAxes,
                fontsize=10.5, fontweight="bold", color=cfg["c_text"], va="top", ha="left")
    save_and_show(fig, cfg, "figS4_drug_repurposing_supp_A4", tight=False)


compose_figS4_a4()
'''

CELL_TABLES_NEW = r'''
cfg = get_config()
tdir = cfg["tables_dir"]
for title, fn in [
    ("Fig 4c — Simulated Closed-Loop ASL Summary (20 Held-Out Splits, N=2,687 Real Kidney Perturbations)", "planA_arl_summary.csv"),
        ("Fig 4b — Preserved v4.2 Benchmark (Raw Pure Z-RGES, 5,000 GSEA Perms, N=6,611)", "panel_4b_tier1_benchmark_metrics.csv"),
    ("Fig 5a — 12 Curated Repurposing Candidates vs. 6 Clinical SoC", "panel_4c_candidates_vs_soc_matrix.csv"),
    ("Fig 5c — Patient Tubular Injury / Fibrosis Burden vs. Reversal Correlation", "planA_patient_burden_correlation.csv"),
    ("Fig 5d — Zero-Leakage External Patient Responder Rates (GSE142025, GSE211785, GSE175759)", "panel_4f_patient_responder_subgroups.csv"),
]:
    df = pd.read_csv(tdir / fn)
    display(HTML(f"<h4>{title}</h4>"))
    display(HTML(df.to_html(index=False)))
'''

nb = {
    "cells": [
        md_cell(
            "# Figure 4, Figure 5 & Supplementary Figure S4: Strategy Optimization, Simulated Closed-Loop ASL & Clinical Drug Repurposing (`RenCure-v4.2` — Plan A)\n\n"
            "Structured strictly under **Plan A** for seamless narrative flow:\n"
            "- **Main Figure 4 (`4a–4c`) — Screening Strategy Optimization & Closed-Loop ASL**: `4a` Full-width vivid signature-reversal & closed-loop ASL schematic, `4b` GSEA NES benchmark (`Macro NES = +2.29`, 4/4 `#1`), `4c` simulated closed-loop ASL Top-K hit-rate curve (`N = 2,687` real kidney perturbations).\n"
            "- **Main Figure 5 (`5a–5d`) — Clinical Drug Repurposing, Mechanistic Deconstruction & Patient Stratification**: `5a` 12 candidates vs. 6 SoC across KPMP lineages & pathology axes, `5b` 3-layer mechanistic chain (`Target -> Pathway/TF -> Marker Drivers`), `5c` patient `aPT` injury burden vs. Tier-1/Tier-2 reversal complementarity, `5d` external patient responder subgroups across 3 cohorts.\n"
            "- **Supplementary Figure S4 (`S4a–S4d`)**: `S4a` Top-300 DEG coverage, `S4b` wet-lab 12k reversal AUROC, `S4c` Tier-1/Tier-2 scope boundary, `S4d` per-drug continuous renal stress profile.\n\n"
            "*Every individual sub-panel and every composite A4 figure (`fig4_main_composed_A4`, `fig5_main_composed_A4`, `figS4_drug_repurposing_supp_A4`) is rendered and saved independently.*"
        ),
        code_cell(CELL_SETUP),
        md_cell("# Part 1: Main Figure 4 Individual Panels (`4a`–`4c`)"),
        code_cell(CELL_4A_NEW),
        code_cell(CELL_4B_KEEP),
        code_cell(CELL_4C_NEW),
        md_cell("# Part 2: Main Figure 4 Composed A4 Layout (`fig4_main_composed_A4`)"),
        code_cell(CELL_COMPOSE_FIG4),
        md_cell("# Part 3: Main Figure 5 Individual Panels (`5a`–`5d`)"),
        code_cell(CELL_5A),
        code_cell(CELL_5B),
        code_cell(CELL_5C_NEW),
        code_cell(CELL_5D),
        md_cell("# Part 4: Main Figure 5 Composed A4 Layout (`fig5_main_composed_A4`)"),
        code_cell(CELL_COMPOSE_FIG5),
        md_cell("# Part 5: Supplementary Figure S4 Individual Panels (`S4a`–`S4d`)"),
        code_cell(CELL_S4A_KEEP),
        code_cell(CELL_S4B_KEEP),
        code_cell(CELL_S4C_KEEP),
        code_cell(CELL_S4D_FROM_4E),
        md_cell("# Part 6: Supplementary Figure S4 Composed A4 Layout (`figS4_drug_repurposing_supp_A4`)"),
        code_cell(CELL_COMPOSE_FIGS4),
        md_cell("# Part 7: Live Quantitative Summary Tables"),
        code_cell(CELL_TABLES_NEW),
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
