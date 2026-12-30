#!/usr/bin/env python3
"""Build publication-grade, zero-nesting fig6_virtual_screening.ipynb matching
fig4_fig5_drug_repurposing.ipynb PRNet pastel-scientific theme.

Strict layout invariant:
  - Every panel function has signature `draw_panel_*(ax: plt.Axes, cfg: dict) -> None`.
  - NO GridSpecFromSubplotSpec, NO twinx(), NO nested plt.subplots() inside any panel.
  - Every standalone panel enforces `assert len(fig.axes) <= (2 if has_cbar else 1)`.

Outputs (32 files total: 16 PNG @ 400 dpi + 16 PDF fonttype=42):
  - Main Figure 6 (6a-6f) + flat 3x2 A4 `fig6_main_composed_A4`
  - Supplementary Figure S6 (S6a-S6h) + flat 3+3+2 A4 `figS6_virtual_screening_supp_A4`
"""
from __future__ import annotations

import json
import pathlib

VS_DIR = pathlib.Path("/public/home/dongb/RenalPerturbNet/results/vitual_screening")
NB_PATH = VS_DIR / "fig6_virtual_screening.ipynb"


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip("\n").split("\n")]}


def code_cell(code: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in code.strip("\n").split("\n")]}


CELL_SETUP = r'''
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from IPython.display import display, HTML
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw
from scipy import stats


def get_config() -> dict:
    base_dir = Path("/public/home/dongb/RenalPerturbNet/results/vitual_screening")
    return {
        "base_dir": base_dir,
        "cache_dir": base_dir / "cache",
        "tables_dir": base_dir / "tables",
        "fig_dir": base_dir / "figures",
        "a4_width_in": 210.0 / 25.4,
        "dpi": 400,
        "inline_dpi": 220,
        # Exact PRNet / fig4_fig5 unified pastel-scientific palette
        "c_coral":    "#E06B65",
        "c_coral_dk": "#C95550",
        "c_apricot":  "#F0A45D",
        "c_peach":    "#E8855E",
        "c_sky":      "#6CA6DA",
        "c_sky_dk":   "#4E89C4",
        "c_lav":      "#9A8AC4",
        "c_sage":     "#67B37F",
        "c_sage_dk":  "#489866",
        "c_teal":     "#5EB5B2",
        "c_teal_dk":  "#3D7E76",
        "c_slate":    "#8D99A6",
        "c_text":     "#243240",
        "c_muted":    "#5B6B7C",
        "c_grid":     "#E8EEF3",
        "c_bg_soft":  "#F7FAFC",
        "c_lead_ok":  "#3D7E76",
        "cmap_div": LinearSegmentedColormap.from_list(
            "prnet_div", ["#5B9BD5", "#A6CBEB", "#FAFBFD", "#F4ABA2", "#DE645D"]
        ),
        "cmap_seq": LinearSegmentedColormap.from_list(
            "prnet_seq", ["#F7FAFC", "#FCEBD8", "#F5B885", "#EA836B", "#D95F59"]
        ),
        "cmap_mint": LinearSegmentedColormap.from_list(
            "prnet_mint", ["#F2F9F4", "#C8E8D2", "#88CCA0", "#55A676", "#357A54"]
        ),
        "cmap_act": LinearSegmentedColormap.from_list(
            "prnet_act", ["#6CA6DA", "#C7DDF0", "#F7FAFC", "#F4ABA2", "#D65E58"]
        ),
    }


def apply_pub_style(cfg: dict) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 6.2,
        "axes.titlesize": 6.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 5.8,
        "axes.labelcolor": cfg["c_text"],
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 5.0,
        "ytick.labelsize": 5.0,
        "xtick.color": cfg["c_text"],
        "ytick.color": cfg["c_text"],
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "legend.fontsize": 4.6,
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


def mol_to_rgba(smiles: str, size=(280, 140)) -> np.ndarray:
    """Render crisp transparent RDKit 2D structure image for inline embedding."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return np.ones((size[1], size[0], 4), dtype=np.uint8) * 255
    d2d = Draw.MolDraw2DCairo(size[0], size[1])
    opts = d2d.drawOptions()
    opts.bondLineWidth = 2.0
    opts.clearBackground = True
    opts.padding = 0.06
    d2d.DrawMolecule(mol)
    d2d.FinishDrawing()
    img = Image.open(io.BytesIO(d2d.GetDrawingText())).convert("RGBA")
    return np.asarray(img)


def p_to_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p <= 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def get_ax_size_in(ax: plt.Axes) -> tuple[float, float]:
    """Return physical (width_in, height_in) of an axes before drawing."""
    fig_w, fig_h = ax.figure.get_size_inches()
    pos = ax.get_position()
    return float(pos.width * fig_w), float(pos.height * fig_h)


def render_single_panel(
    draw_fn,
    stem: str,
    letter: str,
    figsize: tuple[float, float],
    has_cbar: bool = False,
    rect: tuple[float, float, float, float] = (0.16, 0.14, 0.94, 0.89),
) -> None:
    cfg = get_config()
    apply_pub_style(cfg)
    fig = plt.figure(figsize=figsize)
    l, b, r, t = rect
    ax = fig.add_axes([l, b, r - l, t - b])
    draw_fn(ax, cfg)
    max_axes = 2 if has_cbar else 1
    assert len(fig.axes) <= max_axes, (
        f"Panel {stem} violated zero-nesting invariant: expected <= {max_axes} axes, got {len(fig.axes)}"
    )
    fig.text(0.012, 0.980, letter, fontsize=10.5, fontweight="bold", color=cfg["c_text"], ha="left", va="top")
    save_and_show(fig, cfg, stem, tight=True)


cfg_check = get_config()
print("Tables ready:", sorted(p.name for p in cfg_check["tables_dir"].glob("*"))[:30])
'''

# ==============================================================================
# MAIN FIGURE 6 PANELS (6a-6f) — STRICT SINGLE-AXES, ZERO NESTING
# ==============================================================================

# ---------------- PANEL 6a: Top-5 Novel Leads 2D Structures + 2,689-Gene Barcodes (Single Axes) ----------------
CELL_6A = r'''
def draw_panel_6a(ax: plt.Axes, cfg: dict) -> None:
    bc = np.load(cfg["cache_dir"] / "vs_top_lead_barcodes.npz", allow_pickle=True)
    leads = pd.read_csv(cfg["tables_dir"] / "vs_top_diverse_leads.csv")
    cl_sc = pd.read_csv(cfg["cache_dir"] / "clinical_ref_scores.csv.gz")

    names = bc["lead_names"].astype(str).tolist()
    up_g = bc["up_genes"].astype(str).tolist()
    dn_g = bc["dn_genes"].astype(str).tolist()
    up_lm = bc["up_is_lm"].astype(bool)
    dn_lm = bc["dn_is_lm"].astype(bool)
    mat_up = bc["mat_up"].astype(np.float32)
    mat_dn = bc["mat_dn"].astype(np.float32)

    o_up = np.argsort(mat_up[:5].mean(axis=0))
    o_dn = np.argsort(-mat_dn[:5].mean(axis=0))
    n_show_g = min(90, len(o_up), len(o_dn))
    o_up = o_up[:n_show_g]
    o_dn = o_dn[:n_show_g]
    comb_mat = np.concatenate([mat_up[:, o_up], mat_dn[:, o_dn]], axis=1)
    comb_lm = np.concatenate([up_lm[o_up], dn_lm[o_dn]])
    comb_g = [up_g[i] for i in o_up] + [dn_g[i] for i in o_dn]

    n_rows, n_cols = comb_mat.shape
    x_left_min = -132.0

    # Single-axes heatmap positioned at x in [0, n_cols], y in [-0.5, n_rows - 0.5]
    im = ax.imshow(
        comb_mat, cmap=cfg["cmap_div"], vmin=-2.8, vmax=2.8,
        extent=[0, n_cols, n_rows - 0.5, -0.5],
        aspect="auto", interpolation="nearest", zorder=2,
    )
    # Heatmap frame and internal dividers (bounded to [0, n_cols] so they don't cross structures)
    ax.add_patch(Rectangle((0, -0.5), n_cols, n_rows, fill=False, edgecolor="#475569", lw=0.60, zorder=4))
    ax.plot([n_show_g, n_show_g], [-0.5, n_rows - 0.5], color=cfg["c_text"], lw=0.85, zorder=4)
    ax.plot([0, n_cols], [4.5, 4.5], color=cfg["c_text"], lw=0.72, ls="--", zorder=4)

    # [LM] vs [Ext] gene-tier strip below heatmap
    strip_y = n_rows - 0.42
    strip_h = 0.34
    for ci, is_l in enumerate(comb_lm):
        col = "#6CA6DA" if is_l else "#E06B65"
        ax.add_patch(Rectangle((ci, strip_y), 1.0, strip_h, facecolor=col, edgecolor="none", zorder=3, clip_on=False))

    # Top column-block headers in data space
    ax.text(n_show_g * 0.5, -0.66, "CKD-UP (↓ rev.)", ha="center", va="bottom",
            fontsize=4.2, fontweight="bold", color=cfg["c_sky_dk"])
    ax.text(n_show_g + n_show_g * 0.5, -0.66, "CKD-DOWN (↑ rest.)", ha="center", va="bottom",
            fontsize=4.2, fontweight="bold", color=cfg["c_coral_dk"])

    # Highlight key renal genes underneath strip
    key_renal = [
        "HAVCR1", "LCN2", "COL1A1", "COL3A1", "FN1", "CCL2", "SPP1", "TIMP1", "ACTA2",
        "CPT1A", "PPARGC1A", "HNF4A", "SLC22A6", "PPARA", "ALDOB", "PDK4", "NPHS1",
    ]
    marked = []
    for g in key_renal:
        if g in comb_g:
            ci = comb_g.index(g)
            tag = "[LM]" if comb_lm[ci] else "[Ext]"
            marked.append((ci, f"{g} {tag}"))
    marked.sort()
    chosen_m = []
    for ci, lbl in marked:
        if all(abs(ci - p[0]) >= 28 for p in chosen_m):
            chosen_m.append((ci, lbl))
    for ci, lbl in chosen_m[:6]:
        cx = ci + 0.5
        ax.plot([cx, cx], [strip_y + strip_h, n_rows + 0.14], color=cfg["c_text"], lw=0.42, clip_on=False)
        ax.text(cx, n_rows + 0.20, lbl, rotation=28, ha="right", va="top", fontsize=3.35,
                color=cfg["c_coral_dk"] if "[Ext]" in lbl else cfg["c_sky_dk"], fontweight="bold", clip_on=False)

    # Dynamic pixel-accurate zoom for RDKit 2D structures in left data space (x in [-132, -4])
    ax_w_in, ax_h_in = get_ax_size_in(ax)
    eff_w_pt = ax_w_in * 0.90 * 72.0  # reserve ~10% for colorbar
    ax_h_pt = ax_h_in * 72.0
    row_h_pt = ax_h_pt / (n_rows + 1.55)
    mol_w_px, mol_h_px = 280, 128
    # Structure occupies x in [-130, -76] -> width ~54 / 312 = 17.3% of axes width
    mol_zoom = min((0.88 * row_h_pt) / mol_h_px, (0.172 * eff_w_pt) / mol_w_px)

    for ri, nm in enumerate(names):
        if ri < 5:
            lr = leads.iloc[ri]
            img = mol_to_rgba(lr["canonical_smiles"], size=(mol_w_px, mol_h_px))
            oi = OffsetImage(img, zoom=mol_zoom)
            ab = AnnotationBbox(oi, (-103.5, ri), frameon=False, pad=0.0, zorder=5)
            ax.add_artist(ab)
            ax.text(-72.0, ri - 0.19, f"{nm}", ha="left", va="center",
                    fontsize=3.85, fontweight="bold", color=cfg["c_coral_dk"])
            ax.text(-72.0, ri + 0.20,
                    f"Z={lr['zrges_CKD_Fibrosis_ens']:.2f}±{lr['zrges_CKD_Fibrosis_ssd']:.2f}\n"
                    f"Tan={lr['max_tan_lincs_clin']:.2f}·QED={lr['qed']:.2f}",
                    ha="left", va="center", fontsize=3.0, color=cfg["c_muted"], linespacing=1.08)
        else:
            cr = cl_sc[cl_sc["name_lower"].str.lower() == nm.lower()]
            zv = float(cr["zrges_CKD_Fibrosis_ens"].iloc[0]) if len(cr) else np.nan
            ax.text(-5.5, ri, f"{nm} (Clin.)\nZ = {zv:.2f}", ha="right", va="center",
                    fontsize=3.75, fontweight="bold" if nm == "fedratinib" else "normal",
                    color=cfg["c_sky_dk"] if nm != "empagliflozin" else cfg["c_slate"], linespacing=1.08)

    ax.set_xlim(x_left_min, n_cols)
    ax.set_ylim(n_rows + 0.12, -1.05)
    ax.axis("off")

    p_lm = mpatches.Patch(color="#6CA6DA", label="L1000 [LM]")
    p_ex = mpatches.Patch(color="#E06B65", label="RenCure [Ext]")
    ax.legend(handles=[p_lm, p_ex], loc="lower center", bbox_to_anchor=(0.71, -0.175),
              ncol=2, fontsize=3.75, frameon=False, handlelength=1.1, columnspacing=0.9)

    cb = ax.figure.colorbar(im, ax=ax, fraction=0.030, pad=0.018, aspect=26)
    cb.set_label("Pred. ΔZ", fontsize=4.4)
    cb.ax.tick_params(labelsize=3.9)
    ax.set_title("Top-5 Novel Leads & 2,689-Gene Barcodes", fontsize=6.5, fontweight="bold", pad=5)


render_single_panel(
    draw_panel_6a, "fig6a_top_leads_barcodes", "a",
    figsize=(4.15, 2.65), has_cbar=True, rect=(0.04, 0.18, 0.90, 0.88),
)
'''

# ---------------- PANEL 6b: RenLead Analog Ladder (Single Axes) ----------------
CELL_6B = r'''
def draw_panel_6b(ax: plt.Axes, cfg: dict) -> None:
    lead_name_map = {"S1": "RenLead-1", "S2": "RenLead-2", "S3": "RenLead-3", "S4": "RenLead-4"}
    df_l = pd.read_csv(cfg["tables_dir"] / "vs_lead_opt_ladder.csv")
    best_sid = "S1"
    best_jump = -1e9
    for sid, sub_g in df_l.groupby("series_id"):
        if len(sub_g) >= 4:
            j = float(sub_g["zrges_CKD"].iloc[0] - sub_g["zrges_CKD"].iloc[-1])
            if j > best_jump:
                best_jump = j
                best_sid = sid
    sub = df_l[df_l["series_id"] == best_sid].sort_values("step").reset_index(drop=True)
    lead_name = lead_name_map.get(best_sid, best_sid)
    n_st = len(sub)
    disp_labels = [
        lead_name if i == n_st - 1 else f"Analog-{chr(ord('a') + i)}"
        for i in range(n_st)
    ]
    xs = np.arange(n_st, dtype=float)
    neg_z = -sub["zrges_CKD"].to_numpy(dtype=float)
    rr = sub["mean_adv_rr"].to_numpy(dtype=float)

    # Lower band (y in [-8.4, 11.2]): reversal bars + blue RR % pill badges
    ax.axhline(0.0, color=cfg["c_text"], lw=0.65, zorder=2)
    bars = ax.bar(xs, neg_z, width=0.50, color=cfg["c_coral"], edgecolor="white", lw=0.55,
                  label="−Z-RGES (CKD)", zorder=3)
    for x, b, v, rv in zip(xs, bars, neg_z, rr):
        if v >= 0:
            ax.text(x, v + 0.35, f"{v:+.2f}", ha="center", va="bottom",
                    fontsize=3.9, fontweight="bold", color=cfg["c_coral_dk"])
            badge_y = v + 2.15
        else:
            ax.text(x, v - 0.38, f"{v:+.2f}", ha="center", va="top",
                    fontsize=3.9, fontweight="bold", color=cfg["c_coral_dk"])
            badge_y = 1.45
        ax.text(
            x, badge_y, f"RR {rv:.0f}%", ha="center", va="center",
            fontsize=3.55, fontweight="bold", color=cfg["c_sky_dk"],
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#EDF5FC", edgecolor=cfg["c_sky"], lw=0.55),
            zorder=5,
        )

    # Subtle separator between bar band and RDKit structure-card band
    ax.axhline(11.35, color=cfg["c_grid"], ls="--", lw=0.75, zorder=1)

    # Upper band (y in [12.1, 23.6]): 4 RDKit 2D analog cards + arrows
    ax_w_in, ax_h_in = get_ax_size_in(ax)
    ax_w_pt = ax_w_in * 72.0
    ax_h_pt = ax_h_in * 72.0
    mol_w_px, mol_h_px = 280, 175
    card_slot_w_pt = ax_w_pt / (n_st + 0.20)
    card_band_h_pt = ax_h_pt * (11.5 / 32.8)
    mol_zoom = min((0.50 * card_band_h_pt) / mol_h_px, (0.76 * card_slot_w_pt) / mol_w_px)

    for i, r in sub.iterrows():
        is_lead = (i == n_st - 1)
        img = mol_to_rgba(r["canonical_smiles"], size=(mol_w_px, mol_h_px))
        ab = AnnotationBbox(
            OffsetImage(img, zoom=mol_zoom), (i, 17.55), frameon=True,
            bboxprops=dict(
                edgecolor=cfg["c_coral_dk"] if is_lead else "#CBD5E1",
                facecolor="white",
                lw=0.95 if is_lead else 0.60,
                boxstyle="round,pad=0.12",
            ),
            zorder=5,
        )
        ax.add_artist(ab)
        ax.text(i, 22.9, f"{disp_labels[i]} (Tan={r['tan_to_lead']:.2f})",
                ha="center", va="top", fontsize=3.55,
                fontweight="bold" if is_lead else "normal",
                color=cfg["c_coral_dk"] if is_lead else cfg["c_text"])
        ax.text(i, 12.15, f"{r['zinc_id']}\nQED={r['qed']:.2f}·SA={r['sa_score']:.1f}",
                ha="center", va="bottom", fontsize=3.25, color=cfg["c_muted"], linespacing=1.06)
        if i < n_st - 1:
            ax.annotate("", xy=(i + 0.60, 17.55), xytext=(i + 0.40, 17.55),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.14",
                                        color=cfg["c_coral_dk"], lw=1.0), zorder=6)

    ax.set_xlim(-0.52, n_st - 0.48)
    ax.set_ylim(-8.5, 24.1)
    ax.set_xticks(xs)
    ax.set_xticklabels(disp_labels, fontsize=4.6, fontweight="bold")
    ax.set_yticks([-6, -3, 0, 3, 6])
    ax.spines["left"].set_bounds(-8.0, 8.5)
    ax.set_ylabel("−Z-RGES (CKD)", fontsize=5.2, loc="bottom", labelpad=3)
    ax.yaxis.set_label_coords(-0.11, 0.27)
    ax.grid(axis="y", color=cfg["c_grid"], ls="--", lw=0.42, alpha=0.65)
    ax.set_axisbelow(True)
    ax.set_title(f"{lead_name} Analog Ladder (ZINC20)", fontsize=6.5, fontweight="bold", pad=5)


render_single_panel(
    draw_panel_6b, "fig6b_lead_optimization_ladder", "b",
    figsize=(3.85, 2.70), has_cbar=False, rect=(0.14, 0.12, 0.96, 0.89),
)
'''

# ---------------- PANEL 6c: Cross-Scaffold Transcriptome Space UMAP ----------------
CELL_6C = r'''
def draw_panel_6c(ax: plt.Axes, cfg: dict) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "vs_convergence_umap.csv")

    vmin = float(np.percentile(df["neg_zrges_ckd"], 5))
    vmax = float(np.percentile(df["neg_zrges_ckd"], 98))
    norm = Normalize(vmin=vmin, vmax=vmax)

    lead_name_map = {"S1": "RenLead-1", "S2": "RenLead-2", "S3": "RenLead-3", "S4": "RenLead-4"}
    for sid, mk in [("S1", "o"), ("S2", "s"), ("S3", "^"), ("S4", "D")]:
        sub = df[df["series_id"] == sid]
        if len(sub) == 0:
            continue
        ax.scatter(sub["umap_1"], sub["umap_2"], s=24, marker=mk,
                   c=sub["neg_zrges_ckd"], cmap=cfg["cmap_act"], norm=norm,
                   edgecolors=cfg["c_text"], linewidths=0.40, alpha=0.92,
                   label=lead_name_map[sid], zorder=4)
        ld = sub[sub["is_lead"]]
        if len(ld):
            ax.scatter(ld["umap_1"], ld["umap_2"], s=68, marker=mk, facecolors="none",
                       edgecolors=cfg["c_coral_dk"], linewidths=1.25, zorder=6)

    cr = df[df["series_id"] == "Clin_Ref"]
    sc = ax.scatter(cr["umap_1"], cr["umap_2"], s=52, marker="*",
                    c=cr["neg_zrges_ckd"], cmap=cfg["cmap_act"], norm=norm,
                    edgecolors="#111827", linewidths=0.50, zorder=5, label="Clinical ref.")

    off_map = {
        "tranilast":     (-1.45,  0.58),
        "vorinostat":    ( 0.28,  0.65),
        "baricitinib":   (-1.90, -0.10),
        "losartan":      ( 0.25, -0.35),
        "fedratinib":    ( 0.25,  0.42),
        "nintedanib":    ( 0.30, -0.05),
        "semaxanib":     (-1.25, -0.82),
        "empagliflozin": (-0.65, -0.60),
    }
    for _, r in cr.iterrows():
        nm = str(r["label"])
        dx, dy = off_map.get(nm, (0.2, 0.2))
        ax.annotate(
            nm, xy=(r["umap_1"], r["umap_2"]),
            xytext=(r["umap_1"] + dx, r["umap_2"] + dy),
            fontsize=3.75, color=cfg["c_text"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.07", facecolor="white", edgecolor="none", alpha=0.75),
            arrowprops=dict(arrowstyle="-", color="#475569", lw=0.38, alpha=0.7), zorder=7,
        )

    ax.set_xlim(-0.9, 9.8)
    ax.set_ylim(6.0, 13.5)
    cb = ax.figure.colorbar(sc, ax=ax, fraction=0.042, pad=0.022, aspect=24)
    cb.set_label("CKD Reversal (−Z-RGES)", fontsize=4.5)
    cb.ax.tick_params(labelsize=4.1)

    ax.set_xlabel("UMAP_1", fontsize=5.3)
    ax.set_ylabel("UMAP_2", fontsize=5.3)
    ax.set_title("Scaffold-Diverse Transcriptome Space", fontsize=6.5, fontweight="bold", pad=5)
    ax.legend(loc="lower left", fontsize=3.65, ncol=2, frameon=True, facecolor="white", edgecolor=cfg["c_grid"], handletextpad=0.22, columnspacing=0.55)
    ax.grid(color=cfg["c_grid"], ls="--", lw=0.4, alpha=0.55)


render_single_panel(
    draw_panel_6c, "fig6c_cross_scaffold_umap", "c",
    figsize=(3.85, 2.55), has_cbar=True, rect=(0.14, 0.16, 0.89, 0.88),
)
'''

# ---------------- PANEL 6d: Driver Gene Shifts (Weak -> Strong Analogs) ----------------
CELL_6D = r'''
def draw_panel_6d(ax: plt.Axes, cfg: dict) -> None:
    df_drv = pd.read_csv(cfg["tables_dir"] / "vs_sgar_drivers_meta.csv")
    # Match Fig. 6e row order top-to-bottom (SYTL3 top -> COL3A1 bottom)
    plot_df = df_drv.iloc[::-1].reset_index(drop=True)
    n_g = len(plot_df)
    ys = np.arange(n_g, dtype=float)

    ax.axvline(0.0, color=cfg["c_slate"], ls="--", lw=0.80, zorder=1)

    for y, r in plot_df.iterrows():
        v_lo = float(r["dz_low_act"])
        v_hi = float(r["dz_high_act"])
        shift = float(r["dz_shift_hi_minus_lo"])
        rho = float(r["meta_within_rho"])
        is_up = (v_hi >= v_lo)
        arr_col = cfg["c_sage_dk"] if is_up else cfg["c_coral_dk"]

        # Directional arrow from Weak analogs (blue) -> Strong analogs (red/green)
        ax.annotate(
            "", xy=(v_hi, y), xytext=(v_lo, y),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.34,head_width=0.20",
                color=arr_col, lw=1.55, shrinkA=3.4, shrinkB=3.8,
            ),
            zorder=3,
        )
        # Weak vs. Strong mean predicted ΔZ dots
        ax.scatter(
            v_lo, y, s=36, color=cfg["c_sky_dk"], edgecolors="white",
            linewidths=0.55, zorder=4, label="Weak analogs (n=30)" if y == 0 else None,
        )
        ax.scatter(
            v_hi, y, s=42, color=cfg["c_coral_dk"], edgecolors="white",
            linewidths=0.55, zorder=5, label="Strong analogs (n=30)" if y == 0 else None,
        )
        # Clean right-aligned summary column: ΔZ shift & within-series ρ
        ax.text(
            0.355, y, f"Δ={shift:+.2f}  (ρ={rho:+.2f})",
            va="center", ha="left", fontsize=3.75, fontweight="bold",
            color=arr_col,
        )

    ax.text(
        0.355, n_g - 0.35, "Strong−Weak (ρ)",
        va="bottom", ha="left", fontsize=3.65, fontweight="bold", color=cfg["c_muted"],
    )
    ax.set_yticks(ys)
    ax.set_yticklabels(plot_df["gene"].tolist(), fontsize=4.85, fontweight="bold")
    ax.set_xlim(-0.48, 0.72)
    ax.set_ylim(-1.10, n_g - 0.05)
    ax.set_xticks([-0.4, -0.2, 0.0, 0.2])
    ax.spines["left"].set_bounds(-0.55, n_g - 0.45)
    ax.set_xlabel("Predicted Gene Change (ΔZ:  ← down  |  up →)", fontsize=5.0)
    ax.set_title("Genes Shifting with Drug Activity", fontsize=6.5, fontweight="bold", pad=5)
    ax.grid(axis="x", color=cfg["c_grid"], ls="--", lw=0.42, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.45, 0.015), ncol=2,
        fontsize=3.9, frameon=True, facecolor="white", edgecolor=cfg["c_grid"],
        handletextpad=0.30, columnspacing=0.90,
    )


render_single_panel(
    draw_panel_6d, "fig6d_renal_sgar_drivers", "d",
    figsize=(3.95, 2.55), has_cbar=False, rect=(0.17, 0.16, 0.96, 0.88),
)
'''

# ---------------- PANEL 6e: Human Kidney Biopsy Validation (3 Cohorts) ----------------
CELL_6E = r'''
def draw_panel_6e(ax: plt.Axes, cfg: dict) -> None:
    df_c = pd.read_csv(cfg["tables_dir"] / "vs_sgar_clinical_assoc.csv")
    genes_ord = df_c[df_c["gene"] != "SGAR_Composite"]["gene"].unique().tolist() + ["SGAR_Composite"]
    cohorts = ["GSE142025", "GSE211785", "GSE175759"]
    mat_c = np.zeros((len(genes_ord), 3), dtype=float)
    raw_v = np.zeros((len(genes_ord), 3), dtype=float)
    pmat = np.ones((len(genes_ord), 3), dtype=float)
    for gi, g in enumerate(genes_ord):
        for ci, co in enumerate(cohorts):
            h = df_c[(df_c["gene"] == g) & (df_c["cohort"] == co)]
            if len(h):
                hr = h.iloc[0]
                rv = float(hr["stat"])
                raw_v[gi, ci] = rv
                if co == "GSE175759":
                    mat_c[gi, ci] = -rv
                elif co == "GSE142025":
                    mat_c[gi, ci] = np.clip(rv / 1.8, -1.0, 1.0)
                else:
                    mat_c[gi, ci] = rv
                pmat[gi, ci] = float(hr["p_val"])

    im = ax.imshow(mat_c, cmap=cfg["cmap_div"], vmin=-0.85, vmax=0.85, aspect="auto")
    for gi in range(len(genes_ord)):
        for ci in range(3):
            st_s = p_to_stars(pmat[gi, ci])
            ax.text(
                ci, gi, f"{raw_v[gi, ci]:+.2f}{st_s}", ha="center", va="center",
                fontsize=4.2, fontweight="bold" if st_s else "normal",
                color="white" if abs(mat_c[gi, ci]) > 0.56 else cfg["c_text"],
            )
    ax.axhline(len(genes_ord) - 1.5, color=cfg["c_text"], lw=0.85, ls="--")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["GSE142025\n(ΔZ Adv−Early)", "GSE211785\n(ρ Fibrosis%)", "GSE175759\n(ρ eGFR)"], fontsize=4.35)
    ax.set_yticks(np.arange(len(genes_ord)))
    ax.set_yticklabels(["SGAR Comp." if g == "SGAR_Composite" else g for g in genes_ord], fontsize=4.65)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.044, pad=0.025, aspect=24)
    cb.set_label("Pathog. Dir.", fontsize=4.35, labelpad=2.0)
    cb.ax.tick_params(labelsize=4.0)
    ax.set_title("Human Biopsy Validation (3 Cohorts)", fontsize=6.5, fontweight="bold", pad=5)


render_single_panel(
    draw_panel_6e, "fig6e_human_biopsy_validation", "e",
    figsize=(3.85, 2.55), has_cbar=True, rect=(0.24, 0.17, 0.89, 0.88),
)
'''

# ---------------- PANEL 6f: KPMP scRNA-seq Dotplot + Spatial Niche Summary ----------------
CELL_6F = r'''
def draw_panel_6f(ax: plt.Axes, cfg: dict) -> None:
    df_kp = pd.read_csv(cfg["tables_dir"] / "vs_sgar_kpmp_celltypes.csv")
    df_sp = pd.read_csv(cfg["tables_dir"] / "vs_sgar_spatial_niche.csv").set_index("gene")
    df_se = pd.read_csv(cfg["tables_dir"] / "vs_sgar_spatial_enrichment.csv").set_index("niche")

    kp_all = df_kp[df_kp["condition"] == "All"].copy()
    lins = ["Healthy PT", "aPT (Injured PT)", "FIB / MYOF", "Podocyte", "MC / VSMC", "GEnC", "TAL", "DCT / CD", "Immune"]
    lins = [l for l in lins if l in kp_all["lineage"].unique()]
    genes = kp_all["gene"].unique().tolist()

    zmap = {}
    for g in genes:
        sub = kp_all[kp_all["gene"] == g]
        mu, sd = sub["mean_expr"].mean(), max(sub["mean_expr"].std(), 1e-6)
        for _, r in sub.iterrows():
            zmap[(g, r["lineage"])] = ((r["mean_expr"] - mu) / sd, r["pct_expr"])

    for gi, g in enumerate(genes):
        for li, ln in enumerate(lins):
            zv, pct = zmap.get((g, ln), (0.0, 0.0))
            ax.scatter(
                li, gi, s=6.0 + 1.35 * pct, c=[zv], cmap=cfg["cmap_seq"],
                vmin=-1.0, vmax=2.2, edgecolors=cfg["c_text"], linewidths=0.25, zorder=3,
            )

    # Dummy ScalarMappable for crisp colorbar matching scatter vmin/vmax
    sm = plt.cm.ScalarMappable(cmap=cfg["cmap_seq"], norm=Normalize(vmin=-1.0, vmax=2.2))
    sm.set_array([])
    cb = ax.figure.colorbar(sm, ax=ax, fraction=0.042, pad=0.022, aspect=24)
    cb.set_label("Mean Expr. (row-Z)", fontsize=4.4)
    cb.ax.tick_params(labelsize=4.0)

    ylabels = []
    for g in genes:
        if g in df_sp.index:
            mi = df_sp.loc[g, "morans_I"]
            ni = str(df_sp.loc[g, "niches"]).replace("Pan-cortical", "Pan")
            ylabels.append(f"{g} ({ni}, I={mi:.2f})" if np.isfinite(mi) else g)
        else:
            ylabels.append(g)

    ax.set_xticks(np.arange(len(lins)))
    ax.set_xticklabels(
        ["hPT" if l == "Healthy PT" else ("aPT" if "aPT" in l else ("FIB/MYOF" if "FIB" in l else l)) for l in lins],
        rotation=35, ha="right", fontsize=4.35,
    )
    ax.set_yticks(np.arange(len(genes)))
    ax.set_yticklabels(ylabels, fontsize=4.15)
    ax.set_xlim(-0.6, len(lins) - 0.4)
    ax.set_ylim(-0.6, len(genes) - 0.4)
    ax.grid(color=cfg["c_grid"], ls="-", lw=0.35, alpha=0.6)
    ax.set_axisbelow(True)

    fme_or = float(df_se.loc["FME", "odds_ratio"]) if "FME" in df_se.index else np.nan
    fme_st = p_to_stars(float(df_se.loc["FME", "fisher_p"])) if "FME" in df_se.index else ""
    ime_or = float(df_se.loc["IME", "odds_ratio"]) if "IME" in df_se.index else np.nan
    ime_st = p_to_stars(float(df_se.loc["IME", "fisher_p"])) if "IME" in df_se.index else ""
    ax.set_title("KPMP scRNA-seq & Spatial Niche", fontsize=6.5, fontweight="bold", pad=11)
    ax.text(
        0.5, 1.02,
        f"Top-150 SGAR Spatial Enrichment: FME OR={fme_or:.2f}{fme_st}, IME OR={ime_or:.2f}{ime_st}",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=3.85, fontweight="bold", color=cfg["c_coral_dk"],
    )


render_single_panel(
    draw_panel_6f, "fig6f_kpmp_scrna_spatial", "f",
    figsize=(4.10, 2.60), has_cbar=True, rect=(0.28, 0.21, 0.89, 0.84),
)
'''

# ==============================================================================
# SUPPLEMENTARY FIGURE S6 PANELS (S6a-S6h) — STRICT SINGLE-AXES, ZERO NESTING
# ==============================================================================

# ---------------- PANEL S6a: Dose-Response Trajectories ----------------
CELL_S6A = r'''
def draw_panel_S6a(ax: plt.Axes, cfg: dict) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "vs_dose_response.csv")
    style = {
        "RenLead-1":  (cfg["c_coral_dk"], "-",  "o"),
        "RenLead-2":  (cfg["c_sky_dk"],   "-",  "s"),
        "RenLead-3":  (cfg["c_sage_dk"],  "-",  "^"),
        "RenLead-4":  (cfg["c_lav"],      "-",  "D"),
        "fedratinib": ("#3B4A59",         "--", "v"),
        "tranilast":  (cfg["c_apricot"],  "--", "P"),
    }
    for nm, (col, ls, mk) in style.items():
        sub = df[df["compound"] == nm].sort_values("dose_uM")
        if len(sub) == 0:
            continue
        ax.plot(sub["dose_uM"], sub["zrges_CKD"], color=col, ls=ls, marker=mk, ms=3.7, lw=1.45, label=nm)
    ax.set_xscale("log")
    ax.axhline(-1.0, color=cfg["c_slate"], ls=":", lw=0.8)
    ax.set_xlabel("Predicted Dose (µM, 24 h)")
    ax.set_ylabel("CKD Z-RGES (↓ stronger)")
    ax.set_title("Dose-Response (0.1 → 30 µM)", fontsize=6.3, fontweight="bold", pad=5)
    ax.legend(loc="lower left", fontsize=3.7, ncol=2, frameon=True, facecolor="white", edgecolor=cfg["c_grid"], handletextpad=0.25, columnspacing=0.55)
    ax.grid(color=cfg["c_grid"], ls="--", lw=0.45, alpha=0.65)
    ax.set_axisbelow(True)


render_single_panel(
    draw_panel_S6a, "figS6a_dose_response", "a",
    figsize=(3.95, 2.55), has_cbar=False, rect=(0.14, 0.17, 0.96, 0.88),
)
'''

# ---------------- PANEL S6d: ADMET-AI Profile ----------------
CELL_S6D = r'''
def draw_panel_S6d(ax: plt.Axes, cfg: dict, compact: bool = False) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "vs_top15_admet_ai.csv")
    cols = [c for c in ["QED", "Solubility_AqSolDB", "HIA_Hou", "Bioavailability_Ma",
                        "hERG", "DILI", "ClinTox", "AMES"] if c in df.columns]
    sub = df.iloc[:15].copy()
    cref = df[df["group"] == "Clinical_Ref"].head(5)
    plot_df = pd.concat([sub, cref], ignore_index=True)
    raw = plot_df[cols].to_numpy(dtype=float)
    zmat = (raw - np.nanmean(raw, axis=0, keepdims=True)) / np.maximum(np.nanstd(raw, axis=0, keepdims=True), 1e-6)
    ax.imshow(zmat, cmap=cfg["cmap_div"], vmin=-2.2, vmax=2.2, aspect="auto")
    v_fs = 2.65 if compact else 3.15
    for r in range(len(plot_df)):
        for c in range(len(cols)):
            ax.text(c, r, f"{raw[r, c]:.2f}", ha="center", va="center", fontsize=v_fs,
                    color="white" if abs(zmat[r, c]) > 1.3 else cfg["c_text"])
    ax.axhline(len(sub) - 0.5, color=cfg["c_text"], lw=0.80, ls="--")
    short_c = {"Solubility_AqSolDB": "AqSol", "HIA_Hou": "HIA", "Bioavailability_Ma": "Oral F",
               "ClinTox": "ClinTox", "QED": "QED", "hERG": "hERG", "DILI": "DILI", "AMES": "AMES"}
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([short_c.get(c, c) for c in cols], fontsize=3.45 if compact else 4.25, rotation=28, ha="right")
    ax.set_yticks(np.arange(len(plot_df)))
    ax.set_yticklabels(plot_df["label"].tolist(), fontsize=3.25 if compact else 3.75)
    ax.set_title("ADMET-AI Profile (Top-15 vs. Clinical)" if not compact else "ADMET-AI Profile",
                 fontsize=5.7 if compact else 6.4, fontweight="bold", pad=5)


render_single_panel(
    draw_panel_S6d, "figS6d_top15_admet_ai", "d",
    figsize=(4.10, 2.85), has_cbar=False, rect=(0.20, 0.17, 0.96, 0.89),
)
'''

# ---------------- PANEL S6e: ECFP4 Tanimoto Novelty Matrix ----------------
CELL_S6E = r'''
def draw_panel_S6e(ax: plt.Axes, cfg: dict, compact: bool = False) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "vs_top15_novelty_matrix.csv", index_col=0)
    lead_cols = [c for c in df.index if str(c).startswith("RenLead-")]
    clin_cols = [c for c in df.columns if not str(c).startswith("RenLead-")]
    sub = df.loc[lead_cols, clin_cols].to_numpy(dtype=float)

    max_tan = float(np.nanmax(sub))
    im = ax.imshow(sub, cmap=cfg["cmap_seq"], vmin=0.0, vmax=1.0, aspect="auto")
    v_fs = 2.15 if compact else 2.95
    for r in range(sub.shape[0]):
        for c in range(sub.shape[1]):
            v = sub[r, c]
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=v_fs,
                    color="white" if v >= 0.72 else cfg["c_text"])
    ax.set_xticks(np.arange(len(clin_cols)))
    ax.set_xticklabels(clin_cols, fontsize=3.05 if compact else 3.95, rotation=36, ha="right")
    ax.set_yticks(np.arange(len(lead_cols)))
    ax.set_yticklabels(lead_cols, fontsize=3.20 if compact else 3.9)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.042 if compact else 0.040, pad=0.022 if compact else 0.024, aspect=26 if compact else 24)
    cb.set_label("ECFP4 Tanimoto", fontsize=3.75 if compact else 4.35, labelpad=2.0)
    cb.ax.tick_params(labelsize=3.35 if compact else 3.9)
    ax.set_title(f"Novelty vs. Clinical (max={max_tan:.2f})" if compact else f"Novelty vs. Clinical Renal Drugs (max={max_tan:.2f})",
                 fontsize=5.6 if compact else 6.1, fontweight="bold", pad=5)


render_single_panel(
    draw_panel_S6e, "figS6e_top15_novelty_matrix", "e",
    figsize=(4.25, 2.85), has_cbar=True, rect=(0.17, 0.22, 0.88, 0.89),
)
'''

# ---------------- PANEL S6b: GSE142025 Early vs. Advanced DN Boxplot ----------------
CELL_S6B = r'''
def draw_panel_S6b(ax: plt.Axes, cfg: dict) -> None:
    df_s = pd.read_csv(cfg["tables_dir"] / "vs_sgar_clinical_samples.csv.gz")
    ss = df_s[(df_s["gene"] == "SGAR_Composite") & (df_s["cohort"] == "GSE142025")].dropna(subset=["expr_z"])
    v_e = ss[ss["group"] == "Early DN"]["expr_z"].to_numpy(dtype=float)
    v_a = ss[ss["group"] == "Adv DN"]["expr_z"].to_numpy(dtype=float)
    _, p_dn = stats.mannwhitneyu(v_a, v_e, alternative="two-sided")

    rng_j = np.random.default_rng(42)
    bp = ax.boxplot(
        [v_e, v_a], positions=[0, 1], widths=0.50, patch_artist=True, showfliers=False,
        medianprops=dict(color=cfg["c_text"], lw=1.25),
        whiskerprops=dict(color=cfg["c_text"], lw=0.8),
        capprops=dict(color=cfg["c_text"], lw=0.8),
    )
    bp["boxes"][0].set(facecolor="#C7DDF0", edgecolor=cfg["c_sky_dk"], lw=0.9)
    bp["boxes"][1].set(facecolor="#F6C2BE", edgecolor=cfg["c_coral_dk"], lw=0.9)
    ax.scatter(rng_j.normal(0, 0.055, size=len(v_e)), v_e, s=20, c=cfg["c_sky_dk"], edgecolors="white", lw=0.35, alpha=0.9, zorder=4)
    ax.scatter(rng_j.normal(1, 0.055, size=len(v_a)), v_a, s=20, c=cfg["c_coral_dk"], edgecolors="white", lw=0.35, alpha=0.9, zorder=4)

    y_top = max(float(v_e.max()), float(v_a.max())) + 0.16
    ax.plot([0, 0, 1, 1], [y_top - 0.05, y_top, y_top, y_top - 0.05], color=cfg["c_text"], lw=0.8)
    p_str = f"{p_dn:.1e}" if p_dn < 0.001 else f"{p_dn:.3f}"
    ax.text(0.5, y_top + 0.03, f"MWU p = {p_str}{p_to_stars(p_dn)}",
            ha="center", va="bottom", fontsize=4.6, fontweight="bold", color=cfg["c_coral_dk"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Early DN\n(n={len(v_e)})", f"Adv. DN\n(n={len(v_a)})"], fontsize=4.8, fontweight="bold")
    ax.set_ylim(min(float(v_e.min()), float(v_a.min())) - 0.22, y_top + 0.26)
    ax.set_ylabel("Pathogenic SGAR Driver Score")
    ax.set_title("GSE142025 DN Progression", fontsize=6.5, fontweight="bold", pad=5)
    ax.grid(axis="y", color=cfg["c_grid"], ls="--", lw=0.45, alpha=0.65)
    ax.set_axisbelow(True)


render_single_panel(
    draw_panel_S6b, "figS6b_gse142025_dn_progression", "b",
    figsize=(3.95, 2.55), has_cbar=False, rect=(0.15, 0.18, 0.96, 0.88),
)
'''

# ---------------- PANEL S6c: Abedini 2024 Spatial Niche Enrichment ----------------
CELL_S6C = r'''
def draw_panel_S6c(ax: plt.Axes, cfg: dict) -> None:
    de = pd.read_csv(cfg["tables_dir"] / "vs_sgar_spatial_enrichment.csv").copy()
    niche_order = ["TME", "GME", "IME", "FME"]
    niche_labels = {
        "FME": "FME\n(Fibrotic)",
        "IME": "IME\n(Immune)",
        "GME": "GME\n(Glomerular)",
        "TME": "TME\n(Tubular)",
    }
    niche_cols = {
        "FME": cfg["c_coral_dk"],
        "IME": cfg["c_apricot"],
        "GME": cfg["c_sky"],
        "TME": cfg["c_slate"],
    }
    de = de.set_index("niche").loc[[n for n in niche_order if n in de["niche"].values]].reset_index()
    ys = np.arange(len(de))
    ors = de["odds_ratio"].to_numpy(dtype=float)
    cols = [niche_cols.get(n, cfg["c_slate"]) for n in de["niche"]]

    bars = ax.barh(ys, ors, color=cols, edgecolor="white", lw=0.6, height=0.58, zorder=3)
    ax.axvline(1.0, color=cfg["c_text"], ls="--", lw=0.85, zorder=2)
    for b, (_, r) in zip(bars, de.iterrows()):
        or_v = float(r["odds_ratio"])
        pv = float(r["fisher_p"])
        stars = p_to_stars(pv)
        p_txt = f"p={pv:.1e}" if pv < 0.001 else (f"p={pv:.3f}" if pv < 0.05 else "n.s.")
        # Place OR < 1 labels strictly right of dashed OR = 1.0 line
        tx = or_v + 0.08 if or_v >= 1.0 else 1.08
        ax.text(
            tx, b.get_y() + b.get_height() / 2,
            f"{or_v:.2f}{stars} ({p_txt})\n{int(r['n_overlap'])}/{int(r['n_niche_in_2689'])}",
            va="center", ha="left", fontsize=3.9,
            fontweight="bold" if stars else "normal",
            color=cfg["c_coral_dk"] if r["niche"] == "FME" else cfg["c_text"],
            linespacing=1.10,
        )
    ax.set_yticks(ys)
    ax.set_yticklabels([niche_labels.get(n, n) for n in de["niche"]], fontsize=4.5, fontweight="bold")
    ax.set_xlim(0, max(float(ors.max()) * 1.60, 3.8))
    ax.set_xlabel("Odds Ratio (Top-150 SGAR Genes)")
    ax.grid(axis="x", color=cfg["c_grid"], ls="--", lw=0.45, alpha=0.65)
    ax.set_axisbelow(True)
    ax.set_title("Spatial Niche Enrichment (Abedini 2024)", fontsize=6.4, fontweight="bold", pad=5)


render_single_panel(
    draw_panel_S6c, "figS6c_spatial_niche_enrichment", "c",
    figsize=(3.95, 2.55), has_cbar=False, rect=(0.21, 0.17, 0.96, 0.88),
)
'''

# ---------------- PANEL S6f: Patient Responder Rates Heatmap ----------------
CELL_S6F = r'''
def draw_panel_S6f(ax: plt.Axes, cfg: dict, compact: bool = False) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "vs_patient_responder_rates.csv")
    cols = ["GSE142025_EarlyDN", "GSE142025_AdvDN", "GSE211785_LowFib", "GSE211785_HighFib",
            "GSE175759_eGFR_ge75", "GSE175759_eGFR_lt75"]
    nov = df[df["group"] == "Novel_Lead"].head(10)
    cli = df[df["group"] == "Clinical_Ref"]
    plot_df = pd.concat([nov, cli], ignore_index=True)
    mat = plot_df[cols].to_numpy(dtype=float)
    im = ax.imshow(mat, cmap=cfg["cmap_seq"], vmin=0, vmax=100, aspect="auto")
    v_fs = 3.05 if compact else 3.9
    for r in range(len(plot_df)):
        for c in range(len(cols)):
            v = mat[r, c]
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=v_fs,
                    color="white" if v >= 68 else cfg["c_text"], fontweight="bold" if v >= 80 else "normal")
    ax.axhline(len(nov) - 0.5, color=cfg["c_text"], lw=0.80, ls="--")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(["Early\nDN", "Adv\nDN", "Low\nFib", "High\nFib", "eGFR\n≥75", "eGFR\n<75"],
                       fontsize=3.45 if compact else 4.4)
    ax.set_yticks(np.arange(len(plot_df)))
    ax.set_yticklabels(plot_df["compound"].tolist(), fontsize=3.20 if compact else 4.2)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.052 if compact else 0.036, pad=0.024 if compact else 0.022, aspect=26)
    cb.set_label("% Responders" if compact else "% Responders (Z-RGES < −1.0)",
                 fontsize=3.75 if compact else 4.6, labelpad=2.0)
    cb.ax.tick_params(labelsize=3.35 if compact else 4.2)
    ax.set_title("Responder Rates (%)" if compact else "Patient Responder Rates Across 3 Human Cohorts",
                 fontsize=5.6 if compact else 6.5, fontweight="bold", pad=5)


render_single_panel(
    draw_panel_S6f, "figS6f_patient_responder_rates", "f",
    figsize=(4.9, 3.55), has_cbar=True, rect=(0.19, 0.14, 0.89, 0.90),
)
'''

# ---------------- PANEL S6g: KPMP scRNA-seq UMAP (Lineage) ----------------
CELL_S6G = r'''
def draw_panel_S6g(ax: plt.Axes, cfg: dict, compact: bool = False) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "vs_kpmp_umap_points.csv.gz")
    lin_cols = {
        "Healthy PT": "#6CA6DA", "aPT (Injured PT)": "#E06B65", "FIB / MYOF": "#C95550",
        "Podocyte": "#9A8AC4", "MC / VSMC": "#F0A45D", "GEnC": "#5EB5B2",
        "TAL": "#8D99A6", "DCT / CD": "#67B37F", "Immune": "#3B4A59",
    }
    for ln, col in lin_cols.items():
        sub = df[df["lineage"] == ln]
        if len(sub):
            ax.scatter(sub["umap_1"], sub["umap_2"], s=1.8 if compact else 2.2, c=col, alpha=0.65,
                       edgecolors="none", rasterized=True, label=ln)
    ax.set_title("KPMP Human Kidney Atlas (18,000 cells)", fontsize=6.0 if compact else 6.8, fontweight="bold", pad=5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP_1", fontsize=5.2); ax.set_ylabel("UMAP_2", fontsize=5.2)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), markerscale=3.0, fontsize=4.2 if compact else 4.6)


if (get_config()["tables_dir"] / "vs_kpmp_umap_points.csv.gz").exists():
    render_single_panel(
        draw_panel_S6g, "figS6g_kpmp_umap_lineage", "g",
        figsize=(4.6, 3.15), has_cbar=False, rect=(0.08, 0.11, 0.72, 0.90),
    )
'''

# ---------------- PANEL S6h: KPMP scRNA-seq UMAP (SGAR Score) ----------------
CELL_S6H = r'''
def draw_panel_S6h(ax: plt.Axes, cfg: dict, compact: bool = False) -> None:
    df = pd.read_csv(cfg["tables_dir"] / "vs_kpmp_umap_points.csv.gz")
    vmax = float(np.percentile(np.abs(df["sgar_comp_z"]), 98))
    sc = ax.scatter(df["umap_1"], df["umap_2"], s=1.8 if compact else 2.2, c=df["sgar_comp_z"], cmap=cfg["cmap_div"],
                    vmin=-vmax, vmax=vmax, alpha=0.72, edgecolors="none", rasterized=True)
    cb = ax.figure.colorbar(sc, ax=ax, fraction=0.042, pad=0.022, aspect=26)
    cb.set_label("Pathogenic SGAR Score (Z)", fontsize=4.4 if compact else 4.9)
    cb.ax.tick_params(labelsize=3.9 if compact else 4.3)
    ax.set_title("SGAR Driver Activity (aPT / FIB / IME)", fontsize=6.0 if compact else 6.8, fontweight="bold", pad=5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP_1", fontsize=5.2); ax.set_ylabel("UMAP_2", fontsize=5.2)


if (get_config()["tables_dir"] / "vs_kpmp_umap_points.csv.gz").exists():
    render_single_panel(
        draw_panel_S6h, "figS6h_kpmp_umap_sgar", "h",
        figsize=(4.25, 3.15), has_cbar=True, rect=(0.08, 0.11, 0.87, 0.90),
    )
'''

# ==============================================================================
# COMPOSED FLAT A4 FIGURES (ZERO NESTED SUBPLOTS)
# ==============================================================================

CELL_COMPOSE_FIG6 = r'''
def compose_fig6_a4() -> None:
    """Compose Main Figure 6 (flat 3x2 A4 grid, zero nested subplots)."""
    cfg = get_config()
    apply_pub_style(cfg)
    W = cfg["a4_width_in"]
    H = W * 1.06
    fig = plt.figure(figsize=(W, H))
    gs = gridspec.GridSpec(
        3, 2, figure=fig,
        left=0.115, right=0.955, top=0.952, bottom=0.068,
        wspace=0.44, hspace=0.42,
    )
    layout = [
        (gs[0, 0], draw_panel_6a, "a", -0.145),
        (gs[0, 1], draw_panel_6b, "b", -0.175),
        (gs[1, 0], draw_panel_6c, "c", -0.145),
        (gs[1, 1], draw_panel_6d, "d", -0.175),
        (gs[2, 0], draw_panel_6e, "e", -0.145),
        (gs[2, 1], draw_panel_6f, "f", -0.175),
    ]
    for sp, fn, letter, lx in layout:
        ax = fig.add_subplot(sp)
        fn(ax, cfg)
        pos = sp.get_position(fig)
        fig.text(
            max(0.008, pos.x0 + lx * pos.width),
            min(0.992, pos.y1 + 0.020),
            letter, fontsize=10.5, fontweight="bold", color=cfg["c_text"],
            ha="left", va="top",
        )
    # 6 panels + 4 colorbars (6a, 6c, 6e, 6f)
    assert len(fig.axes) == 10, f"Expected 10 axes (6 panels + 4 cbars), got {len(fig.axes)}"
    save_and_show(fig, cfg, "fig6_main_composed_A4", tight=False)


compose_fig6_a4()
'''

CELL_COMPOSE_FIGS6 = r'''
def compose_figS6_a4() -> None:
    """Compose Supplementary Figure S6 (flat 3+3+2 A4 layout, zero nested subplots):
      Row 0: S6a Dose-response, S6b GSE142025 DN boxplot, S6c Spatial niche enrichment
      Row 1: S6d ADMET-AI heatmap, S6e Novelty matrix heatmap, S6f Responder rates heatmap
      Row 2: S6g KPMP lineage UMAP, S6h KPMP SGAR score UMAP
    """
    cfg = get_config()
    apply_pub_style(cfg)
    W = cfg["a4_width_in"]
    H = W * 1.15
    fig = plt.figure(figsize=(W, H))

    layout = [
        # Row 0: 3 compact panels
        ([0.072, 0.720, 0.246, 0.212], lambda ax, c: draw_panel_S6a(ax, c),               "a", 0.014, 0.962),
        ([0.388, 0.720, 0.200, 0.212], lambda ax, c: draw_panel_S6b(ax, c),               "b", 0.330, 0.962),
        ([0.692, 0.720, 0.265, 0.212], lambda ax, c: draw_panel_S6c(ax, c),               "c", 0.618, 0.962),
        # Row 1: 3 heatmaps on one row
        ([0.072, 0.392, 0.228, 0.236], lambda ax, c: draw_panel_S6d(ax, c, compact=True), "d", 0.014, 0.658),
        ([0.372, 0.392, 0.246, 0.236], lambda ax, c: draw_panel_S6e(ax, c, compact=True), "e", 0.314, 0.658),
        ([0.760, 0.392, 0.172, 0.236], lambda ax, c: draw_panel_S6f(ax, c, compact=True), "f", 0.698, 0.658),
        # Row 2: 2 KPMP UMAPs on one row
        ([0.068, 0.055, 0.320, 0.250], lambda ax, c: draw_panel_S6g(ax, c, compact=True), "g", 0.014, 0.335),
        ([0.558, 0.055, 0.342, 0.250], lambda ax, c: draw_panel_S6h(ax, c, compact=True), "h", 0.515, 0.335),
    ]
    for rect, fn, letter, lx, ly in layout:
        ax = fig.add_axes(rect)
        fn(ax, cfg)
        fig.text(
            lx, ly, letter, fontsize=10.5, fontweight="bold",
            color=cfg["c_text"], ha="left", va="top",
        )
    # 8 panels + 3 colorbars (S6e, S6f, S6h)
    assert len(fig.axes) == 11, f"Expected 11 axes (8 panels + 3 cbars), got {len(fig.axes)}"
    save_and_show(fig, cfg, "figS6_virtual_screening_supp_A4", tight=False)


compose_figS6_a4()
'''

CELL_TABLES = r'''
cfg = get_config()
tdir = cfg["tables_dir"]
for title, fn in [
    ("Screening Funnel Counts (Text / Methods Reference)", "vs_funnel_counts.csv"),
    ("ZINC20 vs. Clinical Library Distribution Summary (Text Reference)", "vs_distribution_summary.csv"),
    ("Fig. 6a — Top-15 Diverse Novel Leads (ZINC20 In-Stock)", "vs_top_diverse_leads.csv"),
    ("Fig. 6b — Real ZINC20 RenLead-1 Analog Ladder", "vs_lead_opt_ladder.csv"),
    ("Fig. 6d — Convergent SGAR Driver Genes (Concordant Across Scaffolds)", "vs_sgar_drivers_meta.csv"),
    ("Fig. 6e — Human Kidney Biopsy Clinical Associations", "vs_sgar_clinical_assoc.csv"),
    ("Fig. S6c — Abedini 2024 Spatial Microenvironment Enrichment (Top-150 SGAR Genes)", "vs_sgar_spatial_enrichment.csv"),
    ("Filter Audit Table (Text / Methods Reference)", "vs_filter_ablation.csv"),
    ("Fig. S6e — Top-15 Novel Leads vs. Clinical Renal Drugs ECFP4 Tanimoto Matrix", "vs_top15_novelty_matrix.csv"),
]:
    p = tdir / fn
    if p.exists():
        df = pd.read_csv(p)
        display(HTML(f"<h4>{title}</h4>"))
        display(HTML(df.head(20).to_html(index=False)))
'''

nb = {
    "cells": [
        md_cell(
            "# Figure 6 & Supplementary Figure S6: Large-Scale Novel Small-Molecule Virtual Screening & SGAR Mechanism Elucidation (`RenCure-v4.2`)\n\n"
            "Extends **Figures 4–5** (`6,611` clinical drug repurposing) into **496,135 clean, drug-like, in-stock, 100% unseen ZINC20 molecules** (`849,386` raw; `253,577` unique Bemis–Murcko scaffolds), following **GPS (*Cell*, 2026) Figures 4–5** with a **strict zero-nesting layout** (no `GridSpecFromSubplotSpec`, no `twinx()`, no nested subplots inside any panel):\n"
            "- **Main Figure 6 (`6a–6f`, flat 3×2 A4)**: `6a` Top-5 novel lead 2D structures & 2,689-gene `[LM]/[Ext]` barcodes (single axes), `6b` Real ZINC20 `RenLead-1` analog ladder (single axes), `6c` Scaffold-diverse transcriptome UMAP (`RenLead-1`–`4`), `6d` 8 SGAR driver gene shifts (weak vs. strong analogs, matching `6e`–`6f`), `6e` Human kidney biopsy validation (3 cohorts), `6f` KPMP scRNA-seq dotplot & spatial niche summary.\n"
            "- **Supplementary Figure S6 (`S6a–S6h`, flat 3+3+2 A4)**: Row 1: `S6a` Dose-response (`0.1→30 µM`), `S6b` `GSE142025` Early vs. Advanced DN boxplot, `S6c` Abedini 2024 spatial niche enrichment; Row 2 (heatmaps): `S6d` ADMET-AI profile, `S6e` ECFP4 Tanimoto novelty matrix (`0→0.23`), `S6f` Patient responder rates across 3 cohorts; Row 3 (UMAPs): `S6g` KPMP 18,000-cell atlas by lineage, `S6h` KPMP SGAR driver activity.\n\n"
            "*Every individual subpanel is rendered and saved independently (400 dpi PNG + PDF `fonttype=42`), then composed into flat A4 figures.*"
        ),
        code_cell(CELL_SETUP),
        md_cell("# Part 1: Main Figure 6 Individual Panels (`6a`–`6f`, Zero Nesting)"),
        code_cell(CELL_6A),
        code_cell(CELL_6B),
        code_cell(CELL_6C),
        code_cell(CELL_6D),
        code_cell(CELL_6E),
        code_cell(CELL_6F),
        md_cell("# Part 2: Main Figure 6 Composed Flat 3×2 A4 Figure (`fig6_main_composed_A4`)"),
        code_cell(CELL_COMPOSE_FIG6),
        md_cell("# Part 3: Supplementary Figure S6 Individual Panels (`S6a`–`S6h`, Zero Nesting)"),
        code_cell(CELL_S6A),
        code_cell(CELL_S6B),
        code_cell(CELL_S6C),
        code_cell(CELL_S6D),
        code_cell(CELL_S6E),
        code_cell(CELL_S6F),
        code_cell(CELL_S6G),
        code_cell(CELL_S6H),
        md_cell("# Part 4: Supplementary Figure S6 Composed Flat 3+3+2 A4 Figure (`figS6_virtual_screening_supp_A4`)"),
        code_cell(CELL_COMPOSE_FIGS6),
        md_cell("# Part 5: Quantitative Summary Tables"),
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
