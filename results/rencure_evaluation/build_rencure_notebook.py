#!/usr/bin/env python3
"""Build and execute the streamlined RenCure evaluation notebook.

Order of execution & presentation:
  Part 1: Individual Main Figure 2 Sub-Panels (Fig. 2a - Fig. 2f)
  Part 2: Individual Supplementary Sub-Panels:
          - Fig. S1a - Fig. S1i: Three-Stage Model Learning Curves (Loss, ΔR², Val Pearson r)
          - Fig. S2a - Fig. S2e: Stage 1 All-978 & HPTEC Audit + Stage 2 Miller (2026) Calibrated State Metrics
  Part 3: Final A4-Width (210 mm = 8.27 in, 300 dpi) Composed Figures in Sequential Order:
          - Main Figure 2 (3 x 2)
          - Supplementary Figure S1 (3 x 3 Learning Curves)
          - Supplementary Figure S2 (2-row combined: a-b Stage 1, c-e Stage 2)
  Part 4: Live Quantitative Summary Tables
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List

import rencure_plots as rp


BASE_DIR = Path("/home/dongbiao/RenalPerturbNet/results/rencure_evaluation")
NB_PATH = BASE_DIR / "rencure_evaluation.ipynb"


def _lines(text: str) -> List[str]:
    text = text.strip("\n") + "\n"
    return [line + "\n" for line in text.splitlines()]


def md_cell(text: str) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _lines(text),
    }


def code_cell(src: str, png_path: Path | None = None, exec_count: int = 1, stdout_text: str = "") -> Dict[str, Any]:
    outputs: List[Dict[str, Any]] = []
    if stdout_text:
        outputs.append({
            "output_type": "stream",
            "name": "stdout",
            "text": _lines(stdout_text),
        })
    if png_path is not None and png_path.exists():
        b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
        outputs.append({
            "output_type": "display_data",
            "data": {
                "image/png": b64,
                "text/plain": [f"<Figure: {png_path.name}>"],
            },
            "metadata": {},
        })
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": _lines(src),
    }


def build_and_render() -> None:
    print("Generating all individual sub-panels and sequential A4 composed figures...")
    generated = rp.generate_all()

    cells: List[Dict[str, Any]] = []
    ec = 1

    cells.append(md_cell("""
# RenCure Three-Stage Evaluation & Publication Figure Suite

This notebook generates all essential quantitative evaluation figures for **RenCure** directly from live CSV/JSON tables in `./tables/`:

1. **Part 1 — Individual Main Figure 2 Sub-Panels (`Fig. 2a–2f`)**: Standalone 300 dpi PNG + editable vector PDF panels across Stage 1, Stage 2, and Stage 3.
2. **Part 2 — Individual Supplementary Sub-Panels (`Fig. S1a–S1i`, `Fig. S2a–S2e`)**:
   - **Fig. S1 (`a–i`)**: 5-seed training/validation **Loss**, **Global $\Delta R^2$**, and **Validation Pearson $r$** learning curves for Stage 1, Stage 2, and Stage 3.
   - **Fig. S2 (`a–e`)**: Stage 1 All-978 benchmark & Full-LINCS `HPTEC` audit (`a–b`), plus Stage 2 Miller (2026) calibrated state metrics (`c–e`: `Weighted R² vs. Mean`, `PDS Cosine`, `Effect-Size Spearman ρ`).
3. **Part 3 — Final A4-Width Composed Figures (`210 mm = 8.27 in`, 300 dpi, Sequential Order)**: Native Matplotlib/GridSpec vector compositions of **Main Figure 2**, **Supplementary Figure S1**, and **Supplementary Figure S2** (combined 2-row layout).
4. **Part 4 — Live Summary Tables**: Dynamic verification tables from `./tables/`.
"""))

    cells.append(code_cell("""
import sys
from pathlib import Path
from IPython.display import display, Image, HTML
import pandas as pd

BASE_DIR = Path("/home/dongbiao/RenalPerturbNet/results/rencure_evaluation")
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import rencure_plots as rp
print(f"Loaded rencure_plots | A4 width = {rp.A4_WIDTH_MM:.0f} mm ({rp.A4_WIDTH_IN:.2f} in) @ {rp.DPI} dpi")
""", exec_count=ec, stdout_text=f"Loaded rencure_plots | A4 width = {rp.A4_WIDTH_MM:.0f} mm ({rp.A4_WIDTH_IN:.2f} in) @ {rp.DPI} dpi"))
    ec += 1

    # ------------------------------------------------------------------
    # PART 1: INDIVIDUAL MAIN SUB-PANELS (Fig. 2a - 2f)
    # ------------------------------------------------------------------
    cells.append(md_cell("## Part 1. Individual Main Figure 2 Sub-Panels (Fig. 2a–2f)"))

    individual_specs = [
        ("Fig. 2a — Stage 1: Cross-Cell Pathway Generalization (Zero-Kidney)",
         "fig2a_stage1_cross_cell_benchmark", "draw_panel_2a", "a", "(4.7, 3.5)"),
        ("Fig. 2b — Stage 1: Accuracy vs. Cell-Context Specificity Trade-Off",
         "fig2b_stage1_accuracy_vs_specificity", "draw_panel_2b", "b", "(4.7, 3.5)"),
        ("Fig. 2c — Stage 2: RPTEC/TERT1 Transfer Learning Overcomes Domain Shift",
         "fig2c_stage2_rptec_transfer", "draw_panel_2c", "c", "(5.2, 3.6)"),
        ("Fig. 2d — Stage 2: Stratified Generalization Across Test Regimes",
         "fig2d_stage2_stratified_generalization", "draw_panel_2d", "d", "(4.7, 3.5)"),
        ("Fig. 2e — Stage 3: Gene Expansion on 1,098 Non-Landmark Renal Genes",
         "fig2e_stage3_ols_blindspot_recovery", "draw_panel_2e", "e", "(4.9, 3.5)"),
        ("Fig. 2f — Stage 3: End-to-End 2,070-Gene Virtual Screening",
         "fig2f_stage3_end2end_2070_screening", "draw_panel_2f", "f", "(5.3, 3.6)"),
    ]

    for title, stem, fn_name, letter, sz in individual_specs:
        cells.append(md_cell(f"### {title}"))
        src = f"""
png_path, pdf_path = rp.save_individual_panel(rp.{fn_name}, "{stem}", "{letter}", figsize={sz})
print(f"Saved: {{png_path.name}} & {{pdf_path.name}}")
display(Image(filename=str(png_path)))
"""
        cells.append(code_cell(src, png_path=generated[stem], exec_count=ec,
                               stdout_text=f"Saved: {stem}.png & {stem}.pdf"))
        ec += 1

    # ------------------------------------------------------------------
    # PART 2A: INDIVIDUAL MODEL LEARNING CURVES (Fig. S1a - S1i)
    # ------------------------------------------------------------------
    cells.append(md_cell("""
## Part 2A. Individual Model Learning Curves (Supplementary Fig. S1a–S1i)

Each curve plots all 5 random seeds (`seeds 42–46`, faint trajectories) together with the **5-seed Mean ± 1 SD** shaded ribbon and the mean early-stopping best epoch across **Optimization Loss**, **Global $\Delta R^2$**, and **Validation Pearson $r$ / Top-100 DEG $r$**.
"""))

    s1_specs = [
        (1, "loss", "figS1a_stage1_loss_curve", "a", "Fig. S1a — Stage 1 (LINCS Pretraining): Weighted MSE Loss Learning Curve"),
        (1, "r2", "figS1b_stage1_r2_curve", "b", "Fig. S1b — Stage 1 (LINCS Pretraining): Global ΔR² Learning Curve"),
        (1, "pearson", "figS1c_stage1_pearson_curve", "c", "Fig. S1c — Stage 1 (LINCS Pretraining): Validation Pearson r Learning Curve"),
        (2, "loss", "figS1d_stage2_loss_curve", "d", "Fig. S1d — Stage 2 (RPTEC/TERT1 Transfer): Weighted MSE Loss Learning Curve"),
        (2, "r2", "figS1e_stage2_r2_curve", "e", "Fig. S1e — Stage 2 (RPTEC/TERT1 Transfer): Global ΔR² Learning Curve"),
        (2, "pearson", "figS1f_stage2_pearson_curve", "f", "Fig. S1f — Stage 2 (RPTEC/TERT1 Transfer): Validation Pearson r Learning Curve"),
        (3, "loss", "figS1g_stage3_loss_curve", "g", "Fig. S1g — Stage 3 (Gene Expansion): Calibration MSE Loss Learning Curve"),
        (3, "r2", "figS1h_stage3_r2_curve", "h", "Fig. S1h — Stage 3 (Gene Expansion): Global ΔR² Learning Curve"),
        (3, "pearson", "figS1i_stage3_pearson_curve", "i", "Fig. S1i — Stage 3 (Gene Expansion): Validation Pearson r Learning Curve"),
    ]

    for stage, kind, stem, letter, title in s1_specs:
        cells.append(md_cell(f"### {title}"))
        src = f"""
png_path, pdf_path = rp.save_individual_s1_panel({stage}, "{kind}", "{stem}", "{letter}")
print(f"Saved: {{png_path.name}} & {{pdf_path.name}}")
display(Image(filename=str(png_path)))
"""
        cells.append(code_cell(src, png_path=generated[stem], exec_count=ec,
                               stdout_text=f"Saved: {stem}.png & {stem}.pdf"))
        ec += 1

    # ------------------------------------------------------------------
    # PART 2B: INDIVIDUAL SUPPLEMENTARY BENCHMARK PANELS (Fig. S2a - S2e)
    # ------------------------------------------------------------------
    cells.append(md_cell("## Part 2B. Individual Supplementary Benchmark Panels (Fig. S2a–S2e)"))

    for title, stem, fn_name, letter, sz in [
        ("Fig. S2a — Stage 1: All-978 Pearson r Across 4 Cell Cohorts",
         "figS2a_stage1_all978_5cohorts", "draw_panel_S2a", "a", "(5.0, 3.55)"),
        ("Fig. S2b — Stage 1: Full-LINCS HPTEC Audit",
         "figS2b_fulllincs_hptec_audit", "draw_panel_S2b", "b", "(4.2, 3.55)"),
    ]:
        cells.append(md_cell(f"### {title}"))
        src = f"""
png_path, pdf_path = rp.save_individual_panel(rp.{fn_name}, "{stem}", "{letter}", figsize={sz})
print(f"Saved: {{png_path.name}} & {{pdf_path.name}}")
display(Image(filename=str(png_path)))
"""
        cells.append(code_cell(src, png_path=generated[stem], exec_count=ec,
                               stdout_text=f"Saved: {stem}.png & {stem}.pdf"))
        ec += 1

    for metric, stem, letter, title in [
        ("wr2_vs_mean", "figS2c_miller_wr2_vs_mean", "c",
         "Fig. S2c — Stage 2 Calibrated State Metric: Weighted R² vs. Mean (NIR)"),
        ("pds_cos", "figS2d_miller_pds_cos", "d",
         "Fig. S2d — Stage 2 Calibrated State Metric: PDS Cosine Discrimination"),
        ("effect_size_spearman", "figS2e_miller_effect_size", "e",
         "Fig. S2e — Stage 2 Calibrated State Metric: Effect-Size Spearman ρ"),
    ]:
        cells.append(md_cell(f"### {title}"))
        src = f"""
png_path, pdf_path = rp.save_individual_s2_miller_panel("{metric}", "{stem}", "{letter}")
print(f"Saved: {{png_path.name}} & {{pdf_path.name}}")
display(Image(filename=str(png_path)))
"""
        cells.append(code_cell(src, png_path=generated[stem], exec_count=ec,
                               stdout_text=f"Saved: {stem}.png & {stem}.pdf"))
        ec += 1

    # ------------------------------------------------------------------
    # PART 3: FINAL A4-WIDTH COMPOSED FIGURES IN SEQUENTIAL ORDER
    # ------------------------------------------------------------------
    cells.append(md_cell("""
## Part 3. Final A4-Width Composed Publication Figures (`210 mm = 8.27 in`, 300 dpi)

All composed main and supplementary figures are assembled natively in Matplotlib/GridSpec in exact sequential order (**Main Fig. 2 → Fig. S1 → Fig. S2**), formatted to exact **A4 paper width (`210 mm` = `8.27 in` = `2,480 px` at 300 dpi)** with editable vector fonts (`pdf.fonttype = 42`).
"""))

    composed_specs = [
        ("Main Figure 2 (Composed 3 × 2 Stage-Aligned Grid, A4 Width: 210 mm × 248 mm)",
         "compose_fig2_A4", "fig2_main_composed_A4"),
        ("Supplementary Figure S1 (Composed 3 × 3 Three-Stage Learning Curves, A4 Width: 210 mm × 207 mm)",
         "compose_figS1_A4", "figS1_learning_curves_composed_A4"),
        ("Supplementary Figure S2 (Combined 2-Row: a–b Stage 1 All-978 & HPTEC Audit, c–e Stage 2 Calibrated Metrics, A4 Width: 210 mm × 194 mm)",
         "compose_figS2_A4", "figS2_supplementary_benchmarks_A4"),
    ]

    for title, fn_name, stem in composed_specs:
        cells.append(md_cell(f"### {title}"))
        src = f"""
png_path, pdf_path = rp.{fn_name}()
print(f"Saved A4-width figure: {{png_path.name}} & {{pdf_path.name}}")
display(Image(filename=str(png_path)))
"""
        cells.append(code_cell(src, png_path=generated[stem], exec_count=ec,
                               stdout_text=f"Saved A4-width figure: {stem}.png & {stem}.pdf"))
        ec += 1

    # ------------------------------------------------------------------
    # PART 4: LIVE SUMMARY TABLES
    # ------------------------------------------------------------------
    cells.append(md_cell("## Part 4. Live Quantitative Summary Tables"))
    cells.append(code_cell("""
def render_summary_tables():
    base = rp.TABLES_DIR
    s1 = pd.read_csv(base / "stage1_cancer_vs_kidney_benchmark.csv")
    display(HTML("<h4>Stage 1 — Cross-Cell Benchmark (Zero-Kidney Fair Protocol)</h4>"))
    display(s1[(s1["fair_nonkidney_protocol"] == True) & (s1["cell_eval"] != "HPTEC_10uM_24h")].reset_index(drop=True))

    s2 = pd.read_csv(base / "stage2_holdout_benchmark.csv")
    display(HTML("<h4>Stage 2 — Held-Out RPTEC/TERT1 Test Set</h4>"))
    display(s2[s2["test_slice"].isin(["All_Test", "Novel_Drugs_Test", "Active_RC30", "Active_RC40"])][
        ["test_slice", "model_label", "n", "all972_r", "ci_low", "ci_high", "top100_r", "progeny14_r", "sign_acc", "global_r2"]
    ].reset_index(drop=True))

    s2_cal = pd.read_csv(base / "stage2_calibrated_miller_state_metrics.csv")
    display(HTML("<h4>Stage 2 — Miller (2026) Calibrated State Metrics</h4>"))
    display(s2_cal.reset_index(drop=True))

    s3a = pd.read_csv(base / "stage3_rptec_holdout_expansion.csv")
    display(HTML("<h4>Stage 3 — Held-Out RPTEC/TERT1 Expansion (All 1,098 Non-Landmarks, No Broad OLS)</h4>"))
    display(s3a[(s3a["gene_subset"] == "All_1098_Measured") & (s3a["model"] != "Broad Official OLS")][
        ["test_slice", "model", "n_genes", "sample_r", "top100_r", "sign_acc", "global_r2", "rmse"]
    ].reset_index(drop=True))

    s3c = pd.read_csv(base / "stage3_end2end_2070_non_ols_benchmark.csv")
    display(HTML("<h4>Stage 3 — End-to-End 2,070-Gene Virtual Screening (Non-OLS General Expanders)</h4>"))
    display(s3c[["test_slice", "pipeline", "n_samples", "all2070_sample_r", "all2070_top100_r", "all2070_sign_acc", "nonlm1098_sample_r"]].reset_index(drop=True))

render_summary_tables()
""", exec_count=ec))

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
            },
        },
        "cells": cells,
    }

    NB_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(cells)} cells -> {NB_PATH} ({NB_PATH.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_and_render()
