# RenCure / RenalPerturbNet Scripts

Unified Stage 4 implementation under `/home/dongbiao/RenalPerturbNet/RenCure` combining:
- **GTEx Normal-Tissue Cell State Encoder (`GTExCellStateEncoder`, `978 -> 128 -> 978`)**: Denoising masked autoencoder pretrained on donor-disjoint `GTEx v8` normal tissue RNA-seq profiles (`val sample_r = 0.9489`), mapping LINCS basal states into normal-tissue coordinates via Stage B's frozen `PlatformCalibrator`.
- **Stage A (`RenalPerturbNetCore`, 978 L1000 landmarks)**: Dual-regime dose-time FiLM, tri-path cell context (`X0`, `P0`, `GTEx`), gene-level basal FiLM, low-rank OOD-shrunk drug-cell interaction, and high-dose stress residual. Trained via Step A1 non-kidney pretraining (`141` cell lines, cell-balanced) followed by Step A2 Normal-Primary (`15` non-cancer cells) + Kidney (`HA1E`, `HEK293T`, `NKDBA`) domain adaptation with L2-SP and Leave-Cell-Out early stopping (`A549`, `HEK293`, primary `HPTEC` strictly held out).
- **Few-Shot Cell Adapter (`FewShotCellAdapter`)**: Freezes chemical encoder and shared response head while adapting cell-context projections, gene FiLM, interaction weights, and a rank-8 residual output adapter on `5–20` reference compounds for rapid adaptation to primary renal cells.
- **Stage B (`StageBPretrainCalibTranslator`, 978 L1000 -> 1,134 GTEx v8 renal genes)**: Step B1 full `GTEx v8` real RNA-seq pretraining (`15,896` samples, `0` val/test donor overlap) + Step B2 same-tube `GSE92743` L1000 calibration using `CrossNet + SwiGLU + ConditionedLowRankMoE`.
- **Bidirectional RNA-seq Bridge (`ReversePlatformCalibrator` & `infer_from_rnaseq.py`)**: Maps real human RNA-seq / scRNA-seq Pseudo-Bulk (`log2(TPM+1)` or `log2(CPM+1)`) into L1000 space (`predict_from_rnaseq`) to output 5-seed ensemble perturbation predictions across all `2,112` core renal genes.

## Active Scripts

| Script | Purpose | Output |
| :--- | :--- | :--- |
| `model.py` | Unified `GTExCellStateEncoder`, Stage A, `FewShotCellAdapter`, `ReversePlatformCalibrator`, Stage B, and `RenalPerturbNet` wrapper | — |
| `prepare_data.py` | Builds `P0_shared978_z`, RDKit 20d descriptors, and leakage-free Stage A splits | `cache/*.npz`, `splits/*.npz` |
| `prepare_gtex_cell_context.py` | Pretrains `GTExCellStateEncoder` on GTEx v8 and caches 128d LINCS cell context | `outputs/checkpoints/gtex_cell_state_encoder.pt`, `cache/gtex_cell_context_cache.npz` |
| `train_stage_a.py` | Trains 5-seed Stage A (`Step A1` -> `Step A2`) for Exam 1 & Exam 2 | `outputs/checkpoints/{exam1,exam2}_seed{42..46}_stepA{1,2}.pt` |
| `eval_stage_a.py` | Evaluates 5-seed Stage A & fits zero-leakage Exam 2 baselines | `outputs/tables/exam{1,2}_*.csv`, `outputs/predictions/exam{1,2}_stageA_preds.npz` |
| `eval_fewshot_hptec.py` | Runs 5-seed strict drug-disjoint 5-fold Few-Shot CV on `HPTEC` (`0/5/10/20` drugs) | `outputs/tables/hptec_fewshot_adaptation.csv` |
| `run_ablations.py` | Runs Stage A controlled ablation matrix (`seed=42`) & dose monotonicity checks | `outputs/tables/ablation_stage_a_matrix.csv` |
| `01_prepare_gse92743_gtex_paired.py` | Aligns exact same-tube `GSE92743` L1000 & `GTEx v8` (`2,929` paired samples) | `data/processed/gse92743_gtex_paired/gse92743_gtex_aligned.npz` |
| `01b_extract_full_gtex_v8.py` | Extracts full `17,382`-sample `GTEx v8` pretraining matrix (`15,896` donor-disjoint) | `data/processed/gse92743_gtex_paired/gtex_v8_full_2113.npz` |
| `02b_train_stage_b_pretrain_calib.py` | Trains finalized 5-seed Stage B (`Step B1` -> `Step B2`) & evaluates vs OLS/Ridge | `outputs/checkpoints/stageB_gse92743_b1b2_seed{42..46}.pt`, `outputs/tables/stage_b_gse92743_b1b2_benchmark.json` |
| `03_bench_gene_expression_gnn.py` | Evaluates `GeneExpressionGNN` (*BIB* 2025) on the exact same donor-disjoint test split | `outputs/tables/stage_b_gnn_benchmark.json` |
| `04_train_reverse_calibrator.py` | Trains 5-seed `ReversePlatformCalibrator` (`RNA-seq 978 -> L1000 978`) & audits cycle fidelity | `outputs/checkpoints/reverse_platform_calibrator.pt` |
| `infer_from_rnaseq.py` | 5-seed human RNA-seq (`log2(TPM+1)`) 2,112-gene inference CLI & `--validate` audit | `outputs/tables/bidirectional_calibration_audit.json` |

## Three-Stage Transfer Learning Pipeline (Stage 1 -> Stage 2 -> Stage 3)
- `05_prepare_rptec_transfer_data.py`: Cleans human whole-transcriptome `RPTEC/TERT1` TempO-Seq cohorts (`S-RHER312` + `S-RHER313`), resolves organic compound SMILES via PubChem, aligns HGNC aliases (`972/978` landmarks, `1,098/1,134` non-landmark renal targets), computes plate-matched `log2FC`, and extracts `Uni-Mol + ECFP4 + RDKit` features (`cache/rptec_mol_features.npz`).
- `06_train_stage1_full_lincs.py`: Trains 5-seed Stage 1 Full-LINCS pan-cell pretraining (`164,997` profiles, `158` cell lines, `9,868` drugs; `HPTEC` strictly held out) -> `outputs/checkpoints/stage1_fulllincs_seed{42..46}.pt`.
- `07_train_stage2_rptec_transfer.py`: Runs 5-fold drug-disjoint CV x 5-seed Stage 2 transfer learning on real human `RPTEC/TERT1` (`RenalTransferModel`) vs 5 baselines -> `outputs/tables/stage2_rptec_benchmark.csv` and deployment checkpoints `stage2_rptec_transfer_full_seed{42..46}.pt`.
- `08_eval_stage3_end2end_2112.py`: Evaluates Stage 3 gene expansion (`978 -> 1,098` Oracle & `SMILES -> 2,070` End-to-End core renal genes) -> `outputs/tables/stage3_end2end_2112_benchmark.csv` and deployment checkpoints `stage3_renal_expand_seed{42..46}.pt`.
- `09_eval_external_hptec_tubuloid.py`: Runs untouched primary `HPTEC` validation, `GSE215254` 2D/3D kidney tubuloids Stage 3 validation, and `GTEx v8 Kidney - Cortex` organ specificity & dose-response monotonicity audit.
