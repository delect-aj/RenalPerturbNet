# RenalPerturbNet

面向**人类肾脏细胞系、KPMP 肾单位细胞类型 Pseudo-Bulk 及 Bulk 肾脏组织**的小分子化学转录组扰动谱预测系统（`978` L1000 地标基因 → `2,113` 核心肾脏基因空间），基于纯净 CMap LINCS 2020 单一平台底座构建，采用 **Stage A（肾脏专属核心扰动模型 `RenalPerturbNetCore`）+ Stage B（原生秩排序 `Geneformer-V2-104M + LoRA` 交叉注意力翻译官）** 两段式解耦架构及 5-seed Deep Ensemble 不确定性量化。

---

## 目录结构总览

```text
/home/dongbiao/RenalPerturbNet/
├── README.md                          # 本说明文档
├── configs/                           # 阶段一/二数据源与核心基因空间配置
├── data/                              # 原始注释、清洗后的 lincs_clean 数据底座与切分索引
├── src/preprocess/                    # 阶段一/二基础预处理与标准化模块
├── results/
│   ├── data_alignment/                # 纯净 LINCS 单平台清洗脚本
│   └── benchmark/                     # 阶段三：5 模型纯 LINCS 零泄漏基准对比
└── RenCure/                           # 阶段四：RenalPerturbNet 核心研发、评估与消融主工程
    ├── configs/                       # Stage A / Stage B 模型与训练超参配置
    ├── cache/                         # P0 活性、RDKit 描述符与 Geneformer-V2-104M 本地权重
    ├── splits/                        # 阶段四双考场与 Stage B 180 基因盲测防泄漏切分
    ├── src/                           # 数据读取、特征计算、训练器与评估工具模块
    ├── scripts/                       # 统一模型定义（model.py）与阶段四全流程执行脚本
    └── outputs/                       # 训练权重 checkpoints、预测矩阵、统计表、诊断图与日志
```

---

## 1. 配置文件说明

| 文件路径 | 作用说明 |
| :--- | :--- |
| `configs/data_sources.yaml` | 定义项目根目录、LINCS 2020 Level 3/5 原始文件路径、非癌/肾脏对照细胞系名单及下游 KPMP/GEO 参考基线路径 |
| `configs/gene_space.yaml` | 定义 `2,113` 核心预测基因空间构成（`978` landmark + `717` best inferred + `108` inferred + `310` 未收录纯肾基因）与三级软掩码策略 |
| `RenCure/configs/stage_a_core.yaml` | Stage A（`RenalPerturbNetCore`）网络维度、Step A1/A2 学习率、L2-SP 锚定系数及复合损失权重配置 |
| `RenCure/configs/stage_b_translator.yaml` | Stage B（`Geneformer-V2-104M + LoRA`）LoRA 秩/缩放参数、学习率、混合精度（`bfloat16`）与 Teacher-Forcing 退火计划 |

---

## 2. 阶段一–二：数据预处理与纯净 LINCS 清洗脚本

| 脚本路径 | 作用说明 |
| :--- | :--- |
| `src/preprocess/schema.py` | 定义全项目统一的样本元数据表结构（31 列 `SCHEMA_COLUMNS`）及标准化校验工具函数 |
| `src/preprocess/chem_standardize.py` | 基于 RDKit 执行化学结构去盐、立体保留互变异构规范化、有机小分子适用域过滤、`inchikey_14` / Murcko 骨架提取与 Butina 聚类 |
| `src/preprocess/l1000_loader.py` | 读取 CMap LINCS 2020 原始矩阵与元信息，执行同板同细胞 DMSO 对照配对、6h/24h 过滤、QC 元数据挂载及 `deltaX` 共识谱构建 |
| `results/data_alignment/clean_lincs_data.py` | 纯净 LINCS 单平台最终清洗脚本：还原原生 Level 3 `deltaX` 尺度，将基线单调映射至 LINCS L3 `[2.07, 15.0]`，严格隔离 7 株肾系细胞与非肾细胞并输出 `data/processed/lincs_clean/` |

---

## 3. 阶段三：5 模型纯 LINCS 零泄漏基准评估（`results/benchmark/`）

> 注：`results/benchmark/external/` 下存放第三方基线（`DLEPS`、`PRnet`、`UniCure`）的原始开源参考代码与预训练权重，仅作基线对比调用。

| 脚本 / 文件路径 | 作用说明 |
| :--- | :--- |
| `results/benchmark/metrics.py` | 阶段三统一评测指标库，计算全 978 基因 Pearson-$r$、Top-100 DEG $r$、符号一致率、PROGENy-14 ULM 通路活性相关性及跨细胞相似性 |
| `results/benchmark/00_build_splits.py` | 构建零泄漏未见细胞系考场切分：保留纯非肾训练集（零肾细胞、零 `A549`）与完全同条件 `200` 匹配药物（`10 uM, 24 h`）测试集（`A549 / HA1E / HEK293`）及 `50` 药跨细胞特异性面板 |
| `results/benchmark/01_b1_drug_mean.py` | **基线 B1（Drug Average）**：直接查询非肾训练集中各药物跨细胞平均响应表作为预测 |
| `results/benchmark/02_b2_ridge_linear.py` | **基线 B2（Ridge Regression）**：基于 `ECFP4 + X0_l3_978 + log10(dose) + time` 在纯非肾训练集求解闭式岭回归 |
| `results/benchmark/03_b3_dleps.py` | **基线 B3（DLEPS）**：冻结 ZINC Grammar-VAE 化学编码器（`56d`），在纯非肾训练集从零训练 5 层表达预测 MLP |
| `results/benchmark/04_b4_prnet.py` | **基线 B4（PRnet）**：导入官方 `PGM` 架构（`FCFP4 * log10(dose+1) + X0`），使用高斯负对数似然损失在纯非肾训练集重训 |
| `results/benchmark/05_b5_unicure.py` | **基线 B5（UniCure）**：基于冻结 `UCE-LoRA` 细胞嵌入 + `Uni-Mol` 分子嵌入，以 `MSE + 0.5×Cos` 在纯非肾训练集精调 `FlexPert + Decoder` |
| `results/benchmark/06_summarize_benchmarks.py` | 汇总 `B1–B5` 的 JSON/CSV 评估结果并生成汇总对比表 |
| `results/benchmark/build_step3_notebook.py` | 自动构建阶段三诊断报告笔记本 `benchmark_results_analysis.ipynb` 并绘制诊断对比图 |
| `results/benchmark/benchmark_results_analysis.ipynb` | 阶段三 5 模型纯 LINCS 零泄漏基准诊断结果交互式分析笔记本 |

---

## 4. 阶段四：RenalPerturbNet 研发、双考场验证与消融（`RenCure/`）

### 4.1 `RenCure/scripts/` 主流程与统一模型脚本

| 脚本路径 | 作用说明 |
| :--- | :--- |
| `RenCure/scripts/model.py` | **全模型统一定义文件**：包含 Stage A（`StageAConfig`、`RenalPerturbNetCore`）、Stage A 复合损失（`differentiable_progeny_ulm`、`StageACompositeLoss`）、Stage B（`build_geneformer_mapping`、`Geneformer978CrossAttnTranslator`、`stage_b_loss`）及端到端封装 `RenalPerturbNet`（含 `from_checkpoints`） |
| `RenCure/scripts/prepare_data.py` | 构建 `P0_shared978_z`（14 PROGENy + 282 CollecTRI）、20 维 RDKit 理化描述符缓存，以及 Exam 1、Exam 2（按 `inchikey_14 + butina_cluster + murcko_scaffold` 连通分量零泄漏切分并计算最大 Tanimoto 相似度）和 Stage B 180 基因分层盲测掩码 |
| `RenCure/scripts/train_stage_a.py` | 执行 Stage A 两阶段训练（`Step A1` 非肾泛化预训练 → `Step A2` 肾脏专属域适应，含 L2-SP 锚定与细胞均衡采样），在 `exam1` 与 `exam2` 两套切分上训练 5 个随机种子（`42–46`）并保存 20 个权重 |
| `RenCure/scripts/eval_stage_a.py` | 评估 Stage A 5-seed 集成在 Exam 1（对比阶段三 `B1–B5`，含 `HPTEC` 与 50 药跨细胞特异性）和 Exam 2（同切分从零拟合 `B1_Global_Mean`、`B2_Ridge_ZeroKidney/KidneyAdapted`、`B3_DLEPS_Scaf`、`B4_PRnet_Scaf`，按 Tanimoto 分桶检验）上的表现并计算 5-seed 不确定性校准 |
| `RenCure/scripts/train_stage_b_blind.py` | Stage B 180 基因自掩码盲测验证（含单卡显存/速度 `--microbench` 基准测试）：在 180 个隐藏 `best inferred` 基因上对比静态嵌入线性外推（`B-Lin`）、全参微调（`B-FullFT`）与冻结 `Geneformer-V2-104M + LoRA`（`B-LoRA Option A`） |
| `RenCure/scripts/train_stage_b_ensemble.py` | 在全量 `978 + 717` 监督基因上训练 5 个随机种子（`42–46`）的 Stage B LoRA 翻译官（严格置零 `108 + 310` 掩码），对比 `Supervised_Ridge_978_to_717`，生成端到端 `2,113` 基因 5-seed 集成预测及 `310` 未收录纯肾基因零样本健康性校验 |
| `RenCure/scripts/run_ablations.py` | 运行完整的 6 项强制消融实验矩阵（`seed=42`）：Ablation-1（去孔板去偏）、Ablation-2（`P0_only` / `X0_only` / `X0+P0`）、Ablation-3（去 `L_cell_diff` + 高交互 L2）、Ablation-4（去 Step A2 域适应）、Ablation-5（汇总 Stage B 盲测对比）、Ablation-6（单调剂量门控 vs Concat / Fourier 及真实/合成剂量单调性检验） |
| `RenCure/scripts/summarize_results.py` | 整合阶段四全部表格、生成 3 张高分辨率诊断图（`outputs/figures/`）并输出定量总结报告 `RenCure/outputs/stage4_summary_report.md` |

### 4.2 `RenCure/src/` 支撑模块

| 模块路径 | 作用说明 |
| :--- | :--- |
| `RenCure/src/data/features.py` | 核心基因表读取、PROGENy-14 / CollecTRI 调控矩阵构建、向量化 ULM `t` 统计量计算、RDKit 20 维理化描述符计算及细胞内收缩孔板 DMSO 去偏函数 |
| `RenCure/src/data/dataset.py` | `MolFeatureStore` 显存/内存查表容器、`X0` 基因级标准化、训练集药物均值表构建，以及同药同剂量同时长跨细胞配对采样器（`CrossCellPairIndex`、`KidneyNonKidneyPairIndex`） |
| `RenCure/src/models/stage_a_trainer.py` | 可复用的 Step A1 / Step A2 训练循环、验证指标计算与批量推理函数（供 `train_stage_a.py` 与 `run_ablations.py` 共用） |
| `RenCure/src/models/{stage_a_core,losses,stage_b_translator}.py` | 轻量重导出模块，统一从 `RenCure/scripts/model.py` 导出对应类与函数，避免架构定义重复并保持向后兼容 |
| `RenCure/src/eval/metrics.py` | 阶段四评测指标库（978 基因指标、子集基因-基因/样本-样本相关性、跨细胞特异性及 5-seed 不确定性五分位校准曲线） |

---

## 5. 阶段四标准运行方式（单卡 GPU）

在 `/home/dongbiao/RenalPerturbNet/RenCure` 目录下使用 `renal_bench` 环境按顺序执行：

```bash
cd /home/dongbiao/RenalPerturbNet/RenCure
PY=/home/dongbiao/.conda/envs/renal_bench/bin/python

# 1. 构建 P0/RDKit 特征缓存与严格防泄漏切分
$PY scripts/prepare_data.py

# 2. 训练 Stage A 5-seed 模型（Exam 1 & Exam 2）
CUDA_VISIBLE_DEVICES=1 $PY scripts/train_stage_a.py --suites exam1 exam2 --seeds 42 43 44 45 46

# 3. 双考场 OOD 评估与 Exam 2 零泄漏基线重训对比
CUDA_VISIBLE_DEVICES=1 $PY scripts/eval_stage_a.py

# 4. Stage B 180 基因自掩码盲测验证
CUDA_VISIBLE_DEVICES=1 $PY scripts/train_stage_b_blind.py --batch_size 32 --grad_accum 2 --epochs 5

# 5. Stage B 全量 717 基因 5-seed 训练与 2,113 基因集成推理
CUDA_VISIBLE_DEVICES=1 $PY scripts/train_stage_b_ensemble.py --seeds 42 43 44 45 46

# 6. 运行 6 项强制消融矩阵
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_ablations.py

# 7. 生成最终汇总表、诊断图与总结报告
$PY scripts/summarize_results.py
```

主要输出结果位于 `RenCure/outputs/`：
- 总结报告：`RenCure/outputs/stage4_summary_report.md`
- 统计表格：`RenCure/outputs/tables/`
- 诊断图表：`RenCure/outputs/figures/`
- 模型权重：`RenCure/outputs/checkpoints/`

---

## 6. GitHub 仓库数据范围与复现说明

为满足 GitHub 单文件 `100 MB` 限制并聚焦核心复现流程，本仓库包含全部代码、配置、评估脚本、Notebook、统计表、图表、`splits/` 切分索引、`<100 MB` 的核心预处理数据/缓存，以及外部验证与注释所需的 6 个核心小文件（总计约 `458 MB`）；同时将两个略超 `100 MB` 的 `.npz` 核心文件经 `xz` 压缩后发布于 [GitHub Release (`v1.0-data`)](https://github.com/delect-aj/RenalPerturbNet/releases/tag/v1.0-data)。

- **已包含的 6 个外部验证与药物注释文件（约 `26 MB`）**：
  - `data/raw/human_kidney_perturb/GSE215254/GSE215254_423_DESEQ.xlsx`（`18.23 MB`：外部 2D/3D 肾小管类器官验证）
  - `data/raw/annotations/repurposing_drugs.txt`、`repurposing_samples.txt`（Drug Repurposing MOA 注释）
  - `data/raw/lincs2020_level3/compoundinfo_beta.txt`（`4.42 MB`：LINCS 化合物靶点/MOA 元信息）
  - `data/raw/human_kidney_perturb/S-RHER312/EUT128_RH3R-data-template-v0.3.xlsx`、`S-RHER313/EUT117_RH3R-data-template-v0.3.xlsx`（RPTEC 实验注释）
- **GitHub Release (`v1.0-data`) 压缩资产（下载解压即可运行 Stage 2/3/Stage B/推理）**：
  ```bash
  curl -L https://github.com/delect-aj/RenalPerturbNet/releases/download/v1.0-data/p0_shared978_cache.npz.xz -o RenCure/cache/p0_shared978_cache.npz.xz
  curl -L https://github.com/delect-aj/RenalPerturbNet/releases/download/v1.0-data/gtex_v8_full_2113.npz.xz -o data/processed/gse92743_gtex_paired/gtex_v8_full_2113.npz.xz
  xz -d RenCure/cache/p0_shared978_cache.npz.xz
  xz -d data/processed/gse92743_gtex_paired/gtex_v8_full_2113.npz.xz
  ```
- **已排除的原始与超大文件（本地服务器保留）**：
  - `data/raw/` 其余原始大文件（约 `104 GB`：LINCS 2020 Level 3 `.gctx`、GTEx/GSE92743 原始表达谱、RPTEC TempO-Seq 原始计数矩阵）
  - `data/processed/lincs_clean/lincs_*_{X0_l3_978,deltaX_978,deltaX_2113}.npy`（约 `7.0 GB`：LINCS 全量清洗矩阵）
  - `RenCure/outputs/checkpoints/`（约 `1.4 GB`：5-seed 训练权重）及 `exam2_stageA_preds.npz`（`126 MB`）、`results/benchmark/external/UniCure_stage/best_unicure_nonkidney.pt`（`242 MB`）
- **可直接基于仓库内文件复现的内容**：
  - **全部图表与评估报告**：`results/benchmark/benchmark_results_analysis.ipynb`、`results/rencure_evaluation/rencure_evaluation.ipynb`、`results/rencure_evaluation/fig3_interpretability.ipynb`、`results/rencure_evaluation/rencure_plots.py`、`results/rencure_evaluation/03_prepare_eval_tables.py` 等可直接读取仓库内的 `tables/`、`predictions/` 与核心处理数据。
  - **RPTEC / Stage B 配对校准与下游微调/评测**：结合上述 Release 解压的两个 `.npz` 文件即可运行 `RenCure/scripts/02b_train_stage_b_pretrain_calib.py`、`04_train_reverse_calibrator.py`、`07_train_stage2_rptec_transfer.py`、`08_eval_stage3_end2end_2112.py`、`09_eval_external_hptec_tubuloid.py`、`12_train_eval_stage3_fair_benchmark.py` 等。
  - **全量 LINCS 从头清洗与预训练**：如需从零重跑 `results/data_alignment/clean_lincs_data.py` 与 `RenCure/scripts/06_train_stage1_full_lincs.py`，需先准备 CMap LINCS 2020 Level 3 与 GTEx v8 原始数据至 `data/raw/`。
