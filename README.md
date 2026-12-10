# 基于分子指纹与 MLP 的药物扰动基因表达响应预测

给定药物分子结构，预测其在 **MCF7、10 µM、24 小时**条件下的 978 个基因响应。项目以小型科研实践为目标，完成了数据筛选、分子指纹构建、模型训练、基线比较、结果分析和三项优化对照。

当前结果：**Ridge 的测试 MSE、Pearson、Spearman 和 Precision@20 优于已测试的 MLP 版本；原始 MLP 的 MAE 低于 Ridge。** L2 和药物等权训练没有改善测试 MSE；缩小网络使验证 MSE 变差，未继续测试。

阅读入口：[实验报告](docs/experiment_report.md) · [统一实验表](results/metrics/experiment_summary.csv) · [环境版本](docs/environment_versions.txt)

## 1. 输入、输出和数据来源

| 项目 | 设置 |
|---|---|
| 数据集 | LINCS L1000，GEO GSE92742，Level 5 |
| 固定条件 | MCF7；药物浓度 10 µM；处理 24 小时 |
| 输入 | Morgan 分子指纹，radius=2、1024 位、包含已有手性信息 |
| 输出 | 978 个直接测量的 landmark 基因的 Level 5 标准化响应分数 |
| 一行样本 | 一条 Level 5 实验签名及其对应药物指纹 |

Level 5 是官方将重复实验的标准化响应加权合并后的数据。本项目选用的文件来自以同板样本群体为参照的处理流程。**预测目标不是原始表达量，也不是 log₂FC。** 正负数描述相对于该参照背景的响应方向，不直接表示加药组相对于未加药组的表达倍数。[数据层级说明](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92742)、[背景说明](https://clue.io/connectopedia/perturbagen_types_and_controls)。

L1000 的完整矩阵包含 12,328 个基因，其中 978 个直接测量，其余通过计算推断；本项目只使用前者。[基因范围说明](https://clue.io/connectopedia/l1000_gene_space)。

## 2. 数据规模与划分

先选择小分子药物处理 `trt_cp`，固定细胞系、原始数值剂量和处理时间，再使用 `distil_nsample >= 2`、`distil_cc_q75 >= 0.2` 筛选签名，去除缺失或不能解析的结构。最终保留 **3,824 条签名、3,122 个药物 ID、3,120 种 RDKit 结构表示**。

按 `rdkit_smiles` 分组，以随机种子 42 将不同结构按 80% / 10% / 10% 划分。同一种结构的全部签名进入同一集合。

| 集合 | 药物结构数 | 签名数 | 输入 X | 目标 Y |
|---|---:|---:|---|---|
| 训练集 | 2,496 | 3,099 | `(3099, 1024)` | `(3099, 978)` |
| 验证集 | 312 | 360 | `(360, 1024)` | `(360, 978)` |
| 测试集 | 312 | 365 | `(365, 1024)` | `(365, 978)` |

`X` 每列是一个指纹位置，`Y` 每列是一个固定基因；同一行的 X、Y 和样本清单必须对应。基因列顺序保存在 `data/processed/genes.tsv`。同一药物有多条签名时，其指纹在 X 中重复出现，对应不同实验响应。

## 3. 项目文件组织

```text
drug-perturbation-prediction/
├── AGENTS.md                    # 项目目标和指导方式
├── README.md                    # 项目入口、运行顺序和结果摘要
├── data/
│   ├── raw/lincs_gse92742/       # 下载的源文件和解压后的表达矩阵
│   ├── interim/                 # 筛选清单、结构、指纹和响应中间结果
│   └── processed/               # 最终 X、Y、样本清单和基因清单
├── notebooks/                   # 分段运行的数据处理、训练和分析
├── src/                         # 可复用的检查、预测和评价模块
├── tests/                       # 指标和结构最近邻等代码的检查
├── results/
│   ├── models/                  # 最佳模型参数、Ridge 和最近邻参考库
│   ├── predictions/             # 保存的预测矩阵
│   ├── metrics/                 # 训练历史、评价成绩和实验来源
│   ├── figures/                 # 训练曲线、结果比较和案例图
│   └── logs/                    # 数据下载日志
└── docs/                        # 实验报告、历史笔记和环境快照
```

## 4. 使用已有结果

本项目训练和复算使用远程服务器 CPU，PyTorch 设置 2 个线程。VS Code 通过 SSH 连接服务器，Notebook 内核选择 `drug-perturb`。

在服务器终端执行：

```bash
# 激活本项目使用的环境
conda activate drug-perturb

# 进入项目根目录，让相对路径和模块导入正确
cd /data2/home/yangyl/projects/drug-perturbation-prediction

# 查看实际使用的 Python 和 PyTorch
python -c "import sys, torch; print(sys.executable); print(torch.__version__)"

# 加载已保存的原始、L2 和药物等权 MLP，复算评价并更新统一实验表
python -m src.evaluate_mlp_variants

# 运行现有代码检查，不训练模型
python -m unittest discover -s tests
```

评价命令需要已经存在的 `data/processed/`、三个 MLP 最佳参数、训练历史、原始评价表和统一实验表。它同时核对历史成绩，保存逐签名、逐药物和两种平均方式的汇总结果。具体入口为 [evaluate_mlp_variants.py](src/evaluate_mlp_variants.py)。

当前环境为 Python 3.12.16、PyTorch 2.6.0+cu124。完整核心包版本见 [environment_versions.txt](docs/environment_versions.txt)。该文件记录实际版本，尚未作为从空白环境安装验证过的锁定文件使用。

## 5. 数据整理和原始模型训练顺序

下载入口是 [GSE92742](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92742)。表达文件为 `GSE92742_Broad_LINCS_Level5_COMPZ.MODZ_n473647x12328.gctx.gz`；元数据使用同一数据集的 `sig_info`、`sig_metrics`、`pert_info` 和 `gene_info` 压缩表。项目还保留 `cell_info` 和官方校验文件。

将这些文件放入 `data/raw/lincs_gse92742/`。表达文件需要解压为同名 `.gctx`；保留压缩包和解压文件合计约占 45 GB。

| 顺序 | 入口 | 完成什么 |
|---|---|---|
| 1 | [inspect_metadata.py](src/inspect_metadata.py) | 筛选 MCF7、24 h、10 µM 和质量指标，保存质控清单 |
| 2 | [match_drug_structures.ipynb](notebooks/match_drug_structures.ipynb) | 匹配 SMILES、检查结构、统一写法、生成指纹 |
| 3 | [extract_gene_responses.ipynb](notebooks/extract_gene_responses.ipynb) | 提取 978 个基因，配对 X/Y，按结构划分并保存数据 |
| 4 | [baseline_models.ipynb](notebooks/baseline_models.ipynb) | 计算 Zero、TrainMean 和 Ridge，按验证集选择 alpha |
| 5 | [train_mlp.ipynb](notebooks/train_mlp.ipynb) | 学习训练步骤，正式训练原始 MLP，评价并分析案例 |

第一次整理数据前，在项目根目录创建输出目录，再运行元数据脚本：

```bash
# 创建数据整理和模型训练需要的目录
mkdir -p data/raw/lincs_gse92742 data/interim data/processed results/models results/metrics results/figures

# 生成后续 Notebook 使用的质控清单
python src/inspect_metadata.py
```

Notebook 按单元格从上到下执行。`match_drug_structures.ipynb` 先运行到保存指纹和行对应表；其末尾的训练响应分布绘图依赖下一步生成的 `Y_train.npy`，需在第 3 步后返回执行。依赖已安装时可跳过 `%pip install` 单元格。

多个 Notebook 中的 `PROJECT_ROOT` 使用当前服务器的绝对路径；迁移项目时需修改。原始训练 Notebook 先演示单批更新和单轮训练，再重新初始化模型进行正式训练；正式结果以重新初始化后的多轮训练为准。

当前保存情况：原始 MLP、L2、小网络、药物等权训练及 Top20 评价代码均已保存在 `notebooks/train_mlp.ipynb` 中。现有参数的完整测试评价可由第 4 节命令复算；全部训练单元格从头顺序运行尚未重新核验。

## 6. 最近邻和相似度分析

在已有模型、划分和原始评价表齐备后，可以运行：

```bash
# 只用训练集建结构最近邻参考库，并评价固定的 1-NN 方法
python -m src.run_structure_nearest_neighbor

# 保持模型固定，分析测试药物与训练药物的相似程度和成绩的关系
python -m src.analyze_similarity
```

交互式说明分别在 [structure_nearest_neighbor.ipynb](notebooks/structure_nearest_neighbor.ipynb) 和 [similarity_analysis.ipynb](notebooks/similarity_analysis.ipynb)。

## 7. 主要结果

下表 MSE 均为按签名平均，越低越好。

| 方案 | 最佳验证 MSE | 测试 MSE |
|---|---:|---:|
| Zero | 1.8280 | 1.6883 |
| TrainMean | 1.7050 | 1.5884 |
| Ridge，alpha=100 | 1.5634 | **1.5209** |
| 结构最近邻 | 2.3495 | 2.3448 |
| 原始 MLP | 1.5313 | 1.5293 |
| MLP＋L2，λ=0.001 | 1.5283 | 1.5332 |
| 小网络 | 1.5674 | 未测试 |
| MLP＋药物等权 | **1.5257** | 1.5376 |

![固定数据划分下的测试成绩比较](results/figures/final_experiment_comparison.png)

MSE、MAE 越低越好，Pearson、Spearman 和 Precision@20 越高越好。相关系数先对每条签名的 978 个基因计算，再对签名取平均。Precision@20 比较真实与预测响应绝对值最大的 20 个基因，取交集数除以 20，再按药物结构平均。

完整定义、方向准确率、三项优化的解释和结果局限见 [实验报告](docs/experiment_report.md)。

## 8. 模型和结果入口

| 文件 | 内容 |
|---|---|
| [experiment_summary.csv](results/metrics/experiment_summary.csv) | 8 种方案的统一实验表，缺失项保留为空 |
| [experiment_summary_sources.json](results/metrics/experiment_summary_sources.json) | 指标定义和来源说明 |
| [mlp_variants_test_metrics.csv](results/metrics/mlp_variants_test_metrics.csv) | 三个已测试 MLP 的完整指标，分别按签名和药物平均 |
| [mlp_variants_evaluation_manifest.json](results/metrics/mlp_variants_evaluation_manifest.json) | 复算时的数据、模型文件指纹、软件版本及核对结果 |
| [mlp_best.pt](results/models/mlp_best.pt) | 原始 MLP，第 11 轮最佳参数 |
| [lambda_0.001.pt](results/models/mlp_l2/lambda_0.001.pt) | 验证集选择的 L2 MLP，第 48 轮参数 |
| [mlp_small_best.pt](results/models/mlp_small_best.pt) | 小网络，第 12 轮参数；未进行测试集评价 |
| [mlp_drug_weighted_best.pt](results/models/mlp_drug_weighted_best.pt) | 药物等权 MLP，第 10 轮参数 |
| [ridge_alpha_100.joblib](results/models/ridge_alpha_100.joblib) | 验证集选择的 Ridge 模型 |

这些 `.pt` 文件保存网络参数，加载时需要创建相同结构。各 MLP 都按验证集普通 MSE 保存最佳参数，文件对应最佳轮次而非停止训练的最后一轮。

项目目前的结论来自单次固定划分。完整结果以统一实验表和本次报告为准；[早期实践笔记](docs/project_notes.md) 保留当时的学习记录，其中的进度描述截至记录日期。
