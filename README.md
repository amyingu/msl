# MSL 代码库复现说明

## 1. 项目说明

本项目实现分布式多模态模型的训练框架。

### 1.1 环境准备

```bash
cd /home/shuang/myWorkspace/msl
conda activate msl
python -m pip install -r requirements.txt
```

### 1.2 数据集准备与下载路径

下载链接待补充。

## 2. 项目运行说明

所有命令默认在项目根目录执行。除 PAMAP2 与 IEMOCAP 预处理命令完整列出外，其余命令均以 UCI-HAR 数据集为例。

### 2.1 数据准备与划分

#### 2.1.1 数据集默认目录，预处理步骤

默认目录：

```text
local/datasets/
├── UCI-HAR/
├── MHEALTH/
├── PAMAP2/
└── IEMOCAP/
    ├── IEMOCAP_full/IEMOCAP_full_release/
    ├── processed/mfcc_mobilevit_xs_distilbert_v1/
    └── model_cache/
```

UCI-HAR 和 MHEALTH 不需要单独预处理；数据划分时直接读取默认目录下的原始文件。PAMAP2 需要先生成 subject 级滑窗缓存，IEMOCAP 需要先生成 frozen feature cache。

PAMAP2 完整命令示例：

```bash
python tools/preprocessing/prepare_pamap2.py \
  --dataset-root ./local/datasets/PAMAP2
```

生成 PAMAP2 滑窗缓存。

| 参数名           | 参数选值                  | 参数说明          |
| ---------------- | ------------------------- | ----------------- |
| `--dataset-root` | `./local/datasets/PAMAP2` | PAMAP2 原始目录。 |

IEMOCAP 完整命令示例：

```bash
python tools/preprocessing/prepare_iemocap.py \
  --raw-root ./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release \
  --processed-root ./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1 \
  --cache-dir ./local/datasets/IEMOCAP/model_cache \
  --device auto
```

生成 IEMOCAP 冻结特征。

| 参数名             | 参数选值                                                             | 参数说明           |
| ------------------ | -------------------------------------------------------------------- | ------------------ |
| `--raw-root`       | IEMOCAP full release 目录                                            | 原始数据目录。     |
| `--processed-root` | `./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1` | 特征缓存输出目录。 |
| `--cache-dir`      | `./local/datasets/IEMOCAP/model_cache`                               | 模型缓存目录。     |
| `--device`         | `auto`、`cpu`、`cuda`、`cuda:`、`mps`                            | 运行设备。         |

#### 2.1.2 数据划分

完整命令示例：

```bash
python experiments/partition/build.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --results-root results
```

生成单模态客户端划分。

| 参数名                   | 参数选值                                            | 参数说明               |
| ------------------------ | --------------------------------------------------- | ---------------------- |
| `--dataset`              | `uci_har`、`mhealth`、`pamap2`、`iemocap`           | 数据集名称。           |
| `--clients-per-modality` | 正整数，常用`10`                                    | 每个真实模态客户端数。 |
| `--unit`                 | UCI-HAR:`repeat_01` 至 `repeat_05`；MHEALTH和IEMOCAP: `fold_01`至`fold_05`; PAMAP2: `fold_01` 至 `fold_08` | 正式重复或折号。       |
| `--results-root`         | 默认`results`                                       | 结果根目录。           |

输出目录：

```text
results/partition/<dataset>/clients_per_modality_<N>/<unit>/
├── dataset_partition.json
├── client_meta.csv
├── train_clients/client_*.pt
└── test_multimodal.pt
```

### 2.2 模态簇发现

#### 2.2.1 准备 fingerprints

完整命令示例：

```bash
python experiments/discovery/build_fingerprints.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --results-root results
```

预训练并生成 fingerprints。

| 参数名                   | 参数选值                                            | 参数说明         |
| ------------------------ | --------------------------------------------------- | ---------------- |
| `--dataset`              | `uci_har`、`mhealth`、`pamap2`、`iemocap`           | 数据集名称。     |
| `--clients-per-modality` | 正整数，常用`10`                                    | 需匹配划分阶段。 |
| `--unit`                 | UCI-HAR:`repeat_01` 至 `repeat_05`；其余: `fold_XX` | 需匹配划分阶段。 |
| `--results-root`         | 默认`results`                                       | 结果根目录。     |

输出目录：

```text
results/discovery/<dataset>/clients_per_modality_<N>/<unit>/fingerprints/
├── raw.csv
├── standardized.csv
├── standardization.json
├── fingerprints.json
├── pca_coordinates.npy
├── before_clustering.png
├── before_clustering.pdf
└── client_encoders/client_*.pt
```

#### 2.2.2 运行 discovery

先准备 ISODATA 参数阈值。当前代码已在 `src/MSL/discovery/clustering/isodata.py` 冻结四个数据集的阈值；若需要重新搜索，必须先为该数据集所有正式 unit 生成 fingerprints。

完整命令示例：

```bash
python tools/discovery/search_isodata.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --results-root results
```

搜索 ISODATA 阈值。

| 参数名                   | 参数选值                                  | 参数说明              |
| ------------------------ | ----------------------------------------- | --------------------- |
| `--dataset`              | `uci_har`、`mhealth`、`pamap2`、`iemocap` | 数据集名称。          |
| `--clients-per-modality` | 正整数，常用`10`                          | 需匹配 fingerprints。 |
| `--results-root`         | 默认`results`                             | 结果根目录。          |

正式 discovery 完整命令示例：

```bash
python experiments/discovery/discover.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --method isodata \
  --results-root results
```

生成模态簇分配。

| 参数名                   | 参数选值                                                                            | 参数说明              |
| ------------------------ | ----------------------------------------------------------------------------------- | --------------------- |
| `--dataset`              | `uci_har`、`mhealth`、`pamap2`、`iemocap`                                           | 数据集名称。          |
| `--clients-per-modality` | 正整数，常用`10`                                                                    | 需匹配 fingerprints。 |
| `--unit`                 | UCI-HAR:`repeat_01` 至 `repeat_05`；其余: `fold_XX`                                 | 需匹配 fingerprints。 |
| `--method`               | `isodata`、`kmeans_2`、`kmeans_3`、`kmeans_4`、`kmeans_5`、`auto_kmeans`、`gmm_bic` | 聚类方法。            |
| `--results-root`         | 默认`results`                                                                       | 结果根目录。          |

输出目录：

```text
results/discovery/<dataset>/clients_per_modality_<N>/<unit>/methods/<method>/
├── assignments.csv
├── discovery.json
├── after_clustering.png
└── after_clustering.pdf
```

其中 `assignments.csv` 是 `scheduler=ours` 的训练输入，内容固定为 `client_id,pred_cluster`。

### 2.3 no-d2d Training

#### 2.3.1 正式训练

RandomSL 完整命令示例：

```bash
python experiments/training/train.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --scheduler random \
  --fusion mean \
  --clients-per-round 4 \
  --seed 101 \
  --eval-every 5 \
  --device auto \
  --results-root results
```

运行 RandomSL 基线。

Ours 完整命令示例：

```bash
python experiments/training/train.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --scheduler ours \
  --discovery-method isodata \
  --fusion mean \
  --clients-per-round 4 \
  --seed 101 \
  --eval-every 5 \
  --device auto \
  --results-root results
```

运行本文方法。

Oracle 完整命令示例：

```bash
python experiments/training/train.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --scheduler oracle \
  --fusion mean \
  --clients-per-round 4 \
  --seed 101 \
  --eval-every 5 \
  --device auto \
  --results-root results
```

运行 Oracle 上界。

| 参数名                   | 参数选值                                            | 参数说明         |
| ------------------------ | --------------------------------------------------- | ---------------- |
| `--dataset`              | `uci_har`、`mhealth`、`pamap2`、`iemocap`           | 数据集名称。     |
| `--clients-per-modality` | 正整数，常用`10`                                    | 需匹配前两阶段。 |
| `--unit`                 | UCI-HAR:`repeat_01` 至 `repeat_05`；其余: `fold_XX` | 正式重复或折号。 |
| `--scheduler`            | `random`、`ours`、`oracle`                          | 客户端调度方式。 |
| `--discovery-method`     | discovery 方法；仅`ours` 需要                       | 模态簇来源。     |
| `--fusion`               | `mean`、`attention`、`deepsets`、`set_transformer`  | 服务器融合模块。 |
| `--clients-per-round`    | 正整数；UCI-HAR 常用`4`                             | 每轮客户端预算。 |
| `--seed`                 | 整数，默认`101`                                     | 训练随机种子。   |
| `--eval-every`           | 非负整数，默认`5`                                   | 评估间隔。       |
| `--device`               | `auto`、`cpu`、`cuda`、`cuda:`、`mps`           | 运行设备。       |
| `--results-root`         | 默认`results`                                       | 结果根目录。     |

训练输出目录：

```text
results/training/<dataset>/clients_per_modality_<N>/<unit>/<condition>/<fusion>/seed_<seed>/
```

主要输出：

```text
config.json
training_log.csv
posthoc_coverage.csv
convergence.csv
metrics_final.json
run_summary.json
checkpoint_final.pt
```

#### 2.3.2 其他评估运行

最终 checkpoint 评估完整命令示例：

```bash
python experiments/training/evaluate.py \
  --checkpoint results/training/uci_har/clients_per_modality_10/repeat_01/ours_isodata/mean/seed_101/checkpoint_final.pt \
  --device auto
```

复评最终 checkpoint。

| 参数名            | 参数选值                                  | 参数说明            |
| ----------------- | ----------------------------------------- | ------------------- |
| `--checkpoint`    | `checkpoint_final.pt` 路径                | 待评估 checkpoint。 |
| `--test-artifact` | 可选`test_multimodal.pt` 路径             | 覆盖测试集路径。    |
| `--output-json`   | 可选 JSON 路径                            | 写出评估指标。      |
| `--device`        | `auto`、`cpu`、`cuda`、`cuda:`、`mps` | 运行设备。          |

数据集级聚合完整命令示例：

```bash
python experiments/training/aggregate.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --fusion mean \
  --clients-per-round 4 \
  --results-root results
```

聚合正式训练结果。

| 参数名                   | 参数选值                                           | 参数说明         |
| ------------------------ | -------------------------------------------------- | ---------------- |
| `--dataset`              | `uci_har`、`mhealth`、`pamap2`、`iemocap`          | 数据集名称。     |
| `--clients-per-modality` | 正整数，常用`10`                                   | 需匹配训练。     |
| `--fusion`               | `mean`、`attention`、`deepsets`、`set_transformer` | 融合模块。       |
| `--clients-per-round`    | 正整数；UCI-HAR 常用`4`                            | 每轮客户端预算。 |
| `--results-root`         | 默认`results`                                      | 结果根目录。     |
| `--experiment-name`      | 可选目录名                                         | 聚合输出名。     |
| `--condition`            | 可重复；默认`random`、`ours_isodata`、`oracle`     | 聚合条件。       |
| `--allow-incomplete`     | flag                                               | 允许缺失 unit。  |

收敛分析完整命令示例：

```bash
python experiments/training/analyze_convergence.py \
  --curve random results/training/uci_har/clients_per_modality_10/repeat_01/random/mean/seed_101/convergence.csv \
  --curve ours_isodata results/training/uci_har/clients_per_modality_10/repeat_01/ours_isodata/mean/seed_101/convergence.csv \
  --oracle-final-metrics results/training/uci_har/clients_per_modality_10/repeat_01/oracle/mean/seed_101/metrics_final.json \
  --output-csv results/training/uci_har/clients_per_modality_10/repeat_01/convergence_targets.csv \
  --output-json results/training/uci_har/clients_per_modality_10/repeat_01/convergence_targets.json
```

分析达到 Oracle 比例。

| 参数名                   | 参数选值                   | 参数说明         |
| ------------------------ | -------------------------- | ---------------- |
| `--curve`                | `METHOD CSV`，可重复       | 输入收敛曲线。   |
| `--oracle-final-metrics` | Oracle`metrics_final.json` | 目标上界来源。   |
| `--output-csv`           | CSV 输出路径               | 写出表格结果。   |
| `--output-json`          | JSON 输出路径              | 写出 JSON 结果。 |

