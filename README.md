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
├── partition.json
└── true-modality.csv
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
└── before_clustering.pdf
```

#### 2.2.2 运行 discovery

如需开发期重新校准 ISODATA 阈值，可在所有 formal units 的 fingerprints 生成后运行：

```bash
python tools/discovery/search_isodata.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --results-root results
```

该命令读取当前 `fingerprints/standardized.csv` 与 `true-modality.csv`，输出到 `local/development/discovery_search/<dataset>/`。正式 pipeline 使用已冻结的 ISODATA 参数，通常不需要运行该步骤。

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
| `--clients-per-round`    | 正整数；UCI-HAR 默认常用`4`                         | 每轮客户端预算 B，可按实验设置调整。 |
| `--seed`                 | 整数，默认`101`                                     | 训练随机种子。   |
| `--eval-every`           | 非负整数，默认`5`                                   | 评估间隔。       |
| `--device`               | `auto`、`cpu`、`cuda`、`cuda:`、`mps`           | 运行设备。       |
| `--results-root`         | 默认`results`                                       | 结果根目录。     |
| `--save-checkpoint`      | flag，默认不启用                                    | 显式保存调试 checkpoint。 |

训练输出目录：

```text
results/training/<dataset>/clients_per_modality_<N>/B<B>/<unit>/<condition>/<fusion>/seed_<seed>/
```

主要输出：

```text
config.json
training_log.csv
posthoc_coverage.csv
convergence.csv
metrics_final.json
run_summary.json
```

如需调试或手动复查模型状态，可在训练命令中显式加入 `--save-checkpoint`，此时额外生成 `checkpoint_final.pt`。正式结果聚合默认不要求 checkpoint。

论文结果汇总直接读取正式运行的原始 artifact，不再需要训练聚合层或 checkpoint 评估层。

```bash
python mytools/paper-related/summary.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --clients-per-round 4 \
  --fusion mean \
  --methods random ours_isodata oracle
```

论文后处理工具拆分为 `convergence.py`、`discovery.py`、`target.py`、`summary.py`，每次统计一个指定数据集。完整用法见 `mytools/paper-related/README.md`。

### 2.4 正式脚本

完整 simple pipeline 顶层脚本：

```bash
bash mytools/runs/1partition.sh
bash mytools/runs/2-1discovery-build-fingerprints.sh
bash mytools/runs/2-2discovery-method.sh
bash mytools/runs/3training.sh
```

`mytools/runs/3training.sh` 在 training 段通过脚本内 `for m in ...` 扫描 B。默认 sweep 为：

| Dataset | `for m in ...` |
| --- | --- |
| UCI-HAR | `4 2 3` |
| MHEALTH | `8 4 5` |
| PAMAP2 | `6 3 4` |
| IEMOCAP | `6 3 4` |

自定义 training budget 时，直接修改对应数据集 training 段的 `for m in ...`；partition 和 discovery 不设置 B。

可选开发期 ISODATA 阈值搜索脚本：

```bash
bash mytools/runs/2-0discovery-search-isodata.sh
```

也可以按数据集提交串行 nohup 任务：

```bash
bash mytools/runs/nohup-datasets/uci_har.sh
bash mytools/runs/nohup-datasets/mhealth.sh
bash mytools/runs/nohup-datasets/pamap2.sh
bash mytools/runs/nohup-datasets/iemocap.sh
```

dataset-level nohup wrapper 也在 training 段使用对应的 `for m in ...`。这些 nohup wrapper 会按数据集串行执行预处理、划分、fingerprint、discovery method 和训练，不包含 `isodata-search`。
