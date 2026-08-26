# 1. 数据准备与划分

本文档只记录当前仓库的数据准备和第一阶段数据划分运行方式。所有命令默认在项目根目录执行，并使用 `mpsl` 环境。

当前步骤的有效代码只保留在 `experiments/partition/`、`src/MSL/partition/`、`src/MSL/preprocessing/` 和 `tools/preprocessing/`。根目录 `code/` 下的内容仅作为后续参考保留，不参与当前实验框架。

```bash
cd /home/shuang/myWorkspace/semantic_split_multimodal
conda activate mpsl
```

可先确认当前环境：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## 1.1 数据目录

默认数据目录如下：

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

UCI-HAR 和 MHEALTH 的数据划分直接读取当前数据目录，不需要单独运行预处理命令。PAMAP2 和 IEMOCAP 需要先生成可复用缓存，再执行数据划分。

## 1.2 PAMAP2 预处理

PAMAP2 预处理入口：

```bash
python tools/preprocessing/prepare_pamap2.py \
  --dataset-root ./local/datasets/PAMAP2
```

常用输出为：

```text
local/datasets/PAMAP2/processed/window_cache/sensor_type_w200_s100_purity0p6_dropother/
├── subject101.pt
├── ...
└── subject109.pt
```

参数取值范围：

| 参数 | 取值范围 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--dataset-root` | 可读取的 PAMAP2 数据集根目录 | `./local/datasets/PAMAP2` | 应包含当前读取器需要的 PAMAP2 原始文件结构。 |

## 1.3 IEMOCAP 预处理

IEMOCAP 预处理入口：

```bash
python tools/preprocessing/prepare_iemocap.py \
  --raw-root ./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release \
  --processed-root ./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1 \
  --cache-dir ./local/datasets/IEMOCAP/model_cache \
  --device cuda
```

输出缓存为：

```text
local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1/
├── manifest.json
├── audio.pt
├── video.pt
└── text.pt
```

参数取值范围：

| 参数 | 取值范围 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--raw-root` | 可读取的 IEMOCAP 原始数据根目录 | `./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release` | 读取会话、音频、文本和视频原始文件。 |
| `--processed-root` | 可写目录 | `./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1` | 写入冻结特征缓存。 |
| `--cache-dir` | 可写目录 | `./local/datasets/IEMOCAP/model_cache` | 预训练模型缓存目录。 |
| `--steps` | `manifest`、`audio`、`text`、`video` 的任意非空子集 | 全部步骤 | 只运行指定预处理步骤。 |
| `--device` | `cpu`、`cuda`、`cuda:<编号>` | `cuda` | IEMOCAP 特征抽取设备。 |
| `--text-batch-size` | 正整数 | `32` | 文本特征批量大小。 |
| `--max-audio-frames` | 正整数 | `1200` | 音频特征最大帧数。 |
| `--max-text-tokens` | 正整数 | `64` | 文本最大词元数。 |
| `--video-frames` | 正整数 | `16` | 每个样本抽取的视频帧数。 |
| `--no-resume` | 开关参数 | 关闭 | 指定后不复用已有中间结果。 |

## 1.4 数据划分统一入口

所有数据集使用同一个数据划分命令入口：

```bash
python experiments/partition/build.py \
  --dataset <dataset> \
  --clients-per-modality <N> \
  --unit <unit> \
  --results-root results
```

参数取值范围：

| 参数 | 取值范围 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--dataset` | `uci_har`、`mhealth`、`pamap2`、`iemocap` | 必填 | 选择数据集。 |
| `--clients-per-modality` | 正整数 | 必填 | 每个物理模态划分的客户端数量；正式主设置使用 `10`。 |
| `--unit` | 见下表 | 必填 | 指定 repeat 或 fold。 |
| `--results-root` | 可写目录 | `results` | 数据划分产物根目录。 |

`--unit` 取值范围：

| 数据集 | `--unit` 取值 |
| --- | --- |
| `uci_har` | `repeat_01`、`repeat_02`、`repeat_03`、`repeat_04`、`repeat_05` |
| `mhealth` | `fold_01`、`fold_02`、`fold_03`、`fold_04`、`fold_05` |
| `pamap2` | `fold_01`、`fold_02`、`fold_03`、`fold_04`、`fold_05`、`fold_06`、`fold_07`、`fold_08` |
| `iemocap` | `fold_01`、`fold_02`、`fold_03`、`fold_04`、`fold_05` |

## 1.5 每个数据集的数据划分命令示例

UCI-HAR：

```bash
python experiments/partition/build.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --results-root results
```

MHEALTH：

```bash
python experiments/partition/build.py \
  --dataset mhealth \
  --clients-per-modality 10 \
  --unit fold_01 \
  --results-root results
```

PAMAP2：

```bash
python experiments/partition/build.py \
  --dataset pamap2 \
  --clients-per-modality 10 \
  --unit fold_01 \
  --results-root results
```

IEMOCAP：

```bash
python experiments/partition/build.py \
  --dataset iemocap \
  --clients-per-modality 10 \
  --unit fold_01 \
  --results-root results
```

## 1.6 数据划分输出

数据划分输出目录格式：

```text
results/partition/<dataset>/clients_per_modality_<N>/<unit>/
├── dataset_partition.json
├── client_meta.csv
├── train_clients/
│   ├── client_000.pt
│   └── ...
└── test_multimodal.pt
```

如果目标数据划分叶目录已存在且非空，脚本会拒绝覆盖；如需重跑，应先确认旧结果用途，再手动处理对应目录。

# 2. Stage 2 Unknown-Modality Discovery

Stage 2 读取已经冻结的 Stage 1 partition 产物，不重新生成数据划分。该阶段先对每个 unimodal client 独立进行 supervised encoder pretraining，再生成 `class_centroid_distance` fingerprint，随后对标准化 fingerprint 进行 unknown-modality clustering。

## 2.1 生成 fingerprints

```bash
python experiments/discovery/build_fingerprints.py \
  --dataset pamap2 \
  --clients-per-modality 10 \
  --unit fold_03 \
  --results-root results
```

该命令读取：

```text
results/partition/<dataset>/clients_per_modality_<N>/<unit>/
```

并写入：

```text
results/discovery/<dataset>/clients_per_modality_<N>/<unit>/fingerprints/
├── raw.csv
├── standardized.csv
├── before_clustering.png
├── before_clustering.pdf
└── client_encoders/
```

## 2.2 运行 discovery

```bash
python experiments/discovery/discover.py \
  --dataset pamap2 \
  --clients-per-modality 10 \
  --unit fold_03 \
  --method auto_kmeans \
  --results-root results
```

正式 `--method` 只允许：

```text
isodata
kmeans_2
kmeans_3
kmeans_4
kmeans_5
auto_kmeans
gmm_bic
```

输出：

```text
results/discovery/<dataset>/clients_per_modality_<N>/<unit>/methods/<method>/
├── assignments.csv
├── discovery.json
├── after_clustering.png
└── after_clustering.pdf
```

`assignments.csv` 是 Stage 3 的输入接口，只包含：

```text
client_id,pred_cluster
```

## 2.3 重要约束

- `build_fingerprints.py` 只消费冻结的 Stage 1 partition。
- clustering 输入只包含 client IDs 和标准化后的 `class_centroid_distance` fingerprint matrix。
- hidden modality truth 和 true Q 不参与 fingerprint generation 或 clustering，只用于最后的 post-hoc metrics。
- ISODATA threshold search 属于 development-only 流程，不写入正式 `results/discovery/`。
- formal ISODATA 参数必须在人工检查 development search 结果后冻结；未冻结前正式 `--method isodata` 会清晰失败。

## 2.4 Development-only ISODATA threshold search

该命令只用于离线开发阶段搜索 ISODATA 阈值，不是正式实验步骤：

```bash
python tools/discovery/search_isodata.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --results-root results
```

运行前必须已经为该数据集的所有 formal units 生成 fingerprints。该工具只读取：

```text
results/discovery/<dataset>/clients_per_modality_<N>/<unit>/fingerprints/standardized.csv
results/partition/<dataset>/clients_per_modality_<N>/<unit>/train_clients/client_*.pt
```

它搜索 `split_std_threshold`、`merge_center_distance_threshold`、`split_gamma`。selection 使用 development-unit silhouette 做 unsupervised dataset-level selection；training-side hidden truth 只用于 selected config 之后的 post-hoc diagnostic，并写入：

```text
local/development/discovery_search/<dataset>/
├── search_candidates.csv
├── selected_config.json
├── search_protocol.json
└── posthoc_development_summary.json
```

该工具不会自动修改 formal ISODATA 参数。`selected_config.json` 中的 dataset-level config 必须经过人工检查，并显式冻结后，才能用于正式 ISODATA runs。
