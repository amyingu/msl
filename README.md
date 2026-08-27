# 一、数据准备与划分运行步骤

## 1. 进入环境

```bash
cd /home/shuang/myWorkspace/msl
conda activate msl
```

## 2. 数据集预处理

UCI-HAR 和 MHEALTH 不需要单独运行预处理命令，数据划分时直接读取 `local/datasets/` 下的数据。

PAMAP2：

```bash
python tools/preprocessing/prepare_pamap2.py \
  --dataset-root ./local/datasets/PAMAP2
```

IEMOCAP：

```bash
python tools/preprocessing/prepare_iemocap.py \
  --raw-root ./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release \
  --processed-root ./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1 \
  --cache-dir ./local/datasets/IEMOCAP/model_cache \
  --device auto
```

## 3. 数据划分

UCI-HAR：

unit取值：repeat_01……repeat_05

```bash
python experiments/partition/build.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --results-root results
```

MHEALTH：

unit取值：fold_01……fold_05

```bash
python experiments/partition/build.py \
  --dataset mhealth \
  --clients-per-modality 10 \
  --unit fold_01 \
  --results-root results
```

PAMAP2：

unit取值：fold_01……fold_08

```bash
python experiments/partition/build.py \
  --dataset pamap2 \
  --clients-per-modality 10 \
  --unit fold_01 \
  --results-root results
```

IEMOCAP：

unit取值：fold_01……fold_05

```bash
python experiments/partition/build.py \
  --dataset iemocap \
  --clients-per-modality 10 \
  --unit fold_01 \
  --results-root results
```

## 4. 输出位置

```text
results/partition/<dataset>/clients_per_modality_<N>/<unit>/
├── dataset_partition.json
├── client_meta.csv
├── train_clients/
└── test_multimodal.pt
```

# 二、Unknown-Modality Discovery

Stage 2 读取已经冻结的 Stage 1 partition 产物，不重新生成数据划分。该阶段先对每个 unimodal client 独立进行 supervised encoder pretraining，再生成 `class_centroid_distance` fingerprint，随后对标准化 fingerprint 进行 unknown-modality clustering。

## 2.1 生成 fingerprints

CLI参数中：dataset及其unit同数据划分部分的选值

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

# 三、Stage 3 No-D2D Training

完整 Stage 3 参数表、输出 schema 和 aggregation 说明见 `README.zh-CN.md`。常用训练入口如下。

RandomSL：

```bash
PYTHONPATH=src conda run -n msl python experiments/training/train.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --scheduler random \
  --fusion mean \
  --clients-per-round 8 \
  --seed 101 \
  --eval-every 5 \
  --device auto \
  --results-root results
```

Ours：

```bash
PYTHONPATH=src conda run -n msl python experiments/training/train.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --scheduler ours \
  --discovery-method isodata \
  --fusion mean \
  --clients-per-round 8 \
  --seed 101 \
  --eval-every 5 \
  --device auto \
  --results-root results
```

Oracle upper bound：

```bash
PYTHONPATH=src conda run -n msl python experiments/training/train.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --scheduler oracle \
  --fusion mean \
  --clients-per-round 8 \
  --seed 101 \
  --eval-every 5 \
  --device auto \
  --results-root results
```

单独 paired evaluation：

```bash
PYTHONPATH=src conda run -n msl python experiments/training/evaluate.py \
  --checkpoint <path/to/checkpoint_final.pt> \
  --device auto
```

Dataset-level aggregation：

```bash
PYTHONPATH=src conda run -n msl python experiments/training/aggregate.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --fusion mean \
  --clients-per-round 8 \
  --results-root results
```

Stage 3 target ratios 固定为 `0.60`、`0.75`、`0.90`，target metric 为 `macro_f1`，并按每个 unit 的 Oracle final macro-F1 归一化。
