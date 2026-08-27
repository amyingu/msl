# 1. 数据准备与划分

本文档记录当前仓库的数据准备、Stage 1 数据划分、Stage 2 discovery 和 Stage 3 training 运行方式。所有命令默认在项目根目录执行，并使用 `msl` 环境。

当前步骤的有效代码只保留在 `experiments/partition/`、`src/MSL/partition/`、`src/MSL/preprocessing/` 和 `tools/preprocessing/`。根目录 `code/` 下的内容仅作为后续参考保留，不参与当前实验框架。

```bash
cd /home/shuang/myWorkspace/msl
conda activate msl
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

# 3. Stage 3 No-D2D Training

Stage 3 训练 No-D2D distributed multimodal Split Learning learner。训练阶段使用 distributed unimodal clients，经 scheduler 选择固定预算客户端，再进行 common-label weak multimodal binding、Split Learning cut/gradient return 和 server set fusion。训练 batch 是 weak/pseudo multimodal sets，不是 naturally paired training；formal test 使用 Stage 1 保存的 naturally paired `test_multimodal.pt`。

## 3.1 正式数据单元

| 数据集 | `--unit` 取值 |
| --- | --- |
| `uci_har` | `repeat_01`、`repeat_02`、`repeat_03`、`repeat_04`、`repeat_05` |
| `mhealth` | `fold_01`、`fold_02`、`fold_03`、`fold_04`、`fold_05` |
| `pamap2` | `fold_01`、`fold_02`、`fold_03`、`fold_04`、`fold_05`、`fold_06`、`fold_07`、`fold_08` |
| `iemocap` | `fold_01`、`fold_02`、`fold_03`、`fold_04`、`fold_05` |

正式主设置使用 `--clients-per-modality 10`，但 CLI 继续允许其他正整数。

## 3.2 RandomSL 训练命令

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

## 3.3 Ours 训练命令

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

Ours 只读取 `assignments.csv` 的 `client_id,pred_cluster` 用于 scheduling。`pred_cluster` 不用于 binding、fusion slot、projection ownership、classifier 或 test routing。

## 3.4 Oracle 训练命令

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

Oracle 只作为 upper bound，不是 unknown-modality 方法。

## 3.5 训练 CLI 参数

| 参数 | 取值范围 | 默认值 | 正式建议 |
| --- | --- | --- | --- |
| `--dataset` | `uci_har`、`mhealth`、`pamap2`、`iemocap` | 必填 | 按实验数据集选择 |
| `--clients-per-modality` | 正整数 | 必填 | `10` |
| `--unit` | 见正式数据单元表 | 必填 | 每个 formal unit 跑一条 trajectory |
| `--scheduler` | `random`、`ours`、`oracle` | 必填 | 三种条件都跑 |
| `--discovery-method` | `isodata`、`kmeans_2`、`kmeans_3`、`kmeans_4`、`kmeans_5`、`auto_kmeans`、`gmm_bic` | 无 | 仅 `--scheduler ours` 使用 |
| `--fusion` | `mean`、`attention`、`deepsets`、`set_transformer` | 必填 | 第一版主结果可用 `mean` |
| `--clients-per-round` | 正整数 | `8` | 主设置 `8` |
| `--seed` | 整数 | `101` | 主设置 `101`，每个 unit 一条 trajectory |
| `--eval-every` | 大于等于 0 的整数 | `5` | `5`；`0` 表示只保留 final evaluation |
| `--device` | `auto`、`cpu`、`cuda`、`cuda:<编号>`、`mps` | `auto` | `auto` |
| `--results-root` | 可写目录 | `results` | `results` |

`auto` device resolver 顺序为 CUDA、MPS、CPU。Random 和 Oracle 传入 `--discovery-method` 会 fail-fast；Ours 不传 `--discovery-method` 会 fail-fast。

## 3.6 Fusion 选择

`mean`、`attention`、`deepsets`、`set_transformer` 都使用同一 Stage3 server topology：shared projection、permutation-invariant fusion、shared backbone、classifier。训练和 paired test 使用相同 fusion type 和训练后的参数；没有 cluster-specific fusion。

## 3.7 单次训练输出

输出目录格式：

```text
results/training/<dataset>/clients_per_modality_<N>/<unit>/<condition>/<fusion>/seed_<seed>/
```

`condition` 命名：

```text
random
oracle
ours_<discovery_method>
```

正式成功 run 至少包含：

```text
config.json
training_log.csv
posthoc_coverage.csv
convergence.csv
metrics_final.json
run_summary.json
checkpoint_final.pt
```

当 `--eval-every > 0` 时，还会生成 derived PNG：

```text
convergence_accuracy.png
convergence_macro_f1.png
convergence_weighted_f1.png
```

`convergence.csv` 使用 `cumulative_training_seconds` 表示不包含 diagnostic paired evaluation 的累计训练时间。`--eval-every 0` 关闭 intermediate evaluation，但训练结束仍写入 final evaluation row。

## 3.8 单独 paired evaluation

```bash
PYTHONPATH=src conda run -n msl python experiments/training/evaluate.py \
  --checkpoint <path/to/checkpoint_final.pt> \
  --device auto
```

`checkpoint_final.pt` 是 round-200 final learner。评估会重建相同 fusion type，加载训练后的 client encoders 和 server 参数，并在 naturally paired `test_multimodal.pt` 上计算 `accuracy`、`macro_f1`、`weighted_f1`。

## 3.9 Dataset-level aggregation

正式聚合命令：

```bash
PYTHONPATH=src conda run -n msl python experiments/training/aggregate.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --fusion mean \
  --clients-per-round 8 \
  --results-root results
```

默认输出目录：

```text
results/training/<dataset>/clients_per_modality_<N>/_aggregate/scheduler_comparison_<fusion>_B<clients_per_round>/
```

正式聚合默认要求所有 formal units 和默认 conditions `random`、`ours_isodata`、`oracle` 都存在，并且只接收 `metrics_final.json` 中 `training_completed=true` 且 `round=200` 的结果。debug 时可显式使用 `--allow-incomplete`，正式结果不推荐。

聚合输出：

```text
final_metrics_summary.csv
convergence_summary.csv
target_per_unit.csv
target_summary.csv
coverage_summary.csv
aggregate_manifest.json
```

target protocol 固定为 `macro_f1`，target ratios 为 `0.60`、`0.75`、`0.90`。每个 unit 的 target 定义为：

```text
target_value = target_ratio * Oracle_final_macro_f1_of_same_unit
```

target crossing 使用 first crossing；target time 使用 `cumulative_training_seconds`，不包含 diagnostic evaluation 时间。未达到 target 的 unit 在 `target_per_unit.csv` 中 `first_round` 和 `training_time_seconds` 为空，不会强行记为 round 200。

## 3.10 独立 convergence analysis

如果只需要对少量 curves 做 Oracle-relative target analysis，可以使用：

```bash
PYTHONPATH=src conda run -n msl python experiments/training/analyze_convergence.py \
  --curve ours <path/to/ours/convergence.csv> \
  --oracle-final-metrics <path/to/oracle/metrics_final.json> \
  --output-csv <path/to/target_analysis.csv> \
  --output-json <path/to/target_analysis.json>
```

该入口默认 target ratios 同样是 `0.60`、`0.75`、`0.90`，target metric 是 `macro_f1`。
