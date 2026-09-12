# 复现指南

当前分支为 `v4ex/nod2d-stage3`。论文思想见 `paper-core.md`，写作参考见 `README.zh-CN.md`。

本仓库按三阶段复现：阶段 1 划分（partition）→ 阶段 2 发现（discovery）→ 阶段 3 训练（training）。论文图表从上述结果生成，写入 `results/paper-results/`，与 `results/partition/`、`results/discovery/`、`results/training/` 同级。新开一批正式训练前，先把旧的 `results/training/` 整树改名归档，新结果仍写入代码规定的 `results/training/`。

实验环境使用 conda 虚拟环境 `msl`。

```bash
conda activate msl
python -m pip install -r requirements.txt
```

数据默认放在：

```text
local/datasets/
├── UCI-HAR/
├── MHEALTH/
├── PAMAP2/
└── IEMOCAP/
```

## 1. 预处理（preprocessing）

UCI-HAR 与 MHEALTH 可直接划分。PAMAP2 与 IEMOCAP 先预处理：

```bash
python tools/preprocessing/prepare_pamap2.py --dataset-root ./local/datasets/PAMAP2

python tools/preprocessing/prepare_iemocap.py \
  --raw-root ./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release \
  --processed-root ./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1 \
  --cache-dir ./local/datasets/IEMOCAP/model_cache \
  --device auto
```

也可直接运行阶段 1 脚本（其中已包含上述命令）：

```bash
bash mytools/runs/1partition.sh
```

## 2. 阶段 1：客户端划分（client partition）

每个物理模态（physical modality）划分 10 个单模态客户端（unimodal client）。

```bash
bash mytools/runs/1partition.sh
```

输出：

```text
results/partition/<dataset>/clients_per_modality_10/<unit>/
├── partition.json
└── true-modality.csv
```

单位（unit）：UCI-HAR 为 `repeat_01`–`repeat_05`；MHEALTH / IEMOCAP 为 `fold_01`–`fold_05`；PAMAP2 为 `fold_01`–`fold_08`。

## 3. 阶段 2：指纹与模态发现（fingerprint and discovery）

先构建指纹（fingerprint）并保存客户端编码器（encoder）：

```bash
bash mytools/runs/2-1discovery-build-fingerprints.sh
```

再对 7 种发现方法（discovery method）聚类：

```bash
bash mytools/runs/2-2discovery-method.sh
```

正式方法：`isodata`、`kmeans_2`、`kmeans_3`、`kmeans_4`、`kmeans_5`、`auto_kmeans`、`gmm_bic`。

输出：

```text
results/discovery/<dataset>/clients_per_modality_10/<unit>/
├── fingerprints/standardized.csv
├── fingerprints/client_encoders/*.pt
└── methods/<method>/assignments.csv
```

ISODATA 阈值搜索（threshold search）仅开发用，正式复现不需要：

```bash
bash mytools/runs/2-0discovery-search-isodata.sh
```

## 4. 阶段 3：无端到端直连的分割学习（No-D2D Split Learning）

融合（fusion）固定为组注意力（group attention）：指纹原型条件化（prototype conditioning）→ 组内注意力（within-group attention）→ 组间注意力（across-group attention）。

统一设置：轮数（rounds）200，每轮步数（steps per round）1，种子（seed）101。评估在训练前（round 0）以及之后每 5 轮（5, 10, …, 200），使用 1 个固定客户端面板（client panel）。最终指标（final metric）复用第 200 轮评估，不再单独终评。收敛图从训练前画起。训练循环内不再在第 1 轮额外评测，以免评测插入改变后续 Dropout / GPU 随机状态。

每轮预算 B：

```text
uci_har : 2, 3, 4（主实验 B=2）
mhealth : 4, 5, 8（主实验 B=4）
pamap2  : 3, 4, 6（主实验 B=3）
iemocap : 3, 4, 6（主实验 B=3）
```

每个 B 比较 9 个条件（condition）：随机（random）、7 个发现变体的本文方法（ours）、预言机（oracle）。

完整训练（正式、串行，一卡一作业，保证 `system.csv` 计时不被并行抢占）：

```bash
DEVICE=cuda bash mytools/runs/3training.sh
```

不要用 `run-two-at-a-time.sh` 做这次基线。有多块 GPU 时再按卡拆开，每卡仍只跑一个 `train.py`。

单次示例（本文方法 / ISODATA）：

```bash
python experiments/training/train.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --scheduler ours \
  --discovery-method isodata \
  --clients-per-round 2 \
  --seed 101 \
  --eval-every 5 \
  --device auto \
  --results-root results
```

输出：

```text
results/training/<dataset>/clients_per_modality_10/B<B>/<unit>/<condition>/group_attention/seed_101/
├── config.json
├── training_log.csv
├── posthoc_coverage.csv
├── convergence.csv
├── system.csv
├── metrics_final.json
└── run_summary.json
```

阶段 3 脚本只读已有阶段 1 / 阶段 2 结果，不会重跑划分或发现。

## 5. 论文结果（paper results）

只读已有结果，生成表格与收敛曲线（convergence curve）：

```bash
bash mytools/runs/4paper.sh
```

覆盖已有输出：

```bash
OVERWRITE=1 bash mytools/runs/4paper.sh
```

输出：

```text
results/paper-results/<dataset>/clients_per_modality_10/B<B>/
├── tables/
└── figures/
```

## 6. 检查

```bash
conda activate msl
pytest tests/training/test_stage3_formal.py tests/training/test_stage3_skeleton.py tests/discovery/test_stage2_protocol.py tests/partition/test_build_partition.py tests/test_paper_results.py -q
```

已有 `results/partition/` 与 `results/discovery/` 可直接复用，不必重跑阶段 1 / 阶段 2。

历史 v3 结果已整体归档为 `results-v3ex/`（含当时的 `training-fusion/`）。慢融合（Python 循环）的中断半成品在 `results/training-server-fusion/`。当前代码（向量化融合，公式不变）写入 `results/training/`。
