# 一、数据准备与划分运行步骤

## 1. 进入环境

```bash
cd /home/shuang/myWorkspace/semantic_split_multimodal
conda activate mpsl
```

## 2. 预处理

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
  --device cuda
```

## 3. 数据划分

UCI-HAR：unit [repeat_01……repeat_05]

```bash
python experiments/partition/build.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --results-root results
```

MHEALTH：unit [fold_01……fold_05]

```bash
python experiments/partition/build.py \
  --dataset mhealth \
  --clients-per-modality 10 \
  --unit fold_01 \
  --results-root results
```

PAMAP2：unit [fold_01……fold_08]

```bash
python experiments/partition/build.py \
  --dataset pamap2 \
  --clients-per-modality 10 \
  --unit fold_01 \
  --results-root results
```

IEMOCAP：unit [fold_01……fold_05]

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
