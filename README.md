# MSL 代码库复现说明

本仓库当前 active branch 为 `V3ex/formal-nod2d`。Stage1/Stage2 负责构建单模态客户端、预训练 encoder、提取 fingerprint 并完成 unknown-modality discovery；Stage3 负责 No-D2D Split Learning 训练与 naturally paired multimodal evaluation。

正式 Stage3 协议见 `FORMAL_STAGE3_PROTOCOL.md`，当前协议版本为 `stage3_no_d2d_formal_v3`。

## 1. 环境

```bash
cd /home/shuang/myWorkspace/msl
conda activate msl
python -m pip install -r requirements.txt
```

默认数据目录：

```text
local/datasets/
├── UCI-HAR/
├── MHEALTH/
├── PAMAP2/
└── IEMOCAP/
```

PAMAP2 和 IEMOCAP 需要先运行对应 preprocessing；UCI-HAR 和 MHEALTH 可直接由 partition stage 读取。

## 2. Stage1：partition

单次示例：

```bash
python experiments/partition/build.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --results-root results
```

输出：

```text
results/partition/<dataset>/clients_per_modality_<N>/<unit>/
├── partition.json
└── true-modality.csv
```

批量运行：

```bash
bash mytools/runs/1partition.sh
```

## 3. Stage2：fingerprint 与 discovery

### 3.1 构建 fingerprint

```bash
python experiments/discovery/build_fingerprints.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --results-root results
```

该阶段会执行客户端本地 supervised pretraining，保存 Stage2 client encoder checkpoint，并输出 raw / standardized fingerprint。

批量运行：

```bash
bash mytools/runs/2-1discovery-build-fingerprints.sh
```

### 3.2 discovery

```bash
python experiments/discovery/discover.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --method isodata \
  --results-root results
```

正式 methods：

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
└── after_clustering.pdf
```

其中 `assignments.csv` 的 `pred_cluster` 同时用于 Stage3 Ours 的 group-aware scheduling 和 group-aware fusion identity。

批量运行：

```bash
bash mytools/runs/2-2discovery-method.sh
```

可选 development-only ISODATA threshold search：

```bash
bash mytools/runs/2-0discovery-search-isodata.sh
```

## 4. Stage3：No-D2D Split Learning

### 4.1 默认正式 fusion

当前正式 fusion 为：

```text
group_attention
```

它在 `stage3_no_d2d_formal_v3` 中表示：

```text
client encoder
-> shared projection
-> fingerprint prototype conditioning
-> within-group attention
-> across-group attention
-> shared backbone
-> classifier
```

默认不包含 global client-token attention branch。

Stage3 client encoders 从 Stage2 pretrained checkpoints 初始化，并继续在 Split Learning 中 fine-tune；Stage1/Stage2 artifacts 不会因 Stage3 fusion 改动而重新生成。

### 4.2 单次训练

Random：

```bash
python experiments/training/train.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --scheduler random \
  --clients-per-round 2 \
  --seed 101 \
  --eval-every 5 \
  --device auto \
  --results-root results
```

Ours：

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

Oracle：

```bash
python experiments/training/train.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --scheduler oracle \
  --clients-per-round 2 \
  --seed 101 \
  --eval-every 5 \
  --device auto \
  --results-root results
```

`train.py` 不提供通用 `--fusion` 参数。正式默认固定为 `group_attention`。

### 4.3 恢复此前 global + group fusion

如果需要恢复修改前的 Stage3 fusion，加入：

```text
--global-client-attention
```

例如：

```bash
python experiments/training/train.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --unit repeat_01 \
  --scheduler ours \
  --discovery-method isodata \
  --clients-per-round 2 \
  --global-client-attention \
  --device auto \
  --results-root results
```

该配置名为 `group_attention_global`，结构为：

```text
global client attention branch
+
within-group -> across-group branch
-> concat -> combine MLP
```

输出目录自动区分：

```text
.../group_attention/seed_101/          # 默认，无 global client attention
.../group_attention_global/seed_101/   # 恢复旧 fusion
```

训练与测试始终使用同一个 fusion variant。

## 5. Formal Stage3 budgets

```text
uci_har : B in {2,3,4}, main B=2
mhealth : B in {4,5,8}, main B=4
pamap2  : B in {3,4,6}, main B=3
iemocap : B in {3,4,6}, main B=3
```

统一设置：

```text
global_rounds   = 200
steps_per_round = 1
seed            = 101
eval_every      = 5
optimizer       = AdamW
weight_decay    = 1e-4
max_grad_norm   = 5.0
Stage3 loss     = unweighted CE
```

每个 B 比较 9 个 conditions：Random、7 个 Ours discovery variants、Oracle。

完整 Stage3 sweep：

```bash
bash mytools/runs/3training.sh
```

按数据集后台执行：

```bash
bash mytools/runs/nohup-datasets/uci_har.sh
bash mytools/runs/nohup-datasets/mhealth.sh
bash mytools/runs/nohup-datasets/pamap2.sh
bash mytools/runs/nohup-datasets/iemocap.sh
```

这些脚本都是 Stage3-only runner，要求 `results/partition` 与 `results/discovery` 已经存在；不会重新执行 Stage1/Stage2。

## 6. Stage3 outputs

```text
results/training/<dataset>/clients_per_modality_<N>/B<B>/<unit>/<condition>/<fusion>/seed_101/
├── config.json
├── training_log.csv
├── posthoc_coverage.csv
├── convergence.csv
├── metrics_final.json
└── run_summary.json
```

显式加入 `--save-checkpoint` 时还会写出 `checkpoint_final.pt`。

Formal evaluation 使用 naturally paired multimodal test samples，并选择固定的 B-client panels。每个 selected client 使用自己的训练后 encoder；Ours 测试时复用 Stage2 discovery 得到的 frozen predicted group identity 与 fingerprint centroid，不在测试集上重新 clustering。

## 7. Paper result generation

论文后处理只读取正式 Stage3 `group_attention` 结果，不修改 `results/`。

统一生成全部 formal dataset/B package：

```bash
bash mytools/paper-related/generate_package.sh
```

可通过环境变量设置：

```bash
RESULTS_ROOT=results OVERWRITE=1 bash mytools/paper-related/generate_package.sh
```

输出位于：

```text
mytools/paper-related/paper_results/<dataset>/clients-per-modality-10/B<B>/
```

完整规则见 `mytools/paper-related/README.md`。
