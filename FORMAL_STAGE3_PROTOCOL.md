# Stage3 Formal No-D2D Protocol

本文件冻结 `V3ex/formal-nod2d` 的 Stage3 正式实验协议。后续正式结果以本协议与代码中的 `stage3_no_d2d_formal_v1` 为准。

## 1. 研究链条

```text
unknown modality identities
-> Stage2 fingerprint
-> modality discovery
-> modality-aware client collaboration
-> prototype-conditioned multimodal fusion
-> common downstream classification
```

客户端物理上保持 unimodal；服务器在 Ours 条件下不使用真实 modality identity。`true-modality.csv` 仅用于 Oracle-Modality、paired-test simulator routing 与 posthoc coverage。

## 2. Stage3 training

- 初始化：Stage2 pretrained client encoders。
- latent/projection dimension：128。
- 每轮固定选择 `B` 个 distinct clients。
- 一个 round 只执行一次 scheduler decision；该 round 内 selected clients 保持不变。
- `steps_per_round=S` 表示对同一 selected-client panel 连续执行 `S` 个 fresh common-label minibatch Split Learning optimization steps；不是对同一个 minibatch 重复训练。
- binder：每个 optimization step 重新调用 `balanced_all_common_labels_rotating_remainder` sampler。
- loss：所有数据集统一 `unweighted cross entropy`。
- optimizer：AdamW；dataset-specific learning rate/dropout 保持 frozen defaults。
- formal rounds：200。
- formal `steps_per_round`：1。
- seed：101。
- convergence evaluation：每 5 rounds，固定 1 client panel。
- final evaluation：固定 5 client panels；每个 fold/repeat 内以 5-panel mean 作为该独立训练运行的最终指标。
- 论文最终 mean±std 只在独立 folds/repeats 的 run-level 指标之间统计；panel-level std 仅作诊断，不视为独立重复实验。
- primary metric：Macro-F1；Accuracy / weighted-F1 为辅助指标。

正式训练预算因此固定为：

```text
number of scheduler decisions = 200
planned optimizer updates = 200 * 1 = 200
1 round = 1 scheduler decision = 1 optimizer update
```

CLI 保留 `--global-rounds` 与 `--steps-per-round` 覆盖能力，仅供 development / tuning runs 使用。正式 Stage3 全量实验使用冻结值 `global_rounds=200`、`steps_per_round=1`；正式 `results/` 不用于选择训练预算参数。

`steps_per_round=1` 的冻结依据来自 development-only controlled-budget experiments：在相同 optimizer-update budget 下，更频繁重新调度 client panel 的配置优于较大的 `steps_per_round`。该选择在正式实验开始前完成，之后不再根据 formal results 修改。

正式训练路径默认关闭每个 step 的 client-parameter CPU clone/compare。该检查仅属于 test/debug instrumentation，不改变 forward/backward/optimizer 数学过程。

Stage2 class weighting 独立于 Stage3，本协议不修改 Stage2。

## 3. Fusion

正式 fusion 固定为 `group_attention`。对选中 client token：

```text
z_i = P(E_i(x_i))
conditioned_i = z_i + tanh(W_p p_gi)
```

`W_p` 为 bias-free fingerprint projection。随后执行 global attention、within-group attention、across-group attention。

Prototype 使用固定 Stage2 standardized fingerprint centroid：

- Random：singleton group + zero prototype。
- Ours：predicted-group centroid。
- Oracle-Modality：true-modality-group centroid。

## 4. Scheduler

- Random：从全部 clients 中随机选择固定预算 `B`。
- Ours：predicted groups 上的 fixed-budget group round-robin。
- Oracle-Modality：true modality groups 上使用同一 fixed-budget scheduler。

Group numeric labels 不具有语义。正式 scheduler 先按 group membership canonicalize，因此满足：

```text
same partition membership + same seed => same scheduling trajectory
```

即 cluster ID 的任意 permutation 不得改变调度。

## 5. Test semantics

测试样本保持数据集原生 naturally paired multimodal sample。每个 evaluation panel 选择 `B` 个 client；每个 client 使用其物理 modality 对应的 paired-test input 产生一个 token。训练与测试使用相同的固定 Stage2 prototype semantics。

Ours 与 Oracle 若 partition membership 完全一致，则 canonical scheduler、prototype group IDs 与 panel seed 对齐；差异不再来自无语义的 cluster label numbering。

为减少重复推理，formal evaluator 在**同一个 checkpoint 内**执行 exact-equivalent token reuse：先生成该 checkpoint 的全部固定 panels，对这些 panels 中出现的 unique clients，每个 paired-test minibatch 仅计算一次 client encoder + server projection，然后在内存中复用 projected token，并将多个 panels 合并为一次 batched fusion/server forward。缓存不跨 checkpoint，因为训练后模型参数可能变化。该优化不改变 panel composition、输入样本、client encoder、prototype、logits 定义或最终指标。

## 6. Formal budgets

```text
uci_har : B in {2,3,4}, main B=2
mhealth : B in {4,5,8}, main B=4
pamap2  : B in {3,4,6}, main B=3
iemocap : B in {3,4,6}, main B=3
```

每个 B 比较 Random、全部 formal discovery methods 的 Ours、Oracle-Modality。

## 7. Outputs and roots

正式流水线默认共享同一个 root：

```text
results/partition
results/discovery
results/training
```

Stage3 CLI 将输入 artifact root 与训练输出 root 分开：

- `--results-root`：Stage1 partition 与 Stage2 discovery artifact 根目录，默认 `results`。
- `--output-root`：仅控制 Stage3 training 输出根目录；若省略则继承 `--results-root`。

`Stage3Config` 与每次运行生成的 `config.json` 同时记录 `results_root`、`output_root` 和最终 `output_dir`，便于追溯输入来源与输出位置。

因此不传 `--output-root` 时完全保持原有正式路径：

```text
results/training/<dataset>/clients_per_modality_<N>/B<B>/<unit>/<condition>/group_attention/seed_101/
```

Development 可直接复用正式 Stage1/2 artifacts，同时将训练结果写入 `local/`，无需复制或软链接正式 artifacts。

核心输出：

```text
config.json
training_log.csv
posthoc_coverage.csv
convergence.csv
metrics_final.json
run_summary.json
```

`training_log.csv` 每个 round 一行，同时记录 `steps_per_round`、该轮 successful/skipped optimizer steps 与 round-mean training loss。`metrics_final.json` 和 `run_summary.json` 记录实际 optimizer update 数量。

`metrics_final.json` 的 group-attention 正式结果同时记录 panel mean/std、true-modality coverage statistics；其中 panel mean 是 fold/repeat 的 run-level final metric，panel std 仅用于描述该模型对 panel composition 的敏感性。论文正式统计在 folds/repeats 之间计算。

## 8. Entry points

单次正式默认训练：

```bash
python experiments/training/train.py \
  --dataset mhealth \
  --clients-per-modality 10 \
  --unit fold_01 \
  --scheduler ours \
  --discovery-method isodata \
  --clients-per-round 4 \
  --seed 101 \
  --eval-every 5 \
  --device cuda \
  --results-root results
```

Development override 示例：

```bash
python experiments/training/train.py \
  --dataset mhealth \
  --clients-per-modality 10 \
  --unit fold_01 \
  --scheduler ours \
  --discovery-method isodata \
  --clients-per-round 4 \
  --steps-per-round 5 \
  --global-rounds 50 \
  --device cuda \
  --results-root results \
  --output-root local/development-step-search/step_5
```

完整 Stage3 sweep：

```bash
bash mytools/runs/3training.sh
```

`3training.sh` 默认 `RESULTS_ROOT=results` 且 `OUTPUT_ROOT=$RESULTS_ROOT`；正式默认训练预算为 `global_rounds=200`、`steps_per_round=1`。可通过环境变量覆盖输入/输出根目录，而不修改 formal CLI 默认值。

按数据集 nohup 脚本现在仅运行 Stage3，要求 Stage1/2 artifacts 已经存在；不会重新执行 partition 或 discovery：

```bash
bash mytools/runs/nohup-datasets/uci_har.sh
bash mytools/runs/nohup-datasets/mhealth.sh
bash mytools/runs/nohup-datasets/pamap2.sh
bash mytools/runs/nohup-datasets/iemocap.sh
```
