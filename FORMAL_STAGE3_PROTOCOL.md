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
- binder：`balanced_all_common_labels_rotating_remainder`。
- loss：所有数据集统一 `unweighted cross entropy`。
- optimizer：AdamW；dataset-specific learning rate/dropout 保持 frozen defaults。
- rounds：200。
- seed：101。
- convergence evaluation：每 5 rounds，固定 5 client panels。
- final evaluation：固定 20 client panels。
- primary metric：Macro-F1；Accuracy / weighted-F1 为辅助指标。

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

## 6. Formal budgets

```text
uci_har : B in {2,3,4}, main B=2
mhealth : B in {4,5,8}, main B=4
pamap2  : B in {3,4,6}, main B=3
iemocap : B in {3,4,6}, main B=3
```

每个 B 比较 Random、全部 formal discovery methods 的 Ours、Oracle-Modality。

## 7. Outputs

正式 run directory：

```text
results/training/<dataset>/clients_per_modality_<N>/B<B>/<unit>/<condition>/group_attention/seed_101/
```

核心输出：

```text
config.json
training_log.csv
posthoc_coverage.csv
convergence.csv
metrics_final.json
run_summary.json
```

`metrics_final.json` 的 group-attention 正式结果同时记录 panel mean/std、true-modality coverage statistics。

## 8. Entry points

单次训练：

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

完整 Stage3 sweep：

```bash
bash mytools/runs/3training.sh
```

按数据集 nohup：

```bash
bash mytools/runs/nohup-datasets/uci_har.sh
bash mytools/runs/nohup-datasets/mhealth.sh
bash mytools/runs/nohup-datasets/pamap2.sh
bash mytools/runs/nohup-datasets/iemocap.sh
```
