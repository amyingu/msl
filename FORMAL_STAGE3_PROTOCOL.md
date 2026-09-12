# Stage3 Formal No-D2D Protocol

本文件冻结 `V3ex/formal-nod2d` 当前 Stage3 正式实验协议。正式结果以本协议与代码中的 `stage3_no_d2d_formal_v3` 为准。

## 1. Research chain

```text
unknown physical modality identities
-> Stage2 supervised client pretraining
-> task-conditioned fingerprint
-> unknown-modality discovery
-> predicted client groups
-> group-aware client scheduling
-> hierarchical group-aware multimodal fusion
-> common downstream classification
```

客户端物理上保持 unimodal。Ours 在 discovery / Stage3 collaboration 中不读取真实 modality identity；`true-modality.csv` 仅用于 Oracle、paired-test simulator routing 和 post-hoc analysis。

Stage1 与 Stage2 artifacts 独立于本次 Stage3 fusion 定义，因此已有 `results/partition/` 与 `results/discovery/` 可以直接复用。

## 2. Stage3 training

- client initialization：加载 Stage2 pretrained client encoder checkpoint，并在 Stage3 Split Learning 中继续 fine-tune。
- latent dimension：128。
- server projection dimension：128。
- 每轮固定选择 `B` 个 distinct clients。
- 一个 round 只执行一次 scheduler decision；formal `steps_per_round=1`。
- common-label weak binding：所有 selected clients 使用共同 label intersection，batch 在共同标签上平衡分配。
- Stage3 loss：所有数据集统一 unweighted cross entropy。
- optimizer：AdamW。
- weight decay：`1e-4`。
- max grad norm：5.0。
- formal rounds：200。
- training seed：101。
- convergence evaluation：每 5 rounds，使用 1 个由固定 seed 确定的 client panel；同一 run 的所有 checkpoint 使用同一个 panel。
- final metric：不再执行独立 final evaluation；`metrics_final.json` 直接复用最后一次 convergence evaluation（formal run 即 round 200）的指标。
- 因此 convergence curve 的 round-200 endpoint 与该 run 的 `metrics_final.json` 完全同口径、同数值。
- 论文 mean±std 仅在独立 folds/repeats 的 run-level final metrics 之间统计。

固定训练预算的目的不是要求各方法收敛，而是在相同的 200 次 scheduling / optimization opportunity 下比较训练速度与最终精度。

## 3. Formal fusion

正式默认 fusion 名称仍为：

```text
group_attention
```

但 `stage3_no_d2d_formal_v3` 中它的定义是 **hierarchical group-only fusion**，不包含 all-client global attention branch。

对 selected client `i`：

```text
h_i = E_i(x_i)
z_i = P(h_i)
conditioned_i = z_i + tanh(W_p p_gi)
```

其中 `p_gi` 为该 client 所属 group 的固定 Stage2 standardized-fingerprint centroid，`W_p` 为 bias-free fingerprint projection。

随后只执行两级 attention：

```text
conditioned client tokens
-> within-group attention
-> one representation per selected group
-> across-group attention
-> fused multimodal representation [128]
-> shared backbone
-> classifier
```

形式上：

```text
r_g = WithinAttention({conditioned_i | g_i = g})
r_multi = AcrossGroupAttention({r_g})
```

`r_multi` 直接作为 fusion 输出，不再与 client-level global representation concat。

Prototype semantics：

- Random：每个 selected client 作为 singleton group，prototype 为 zero vector。
- Ours：使用 frozen `pred_cluster` 与 predicted-group fingerprint centroid。
- Oracle：使用 true-modality group 与对应 fingerprint centroid。

### Optional historical fusion

CLI flag：

```text
--global-client-attention
```

用于恢复此前的 Stage3 fusion：

```text
global client-token attention branch
+
within-group -> across-group branch
-> concat
-> combine MLP
```

该配置名为：

```text
group_attention_global
```

输出目录因此自然区分：

```text
.../group_attention/seed_101/          # formal v3, no global client attention
.../group_attention_global/seed_101/   # previous global + group structure
```

两种 fusion 的 evaluation 都复用训练时同一个 `Stage3Server`，因此 train/test fusion 严格一致。

## 4. Scheduler

- Random：从全部 clients 随机抽取固定预算 `B`。
- Ours：在 Stage2 predicted groups 上执行 fixed-budget group round-robin，尽量覆盖不同 discovered groups。
- Oracle：在 true modality groups 上使用相同 fixed-budget scheduler。

Group numeric labels 无语义。实现先按 membership canonicalize，因此：

```text
same partition membership + same seed => same scheduling trajectory
```

Ours 的 discovered identity 不只用于 scheduling，同时作为 `group_attention` 的 group identity；但不会创建 cluster-specific encoder、projection、backbone 或 classifier。

## 5. Split Learning semantics

客户端：

```text
x_i -> client-specific encoder E_i -> h_i
cut_i = detach(h_i).requires_grad_(True)
```

服务器：

```text
cut tokens
-> shared projection
-> group-aware fusion
-> shared backbone
-> classifier
-> cross entropy
```

server backward 得到 `cut_i.grad` 后返回对应客户端：

```text
h_i.backward(cut_i.grad)
```

因此 client encoders 与 server backend 联合训练，但不存在 FedAvg。

## 6. Test semantics

测试样本是 dataset 原生 naturally paired multimodal samples。每个 panel 选择 `B` 个具体 trained clients；同一个 paired sample 中，每个 client 根据其 physical modality 读取对应输入 slice，并通过自己的训练后 encoder 产生一个 token。

`true-modality.csv` 在 Ours 测试中只承担 simulator physical-input routing；服务器 fusion 使用的是训练阶段冻结的 predicted group identity 与 predicted-group fingerprint centroid。测试不重新 clustering。

训练与测试 fusion 一致：

```text
group_attention training        -> group_attention evaluation
group_attention_global training -> group_attention_global evaluation
```

每个 checkpoint 只评估一个固定 panel。该 panel 由固定 seed 与 dataset/unit/B 决定；checkpoint 之间保持一致，因此曲线变化反映模型随训练 round 的变化，而不是 panel 重采样。

## 7. Formal budgets

```text
uci_har : B in {2,3,4}, main B=2
mhealth : B in {4,5,8}, main B=4
pamap2  : B in {3,4,6}, main B=3
iemocap : B in {3,4,6}, main B=3
```

每个 B 比较 Random、7 个 formal discovery variants 的 Ours、Oracle，共 9 conditions。

## 8. Paths and outputs

输入 artifacts：

```text
results/partition/<dataset>/clients_per_modality_<N>/<unit>/
results/discovery/<dataset>/clients_per_modality_<N>/<unit>/
```

正式 Stage3 v3 输出：

```text
results/training/<dataset>/clients_per_modality_<N>/B<B>/<unit>/<condition>/group_attention/seed_101/
```

主要文件：

```text
config.json
training_log.csv
posthoc_coverage.csv
convergence.csv
metrics_final.json
run_summary.json
```

`config.json` 记录 `protocol_version=stage3_no_d2d_formal_v3`、fusion architecture、Stage1/2 artifact provenance、`groupaware_curve_panels=1` 与 `final_metric_source=last_convergence_evaluation`。

## 9. Entry points

默认正式训练（无 global client attention）：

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

恢复此前 global + group fusion：

```bash
python experiments/training/train.py \
  --dataset mhealth \
  --clients-per-modality 10 \
  --unit fold_01 \
  --scheduler ours \
  --discovery-method isodata \
  --clients-per-round 4 \
  --global-client-attention \
  --device cuda \
  --results-root results
```

完整正式 Stage3 v3 sweep：

```bash
bash mytools/runs/3training.sh
```

`mytools/runs/3training.sh` 和 `mytools/runs/nohup-datasets/*.sh` 不传 `--global-client-attention`，因此全部运行新的 formal hierarchical group-only fusion，并直接复用已有 Stage1/2 artifacts。
