# MSL 当前论文实现与论文写作参考

本文档只描述当前 `V3ex/formal-nod2d` active implementation。代码是 source of truth；正式 Stage3 协议见 `FORMAL_STAGE3_PROTOCOL.md`，当前版本为 `stage3_no_d2d_formal_v3`。

## 1. 研究问题与系统目标

当前系统研究 Distributed Multimodal Split Learning：

- 每个 distributed client 物理上都是 unimodal；
- client population 联合覆盖多个 physical modalities；
- server 在 Ours 条件下初始不知道 client modality identity，也不假设真实模态数 Q 已知；
- distributed clients 训练时不要求 naturally paired multimodal samples；
- 所有客户端共享同一个 downstream classification task。

论文完整系统思想分成三步：

```text
C1: discover who they are
    unknown modality -> fingerprint -> latent modality clusters

C2: select complementary clients and learn multimodally
    cluster-aware scheduling -> weak multimodal SL -> group-aware fusion

C3: execute selected clients efficiently
    D2D cooperative execution for straggler mitigation
```

当前 branch 实现 C1 + C2，是 No-D2D baseline；C3 尚未实现。

## 2. 数据集与正式单位

| Dataset | Physical modalities | Q | Classes | Formal units |
| --- | --- | ---: | ---: | --- |
| UCI-HAR | acc, gyro | 2 | 6 | 5 repeats |
| MHEALTH | acc, gyro, mag, ecg | 4 | 12 | 5 subject folds |
| PAMAP2 | acc, gyro, mag | 3 | 12 | 8 LOSO folds |
| IEMOCAP | audio, video, text | 3 | 4 | 5 session-LOSO folds |

每个 physical modality 正式构造 10 个 clients。

Formal statistics 的独立单位是 folds/repeats，不是 training seeds。Stage3 每个 unit/condition 使用同一个 matched seed `101`。

## 3. Stage1：unimodal client partition

Stage1 把每个 physical modality 的 canonical training samples 划分给多个 unimodal clients。client ID 不编码 modality name。

核心 artifacts：

```text
results/partition/<dataset>/clients_per_modality_10/<unit>/
├── partition.json
└── true-modality.csv
```

`true-modality.csv` 不作为 Ours 的 discovery/training identity 输入；它用于 Oracle、post-hoc metrics，以及 paired-test simulator 的 physical-input routing。

## 4. Stage2：client pretraining、fingerprint、discovery

### 4.1 Client encoder pretraining

每个 client 独立执行 supervised local pretraining：

\[
z=E_i(x),\qquad \hat y=W_i z+b_i,
\]

\[
\mathcal L_i=CE(\hat y,y).
\]

所有 client encoder 最终输出 128-d latent。

重要：当前代码会保存 Stage2 client encoder checkpoint，并在 Stage3 加载这些 checkpoint 作为 client encoder initialization。Stage3 会继续通过 Split Learning fine-tune client encoders。

因此当前链路是：

```text
Stage2 pretrained client encoder
-> Stage3 initialization
-> Split Learning fine-tuning
```

不是 fresh Stage3 client initialization。

### 4.2 Fingerprint

对 client i 和 class c：

\[
\mu_{i,c}=\frac{1}{|D_{i,c}|}\sum_{(x,y)\in D_i,y=c}E_i(x).
\]

对每对 classes：

\[
d_{i,c,c'}=\|\mu_{i,c}-\mu_{i,c'}\|_2.
\]

fingerprint 是所有 class-pair distances 按固定顺序拼接：

\[
f_i=[d_{i,1,2},d_{i,1,3},...,d_{i,C-1,C}].
\]

之后在 formal unit 内做 dimension-wise z-score，得到 standardized fingerprint。

### 4.3 Discovery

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

Ours primary unknown-Q method 是 ISODATA；fixed-K KMeans 是 references。

输出：

```text
results/discovery/<dataset>/clients_per_modality_10/<unit>/
├── fingerprints/
│   ├── standardized.csv
│   └── client_encoders/client_XXX.pt
└── methods/<method>/assignments.csv
```

`assignments.csv` schema：

```text
client_id,pred_cluster
```

### 4.4 Stage2 -> Stage3 interface

当前接口不止 `pred_cluster`：

```text
Stage2 client encoder checkpoints
-> Stage3 client initialization

standardized fingerprints
-> fixed group fingerprint centroid/prototype

assignments.csv pred_cluster
-> Ours group-aware scheduler
-> Ours group-aware fusion identity
```

Ours 不使用 hidden true modality 来形成这些 predicted groups。

## 5. Stage3：cluster-aware No-D2D Split Learning

### 5.1 Conditions

```text
Random
Ours x 7 discovery methods
Oracle
```

可以把三者理解为不同 identity-information conditions：

```text
Random: identity-unaware
Ours: discovered-identity-aware
Oracle: true-identity-aware
```

比较目标是 discovered identity 对完整 collaboration mechanism 的价值，而不是把提升归因于 scheduler alone。

### 5.2 Formal client budget B

```text
uci_har : B in {2,3,4}, main B=2
mhealth : B in {4,5,8}, main B=4
pamap2  : B in {3,4,6}, main B=3
iemocap : B in {3,4,6}, main B=3
```

shell 中枚举顺序不代表 main B。

### 5.3 Scheduler

Random：

```text
random.sample(B distinct clients)
```

Ours：

```text
predicted cluster membership
-> fixed-budget group round-robin
-> 尽量覆盖不同 discovered groups
```

Oracle 使用 true modality groups，但调度算法与 Ours 同类。

Cluster numeric labels 无语义；scheduler 会按 membership canonicalize，保证同一 partition membership 在相同 seed 下不受 cluster ID permutation 影响。

### 5.4 Common-label weak binding

对本轮 selected clients：

\[
S_t=\{i_1,...,i_B\}.
\]

计算共同 label intersection：

\[
\mathcal C_t=\bigcap_{i\in S_t}\mathcal Y_i.
\]

每个 selected client 都使用相同 common labels 和 per-label counts，但具体 sample independently drawn。因此同一 batch position 的各 client samples 有相同 class label，却不是 naturally paired samples。

这就是 weak multimodal binding。

Formal Stage3 minibatch 已在当前共同标签集合上平衡，因此 loss 使用 unweighted CE。

### 5.5 Split Learning

每个 selected client：

\[
h_i=E_i(x_i).
\]

cut：

\[
\tilde h_i=detach(h_i),\quad \tilde h_i.requires\_grad=True.
\]

server：

```text
cut tokens
-> projection
-> fusion
-> backbone
-> classifier
-> cross entropy
```

server backward 得到：

\[
g_i=\partial L/\partial \tilde h_i.
\]

客户端再执行：

\[
h_i.backward(g_i).
\]

不存在 FedAvg。

## 6. Server backend

`Stage3Server` 是一套共享后端：

```text
Shared projection:
Linear(128,128) -> LayerNorm -> GELU

Fusion:
group_attention

Shared backbone:
Linear(128,128) -> GELU -> Dropout

Classifier:
Linear(128,num_classes)
```

多种 modality-specific client encoders 先把异构原始输入映射成统一 128-d latent；服务器只处理统一 token representations。

## 7. Formal fusion：hierarchical group attention

当前 formal `group_attention` 已更新为 **没有 global client-attention branch** 的层级 fusion。

### 7.1 Prototype conditioning

对 client token：

\[
z_i=P(E_i(x_i)).
\]

根据 client group g_i 使用固定 Stage2 group fingerprint centroid p_gi：

\[
\tilde z_i=z_i+\tanh(W_p p_{g_i}).
\]

Prototype semantics：

```text
Random -> singleton groups + zero prototypes
Ours   -> predicted groups + predicted-group fingerprint centroids
Oracle -> true groups + true-group fingerprint centroids
```

### 7.2 Within-group attention

同一 group 中可能有多个 selected clients：

\[
r_g=\sum_{i:g_i=g}\alpha_i\tilde z_i.
\]

其语义是先把同一个 modality-like cluster 的多个 client tokens 聚合成一个 group representation。

### 7.3 Across-group attention

得到：

\[
r_1,r_2,...,r_G
\]

之后执行：

\[
r_{multi}=AcrossGroupAttention(\{r_g\}).
\]

`r_multi` 直接作为 128-d fused multimodal representation 进入 server backbone/classifier。

因此 formal C2 数据流是：

```text
client tokens
-> discovered/known group identity
-> within-group aggregation
-> across-group multimodal attention
-> classification
```

这与论文“先恢复 latent modality groups，再尽量覆盖 groups，再跨 groups 做多模态融合”的思想一致。

### 7.4 Optional historical global branch

CLI：

```text
--global-client-attention
```

会启用 `group_attention_global`，恢复此前结构：

```text
all-client global attention branch
+
within-group -> across-group branch
-> concat(global_repr, group_repr)
-> combine MLP
```

目录：

```text
group_attention/seed_101/          # 当前默认，no global
group_attention_global/seed_101/   # 恢复旧 global + group fusion
```

你已经单独保存/重命名的历史 global+group training 结果应视为历史结果，不与当前 formal `group_attention` 混用。

## 8. Training budget

正式设置：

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

200 rounds 表示统一固定 scheduling/optimization budget，不要求各方法训练到 asymptotic convergence。研究重点是相同预算下的 accuracy 与 learning-speed comparison。

## 9. Formal evaluation

### 9.1 Client-panel evaluation

测试不是 modality-wise averaging 所有 encoders。

每个 final panel 选择 B 个具体 trained clients。对 naturally paired test sample j，例如：

```text
acc_j
gyro_j
mag_j
ecg_j
```

如果 panel 为：

```text
client_03 -> acc
client_11 -> gyro
client_27 -> mag
client_35 -> ecg
```

则：

```text
acc_j  -> client_03.encoder -> token_03
gyro_j -> client_11.encoder -> token_11
mag_j  -> client_27.encoder -> token_27
ecg_j  -> client_35.encoder -> token_35
```

server 收到 B 个 client tokens，再走与训练相同的 fusion/backend。

如果 panel 里两个 clients 属于同一 physical modality，同一个 paired-test modality slice 会分别通过两个不同 trained client encoders，产生两个 client tokens；token count 始终是 B。

### 9.2 true modality routing vs server identity

`true-modality.csv` 在 test simulator 中用于决定一个物理 client 应读取 paired sample 的哪一模态输入。

这与服务器使用的 identity context 是两件事：

```text
Random server identity -> none / singleton / zero prototype
Ours server identity   -> frozen pred_cluster + predicted centroid
Oracle server identity -> true group + true-group centroid
```

Ours 测试不重新 discovery，但必须复用训练时的 discovered group identity/prototype。

### 9.3 Train/test fusion consistency

```text
group_attention training
-> group_attention evaluation

group_attention_global training
-> group_attention_global evaluation
```

测试与训练的 server fusion 必须完全一致。

### 9.4 Final statistics

- convergence evaluation：每 5 rounds，1 fixed panel；
- final metric：不再执行独立 final evaluation，直接复用最后一次 convergence evaluation（formal run 即 round 200）；
- 因此每个 fold/repeat 的 run-level final metric 与 convergence curve 的最终点完全一致；
- panel std 只描述 client-panel composition sensitivity；
- 论文 mean±std 在独立 folds/repeats 之间统计。

## 10. Formal run scripts

Stage1：

```bash
bash mytools/runs/1partition.sh
```

Stage2：

```bash
bash mytools/runs/2-1discovery-build-fingerprints.sh
bash mytools/runs/2-2discovery-method.sh
```

Stage3：

```bash
bash mytools/runs/3training.sh
```

`3training.sh` 不传 `--global-client-attention`，因此默认运行 formal v3 `group_attention`。

`mytools/runs/nohup-datasets/*.sh` 也是 Stage3-only runner，直接复用已经存在的 Stage1/2 artifacts。

## 11. Paper result pipeline

正式论文结果工具默认只读取：

```text
.../<condition>/group_attention/seed_101/
```

统一入口：

```bash
bash mytools/paper-related/generate_package.sh
```

该脚本按 `mytools/runs/3training.sh` 相同风格，通过环境变量和 dataset/B loops 处理全部 formal packages。详细说明见 `mytools/paper-related/README.md`。
