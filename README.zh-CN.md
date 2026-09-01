# MSL 当前论文实现与论文写作参考

本文档不是主要 reproduction manual。`README.md` 负责环境、命令、CLI、运行步骤与输出路径；本文档负责把当前 active implementation 组织为可供论文“方法”和“实验设置”改写的技术说明。本文档只描述当前 `src/`、`experiments/`、`tools/`、`mytools/nohup-server2.sh` 所对应的 Stage1 / Stage2 / Stage3 协议，不混入历史 `code/` 协议，也不把尚未实现的 D2D 阶段写成当前结果。

## 1. 论文问题定义与总体方法

### 1.1 Distributed Multimodal Split Learning 场景

当前论文实现面向 Distributed Multimodal Split Learning。训练环境满足：

- every distributed client is individually unimodal；
- client population jointly spans multiple physical modalities；
- server initially does not know client modality identity；
- true number of modalities \(Q\) is not assumed known by Ours；
- naturally paired multimodal samples are not required across distributed clients during training；
- all clients share the same downstream classification task。

因此，训练阶段的核心难点不是“如何在单个客户端上完成本地多模态推理”，而是：在服务器不知道客户端真实模态身份、且训练客户端都是单模态的条件下，如何调度客户端并构造可用于多模态融合训练的 weak semantic sets。

### 1.2 训练阶段与测试阶段

训练阶段只使用 distributed unimodal training clients。不同客户端之间没有 naturally paired multimodal training samples，也没有 D2D sample exchange。Stage3 通过 common-label weak binding 构造 label-conditioned weak multimodal set。

Formal inference 阶段允许并且预期使用 naturally paired multimodal test samples。测试集由当前 dataset loader 按相同 formal unit 动态重建，代表最终多模态任务设置。

### 1.3 三个贡献点

| Contribution | 问题 | 方法 | 作用 |
| --- | --- | --- | --- |
| C1 | server 不知道客户端模态 | class-centroid-distance fingerprint + unknown-Q discovery | 得到 latent modality clusters |
| C2 | 随机调度可能不能覆盖多模态信息 | predicted-cluster-aware fixed-budget scheduling | 提升每轮真实 modality coverage 与训练质量 |
| C3 | D2D acceleration | 当前 No-D2D 文档中只标记为后续阶段 | 不在当前 active Stage3 中实现 |

C3 不应写成当前已经实现。当前 active Stage3 是 No-D2D Split Learning。

### 1.4 整体数据流

```text
distributed unimodal clients
-> task-conditioned modality fingerprint
-> unknown-modality discovery
-> predicted-cluster-aware client scheduling
-> label-conditioned weak multimodal binding
-> Split Learning
-> permutation-invariant multimodal fusion
-> naturally paired multimodal inference
```

## 2. 数据集与正式实验单位

### 2.1 数据集概览

| Dataset | Physical modalities | Q | Classes | Formal units | Test protocol |
| --- | --- | ---: | ---: | --- | --- |
| UCI-HAR | `acc`, `gyro` | 2 | 6 | 5 repeats | official subject-disjoint test |
| MHEALTH | `acc`, `gyro`, `mag`, `ecg` | 4 | 12 | 5 subject folds | subject 5-fold test |
| PAMAP2 | `acc`, `gyro`, `mag` | 3 | 12 | 8 LOSO folds | subject LOSO test |
| IEMOCAP | `audio`, `video`, `text` | 3 | 4 | 5 session-LOSO folds | session-LOSO test |

| Dataset | Input per modality | Preprocessing |
| --- | --- | --- |
| UCI-HAR | `acc [6,128]`, `gyro [3,128]` | 读取官方 `train/test/Inertial Signals`；标签 `1..6` 映射到 `0..5` |
| MHEALTH | `acc [9,128]`, `gyro [6,128]`, `mag [6,128]`, `ecg [2,128]` | 原始日志滑窗：`window_size=128`、`stride=64`、`min_label_purity=0.6`；丢弃 label 0；train 统计归一化 |
| PAMAP2 | `acc [9,200]`, `gyro [9,200]`, `mag [9,200]` | 预处理 subject cache；列均值补 NaN；`window_size=200`、`stride=100`、`min_label_purity=0.6`、`drop_other=True` |
| IEMOCAP | `audio [1200,40]`, `video [16,384]`, `text [64,768]` | frozen features：MFCC、MobileViT-XS frame embedding、DistilBERT token embedding |

| Dataset | Clients per modality | Total clients per formal unit |
| --- | ---: | ---: |
| UCI-HAR | 10 | 20 |
| MHEALTH | 10 | 40 |
| PAMAP2 | 10 | 30 |
| IEMOCAP | 10 | 30 |

总体样本量口径为配对样本数：

| Dataset | Paired samples | Task type | Dataset type |
| --- | ---: | --- | --- |
| UCI-HAR | 10299 | 6-class activity classification | 人类活动识别 |
| MHEALTH | 5254 | 12-class activity classification | 人类活动识别 |
| PAMAP2 | 19322 | 12-class activity classification | 人类活动识别 |
| IEMOCAP | 5531 | 4-class emotion classification | 情感识别 |

### 2.2 数据预处理

| Dataset | Native / processed | Active implementation details |
| --- | --- | --- |
| UCI-HAR | 原生数据 | `acc` 合并 `body_acc_x/y/z` 与 `total_acc_x/y/z`；`gyro` 使用 `body_gyro_x/y/z`。 |
| MHEALTH | 原生数据 + 代码内滑窗 | 每行 23 维特征和 1 维标签，按传感器列拆成四个模态；每折 train/test 按训练统计归一化。 |
| PAMAP2 | 预处理滑窗缓存 | 使用 activity IDs `[1,2,3,4,5,6,7,12,13,16,17,24]`，subject 109 不进入正式 folds。 |
| IEMOCAP | 预处理冻结特征 | `hap` 与 `exc` 合并；保留 angry、happy_or_excited、sad、neutral 四类。 |

IEMOCAP frozen feature recipe 为 `mfcc_mobilevit_xs_distilbert_v1`。音频 MFCC 参数为 `sample_rate=16000`、`n_mfcc=40`、`n_fft=400`、`win_length=400`、`hop_length=160`、`n_mels=64`、`max_frames=1200`。文本模型为 `distilbert-base-uncased`，`max_tokens=64`。视频模型为 `mobilevit_xs.cvnets_in1k`，每条 utterance 取 `16` 帧，使用说话人半屏裁剪和垂直 `[0.20,0.80]` 裁剪。

### 2.3 Stage1 客户端构造

Stage1 将每个 physical modality 的 canonical training samples 划分成多个 unimodal clients。客户端 ID 使用 neutral client ID，如 `client_000`，不在 ID 中编码模态名；client membership 由 `partition.json` 中的 canonical train split `sample_indices` 表示，不保存 tensor 副本。

| Artifact | Semantic role | 论文含义 |
| --- | --- | --- |
| `partition.json` | split/client protocol metadata | 记录 unit、类别数、模态列表、客户端 sample indices 与 split protocol |
| `true-modality.csv` | truth-only provenance | 记录 hidden true modality，仅用于 oracle、post-hoc、discovery metrics 和 evaluation bank |

`true-modality.csv` 仅用于：

- Oracle upper bound；
- discovery post-hoc evaluation；
- post-hoc analysis；
- formal paired-test encoder-bank provenance。

它不得作为 Ours 的训练输入。Ours scheduler 的唯一 discovery 输入是 `assignments.csv` 中的 `pred_cluster`。

### 2.4 正式 train/test split 与 unit

| Dataset | Train/test split | Units | Number of units |
| --- | --- | --- | ---: |
| UCI-HAR | official subject split | `repeat_01` ... `repeat_05` | 5 |
| MHEALTH | subject 5-fold | `fold_01` ... `fold_05` | 5 |
| PAMAP2 | subject 8-fold LOSO | `fold_01` ... `fold_08` | 8 |
| IEMOCAP | session 5-fold LOSO | `fold_01` ... `fold_05` | 5 |

Formal protocol 是：每个 unit、每个 condition 运行一条 training trajectory，`seed=101`。不要写成每个 fold 运行 5 个 training seeds。

## 3. 客户端编码器

### 3.1 编码器统一输出空间

所有 Stage2 与 Stage3 客户端 encoder 均输出 128 维 latent：

\[
E_i(x)\in\mathbb R^{128}.
\]

该统一 latent dimension 使不同数据集、不同模态 encoder 都能连接到同一个 Stage3 server projection 与 fusion 接口。

### 3.2 各数据集 encoder architecture

| Dataset | Modality | Input shape | Encoder type | Architecture |
| --- | --- | --- | --- | --- |
| UCI-HAR | `acc` | `[6,128]` | `temporal_conv_gru` | Conv1d `(64,128,128)`, kernels `(7,5,3)`, BiGRU hidden 128 x 2 layers, attention pooling, dropout 0.2 |
| UCI-HAR | `gyro` | `[3,128]` | `temporal_conv_gru` | 同 UCI-HAR `acc` |
| MHEALTH | `acc` | `[9,128]` | `temporal_conv_gru` | Conv1d `(64,128,128)`, kernels `(7,5,3)`, BiGRU hidden 128 x 2 layers, attention pooling, dropout 0.15 |
| MHEALTH | `gyro` | `[6,128]` | `temporal_conv_gru` | 同 MHEALTH `acc` |
| MHEALTH | `mag` | `[6,128]` | `temporal_conv_gru` | 同 MHEALTH `acc` |
| MHEALTH | `ecg` | `[2,128]` | `temporal_conv_gru` | 同 MHEALTH `acc` |
| PAMAP2 | `acc` | `[9,200]` | `temporal_conv_gru` | Conv1d `(64,128,256)`, kernels `(7,5,3)`, BiGRU hidden 128 x 2 layers, attention pooling, dropout 0.2 |
| PAMAP2 | `gyro` | `[9,200]` | `temporal_conv_gru` | 同 PAMAP2 `acc` |
| PAMAP2 | `mag` | `[9,200]` | `temporal_conv_gru` | 同 PAMAP2 `acc` |
| IEMOCAP | `audio` | `[1200,40]` | `conv_gru` | Conv1d `(64,128,256)`, kernel `5`, BiGRU hidden 256 x 2 layers, length-aware attention pooling, dropout 0.2 |
| IEMOCAP | `video` | `[16,384]` | `gru` | BiGRU hidden 256 x 2 layers, length-aware attention pooling, dropout 0.2 |
| IEMOCAP | `text` | `[64,768]` | `gru` | 同 IEMOCAP `video` |

`temporal_conv_gru` 输入为 `[batch, channels, time]`。`conv_gru` 与 `gru` 输入为 `[batch, time, dim]`，并支持 `sequence_lengths` mask。

### 3.3 Stage2 supervised pretraining

对 client \(i\)，Stage2 使用本地监督分类训练独立 encoder：

\[
z=E_i(x),\qquad
\mathrm{logits}=W_i z+b_i,
\]

\[
\mathcal L_i=\mathrm{CE}(\mathrm{logits},y).
\]

分类头 \(W_i,b_i\) 和 encoder \(E_i\) 都只用于 Stage2 discovery probe。完成 fingerprint 后，Stage2 encoder weights 立即丢弃，不进入 Stage3。

Stage3 的所有 client encoders 与 server modules 都从 fresh initialization 开始。Random、Ours、Oracle 在相同 `dataset + unit + fusion + training seed` 下使用 matched initial states；三者的核心差别只能是 scheduler。Ours 的唯一 discovery-to-training 接口是 `assignments.csv`，并且只用于 scheduling。

| Dataset | Epochs | Batch size | LR | Weight decay | Class weighting | Optimizer |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| UCI-HAR | 5 | 64 | `5e-4` | `1e-4` | `none` | Adam |
| MHEALTH | 5 | 64 | `5e-4` | `1e-4` | `inverse_sqrt` | Adam |
| PAMAP2 | 5 | 64 | `3e-4` | `1e-4` | `inverse_sqrt` | Adam |
| IEMOCAP | 5 | 32 | `2e-4` | `1e-4` | `inverse_sqrt` | Adam |

其他固定项：`max_grad_norm=5.0`，客户端预训练种子为 `BASE_SEED + client_index`，其中 `BASE_SEED=42`。

## 4. C1：Unknown-Modality Discovery

### 4.1 为什么不能直接比较独立 encoder 的 latent coordinates

每个 \(E_i\) 都在对应客户端本地独立训练。即使两个客户端来自同一 physical modality，它们的 latent coordinate system 也不必逐维对齐。因此不能直接假设 \(z_i[k]\) 与 \(z_j[k]\) 具有相同语义。

同理，直接比较不同客户端 class centroid 的绝对坐标会强依赖 latent basis。本文方法希望比较的是 task-conditioned class geometry，而不是 arbitrary latent coordinates。

### 4.2 Class-centroid-distance fingerprint 数学定义

对 client \(i\) 和 class \(c\)，定义本地 class subset：

\[
D_{i,c}=\{(x,y)\in D_i\mid y=c\}.
\]

latent centroid 定义为：

\[
\mu_{i,c}
=
\frac{1}{|D_{i,c}|}
\sum_{(x,y)\in D_i,\ y=c}
E_i(x).
\]

对每对类别 \(c<c'\)，定义类别中心距离：

\[
d_{i,c,c'}
=
\|\mu_{i,c}-\mu_{i,c'}\|_2.
\]

最终 fingerprint 为所有类别对距离按固定顺序拼接：

\[
f_i
=
[
d_{i,1,2},
d_{i,1,3},
\dots,
d_{i,C-1,C}
].
\]

维度为：

\[
D_f
=
\binom{C}{2}
=
\frac{C(C-1)}{2}.
\]

| Dataset | C | Fingerprint dimension |
| --- | ---: | ---: |
| UCI-HAR | 6 | 15 |
| MHEALTH | 12 | 66 |
| PAMAP2 | 12 | 66 |
| IEMOCAP | 4 | 6 |

实现要求每个客户端 fingerprint 中所有 formal classes 都出现；若缺失类别，会 fail fast。

### 4.3 Fingerprint 的几何意义

Fingerprint 描述的是：“对于这个客户端观察到的物理信号，不同任务类别在 learned latent space 中彼此分离的相对几何模式”。

如果某个 modality 对 class A/B 容易区分，其对应类别中心距离可能较大；如果另一个 modality 对 A/B 的信号差异不明显，对应距离可能较小。因此，同一 physical modality 的多个 client，虽然本地样本和 encoder 参数不同，其 task-conditioned inter-class geometry 有机会形成相似模式；不同 physical modalities 可能形成不同的 class-separation geometry。

这是一种论文方法假设和 empirical motivation，不是严格理论保证。不要声称“同模态一定拥有相同 fingerprint”。

### 4.4 Fingerprint 的 invariance 与边界

假设某客户端 latent 坐标经过 common rigid transform：

\[
z'=Rz+b,
\qquad
R^\top R=I.
\]

则 centroid 变为：

\[
\mu'_{i,c}=R\mu_{i,c}+b.
\]

类别距离满足：

\[
\begin{aligned}
\|\mu'_{i,c}-\mu'_{i,c'}\|_2
&=
\|R(\mu_{i,c}-\mu_{i,c'})\|_2 \\
&=
\|\mu_{i,c}-\mu_{i,c'}\|_2.
\end{aligned}
\]

因此 class-centroid-distance fingerprint 对以下 common rigid coordinate transforms 不变：

- translation；
- orthogonal rotation；
- reflection。

这解释了为什么它比直接使用 centroid absolute coordinates 更适合比较独立训练的 client latent spaces。

边界也必须明确：该 fingerprint 不对 arbitrary scaling、arbitrary affine transformation 或 arbitrary nonlinear latent transformation 不变。准确表述应为：class-centroid-distance fingerprint removes sensitivity to translations and common orthogonal changes of latent basis, rather than providing invariance to arbitrary independently learned representations。

### 4.5 Fingerprint 标准化

对当前 formal unit 内所有 client fingerprints，按 fingerprint dimension 做 z-score：

\[
\tilde f_{i,k}
=
\frac{f_{i,k}-\mu_k}{\sigma_k}.
\]

若某维标准差为 0，实现使用 1 作为 denominator fallback。标准化的动机是：不同 class-pair distance dimensions 可能具有不同数值尺度，z-score 可防止大尺度维度主导后续 Euclidean clustering。

| Step | Input | Operation | Output |
| --- | --- | --- | --- |
| Client pretraining | local unimodal labeled samples | supervised CE | independent encoder \(E_i\) |
| Latent extraction | local samples | \(z=E_i(x)\) | 128-d representations |
| Class geometry | latent + labels | class centroids | \(\mu_{i,c}\) |
| Fingerprint | class centroids | pairwise Euclidean distance | \(f_i\) |
| Standardization | all client fingerprints in unit | dimension-wise z-score | \(\tilde f_i\) |
| Discovery | standardized fingerprints | ISODATA / KMeans / GMM | `pred_cluster` |

### 4.6 聚类方法

| Method | Q known? | Q selection | Role |
| --- | --- | --- | --- |
| ISODATA | No | adaptive split/merge | primary unknown-Q method |
| KMeans-2/3/4/5 | Yes, fixed K | manually fixed K | fixed-K references |
| Auto-KMeans | No | silhouette | unknown-Q comparison |
| GMM+BIC | No | minimum BIC | unknown-Q comparison |

`kmeans_K` 使用 `KMeans(n_clusters=K, random_state=42, n_init=10)`。`auto_kmeans` 在 `(2,3,4,5,6,7,8)` 中用 silhouette 选 K，分数相同取较小 K。`gmm_bic` 在 `(2,3,4,5,6,7,8)` 中用 full-covariance GaussianMixture 的 BIC 选 Q，BIC 相同取较小 Q。

不要把 fixed-K KMeans 写成 Ours primary unknown-Q solution。

### 4.7 ISODATA

| Parameter | Meaning |
| --- | --- |
| `initial_clusters` | initial K，当前为 2 |
| `q_max` | maximum clusters，当前为 8 |
| `min_cluster_size` | minimum allowed cluster size，当前为 2 |
| `split_std_threshold` | split criterion 中最大维标准差阈值 |
| `merge_center_distance_threshold` | merge criterion 中中心距离阈值 |
| `split_gamma` | split offset，沿最大标准差维度偏移 |
| `p_max` | maximum merges per iteration，当前为 2 |
| `max_iter` | maximum iterations，当前为 20 |

ISODATA 初始化先运行 KMeans。之后使用 `alternate_split_merge` schedule：奇数轮尝试 split，偶数轮尝试 merge。split 同时要求簇大小足够、最大维标准差超过阈值、簇内平均距离超过全局平均距离；merge 合并中心距离低于阈值的候选簇对。

当前冻结 dataset-level thresholds：

| Dataset | `split_std_threshold` | `merge_center_distance_threshold` | `split_gamma` |
| --- | ---: | ---: | ---: |
| UCI-HAR | 1.3166753135621547 | 0.46232569217681885 | 0.25 |
| MHEALTH | 1.0334122627973557 | 6.805460495874286 | 0.5 |
| PAMAP2 | 0.44237129390239716 | 1.4517733454704285 | 0.5 |
| IEMOCAP | 0.7683531045913696 | 2.1845233673229814 | 0.5 |

Threshold search 是 development-only；formal discovery 使用已经冻结的 dataset-level thresholds。Hidden truth 不参与正式 cluster formation。

### 4.8 C1 正式输出与 post-hoc metrics

| Information | Fingerprint | Clustering | Post-hoc metrics | Stage3 Ours |
| --- | --- | --- | --- | --- |
| `client_id` | Yes | Yes | Yes | Yes |
| training samples | Yes | No | No | Yes |
| training labels | Yes | No | No | binding uses labels |
| fingerprint | output | Yes | Yes | No |
| `pred_cluster` | No | output | Yes | scheduling only |
| `hidden_modality` | No | No | Yes | No |
| true Q | No | No | Yes | No |

Discovery 的 post-hoc metrics 包括 `q_hat`、`true_q`、`q_correct`、ARI、NMI、Hungarian accuracy、exact partition 与 cluster sizes。它们用于分析 C1 效果，不是 Ours 的训练输入。

### 4.9 C1 到 Stage3 的正式接口

C1 到 C2 的正式接口只有：

```text
assignments.csv
```

schema 固定为：

```text
client_id,pred_cluster
```

Stage3 的 `scheduler=ours` 只读取该文件中的 `pred_cluster` 来构造调度分组。

## 5. C2：No-D2D Modality-Cluster-Aware Training

### 5.1 三种 scheduler

每 round 固定总客户端预算：

\[
B=\text{clients\_per\_round}.
\]

| Scheduler | Group information | Hidden truth? | Same total B? |
| --- | --- | --- | --- |
| RandomSL | none | No | Yes |
| Ours | predicted cluster | No | Yes |
| Oracle | true modality | Yes | Yes |

Predicted clusters influence scheduling only。禁止用于 model topology、projection、fusion slot、classifier、binding slot 或 formal test routing。

### 5.2 固定总客户端预算

训练脚本中的 communication budget 由 `--clients-per-round B` 显式设置。默认论文配置使用：

| Dataset | `clients_per_round` B |
| --- | ---: |
| UCI-HAR | 4 |
| MHEALTH | 8 |
| PAMAP2 | 6 |
| IEMOCAP | 6 |

`B` 可以为开发实验或消融实验自行设置；同一组可比实验中 Random、Ours、Oracle 必须使用完全相同的 \(B\)。Training artifact 路径会在 `clients_per_modality_<N>` 后记录该预算，例如 `B4` 或 `B6`。这些 \(B\) 值不是 Ours 的输入。不要描述为 Ours 运行时读取 true \(Q\) 或按 `clients_per_cluster_per_round x q_hat` 设置预算。

`mytools/runs/3training.sh` 和 `mytools/runs/nohup-datasets/*.sh` 在 training 段通过脚本内 `for m in ...` 扫描 B：UCI-HAR 默认 `4 2 3`，MHEALTH 默认 `8 4 5`，PAMAP2/IEMOCAP 默认 `6 3 4`。自定义时直接修改对应数据集的 `for m in ...`；partition 和 discovery 不设置 B。`mytools/paper-related/summarize_paper_results.py` 的 `--clients-per-round` 必须与要汇总的 training `B<B>` 目录一致；可传单个全局值，例如 `--clients-per-round 6`，也可传 dataset-specific 映射，例如 `--clients-per-round uci_har=4 mhealth=8 pamap2=6 iemocap=6`。

对 group-aware scheduler：

- 若 \(B<\hat q\) 或 \(B=\hat q\)，每轮覆盖轮转后的前 \(B\) 个 groups；
- 若 \(B>\hat q\)，先给每组分配基本预算，再把余量按轮转顺序分配；
- 组内按打乱后的 client cursor 取客户端；
- 每轮保证选择 exactly \(B\) 个 distinct clients。

### 5.3 Common-label multi-label weak binding

设本轮 scheduler 选出：

\[
S_t=\{i_1,\dots,i_B\}.
\]

client \(i\) 的本地 label support 为：

\[
\mathcal Y_i.
\]

共同标签为：

\[
\mathcal C_t
=
\bigcap_{i\in S_t}
\mathcal Y_i.
\]

如果：

\[
\mathcal C_t=\varnothing,
\]

则该 round 不优化。如果非空，所有 common labels 都参与，而不是随机只选一个 label。

设：

\[
K_t=|\mathcal C_t|,\qquad m=\text{local batch size}.
\]

base 和 remainder 为：

\[
a=\lfloor m/K_t\rfloor,\qquad r=m\bmod K_t.
\]

每个 common class 获得 \(a\) 或 \(a+1\) 个 local samples，remainder 跨 rounds deterministic rotation。所有 selected clients 使用相同 label set、per-label counts 和 target layout，但 sample indices 独立抽取；若某客户端某类样本不足，则 sample with replacement。

### 5.4 Split Learning cut 与梯度返回

对于统一 batch position \(j\)，不同 selected clients 的第 \(j\) 个样本具有同一 class label \(y_j\)。客户端计算：

\[
h_{i,j}=E_i(x_{i,j}).
\]

服务器构造 label-conditioned weak multimodal set：

\[
\mathcal W_j
=
\{h_{i,j}\mid i\in S_t\}.
\]

这些样本具有 same semantic label，但不是 naturally paired。

Split Learning cut 定义为：

\[
\tilde h_i
=
\operatorname{detach}(h_i),
\qquad
\tilde h_i.requires\_grad=True.
\]

服务器计算：

\[
\tilde h_i
\rightarrow P
\rightarrow F
\rightarrow G
\rightarrow C,
\qquad
\mathcal L=\mathrm{CE}(\hat y,y).
\]

server backward 得到：

\[
g_i
=
\frac{\partial \mathcal L}{\partial \tilde h_i}.
\]

客户端再执行：

\[
h_i.backward(g_i).
\]

server optimizer 与 client optimizer 是分开的。论文协议可描述为 selected distributed clients logically perform local computation in parallel；但当前 implementation 是 single-process sequential GPU simulation，不提供真实并行网络通信。

### 5.5 Server projection / fusion / backbone / classifier

| Component | Architecture | Output |
| --- | --- | --- |
| Client encoder | dataset/modality-specific | 128 |
| Shared projection \(P\) | `Linear(128,128) + LayerNorm + GELU` | 128 |
| Fusion \(F\) | `mean` / `attention` / `deepsets` / `set_transformer` | 128 |
| Shared backbone \(G\) | `Linear(128,128) + GELU + Dropout` | 128 |
| Classifier \(C\) | `Linear(128,num_classes)` | logits |

| Fusion | Core mechanism | Variable cardinality | Permutation invariant |
| --- | --- | --- | --- |
| `mean` | masked mean pooling | Yes | Yes |
| `attention` | element-wise MLP score + masked softmax weighted sum | Yes | Yes |
| `deepsets` | \(\rho(\mathrm{mean}(\phi(x)))\) | Yes | Yes |
| `set_transformer` | self-attention block + learned seed PMA pooling | Yes | Yes |

当前代码没有 cluster-specific fusion、cluster-specific classifier 或按 cluster 分开的 projection。

### 5.6 Training objective 与 optimizer

Stage3 training objective 是 weak semantic sets 上的 supervised classification cross entropy：

\[
\mathcal L_t=\mathrm{CE}(C(G(F(P(\tilde H_t)))), y_t).
\]

训练配置：

| Dataset | Batch size | Client LR | Server LR | Class weighting | Dropout | B |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| UCI-HAR | 64 | `2e-4` | `2e-4` | `none` | 0.2 | 4 |
| MHEALTH | 64 | `2e-4` | `2e-4` | `inverse_sqrt` | 0.15 | 8 |
| PAMAP2 | 64 | `1e-4` | `1e-4` | `inverse_sqrt` | 0.2 | 6 |
| IEMOCAP | 32 | `1e-4` | `1e-4` | `inverse_sqrt` | 0.3 | 6 |

其他统一设置：

| Item | Value |
| --- | --- |
| `global_rounds` | 200 |
| `steps_per_round` | 1 |
| `weight_decay` | `1e-4` |
| `max_grad_norm` | 5.0 |
| Optimizer | AdamW |
| Training seed | 101 |
| `eval_every` | 5 |

### 5.7 单轮训练完整过程

| Step | Operation | Uses hidden modality? |
| --- | --- | --- |
| 1 | scheduler 选择 \(B\) 个 clients | Ours: No；Oracle: Yes |
| 2 | 计算 selected clients 的 label intersection | No |
| 3 | 按 all common labels 分配 local batch | No |
| 4 | selected client encoders 顺序前向 | No |
| 5 | server projection / fusion / backbone / classifier | No |
| 6 | CE loss 与 server backward | No |
| 7 | cut gradient 返回各 client encoder | No |
| 8 | 写入 round-level training log | post-hoc fields 可使用 hidden modality |

## 6. Formal Paired Multimodal Inference

### 6.1 为什么测试可以使用 naturally paired multimodal samples

训练设定不要求 distributed clients 间存在 naturally paired samples；但最终任务是多模态分类，因此 formal test 使用 naturally paired multimodal samples 是 intended final task。该设置检验训练得到的 client encoders、server projection、fusion、backbone 与 classifier 能否在真实配对多模态输入上工作。

### 6.2 Evaluation encoder bank

Formal test 使用 `true-modality.csv` 的 true modality name 构造 evaluation encoder bank。该用途是 provenance：把同一真实 physical modality 下的训练后 client encoders 汇集起来，用于测试该 modality 的输入。

这不是 Ours 训练输入，也不是 discovery routing。

### 6.3 Projection 后的 modality-wise ensemble

对于 physical modality \(q\)，测试样本为 \(x_q\)。该 modality 有 trained encoder bank：

\[
E_{q,1},\dots,E_{q,K_q}.
\]

先计算：

\[
h_{q,k}=E_{q,k}(x_q),
\]

再经过 shared projection：

\[
z_{q,k}=P(h_{q,k}).
\]

然后做 modality-wise ensemble：

\[
z_q
=
\frac{1}{K_q}
\sum_{k=1}^{K_q}
z_{q,k}.
\]

注意：ensemble happens after shared projection。

### 6.4 训练与测试使用同一个 fusion

最终推理为：

\[
\{z_1,\dots,z_Q\}
\rightarrow
F
\rightarrow
G
\rightarrow
C.
\]

Training 和 formal paired testing 使用 same fusion type、same learned fusion parameters、same projection、same backbone、same classifier。

训练输入 set 是 distributed clients 形成的 weak semantic sets；测试输入 set 是 naturally paired physical modalities。二者统一到同一接口：

\[
[B,S,128]\rightarrow [B,128].
\]

Variable-cardinality fusion 的作用是：当 training set cardinality 与 formal test physical modality count 不同时，仍可使用同一个 fusion topology。

### 6.5 Test-time 禁止的 routing

Formal test 不使用：

- `pred_cluster`；
- `q_hat`；
- `assignments.csv`；
- discovery routing；
- Hungarian mapping；
- test-label routing；
- weak binding。

Test label 只用于计算 Accuracy、Macro-F1、Weighted-F1。

## 7. 正式实验协议

### 7.1 Formal units

| Dataset | Units | Number of units |
| --- | --- | ---: |
| UCI-HAR | `repeat_01` ... `repeat_05` | 5 |
| MHEALTH | `fold_01` ... `fold_05` | 5 |
| PAMAP2 | `fold_01` ... `fold_08` | 8 |
| IEMOCAP | `fold_01` ... `fold_05` | 5 |

### 7.2 Training rounds / seed / evaluation interval

| Item | Formal setting |
| --- | --- |
| Training trajectories | one per unit per condition |
| Training seed | 101 |
| Rounds | 200 |
| Intermediate evaluation | rounds 5, 10, ..., 200 |
| Official final endpoint | round 200 |
| Earlier probes | diagnostic only |

### 7.3 Dataset-specific batch / LR / B

| Dataset | Batch size | Client LR | Server LR | Class weighting | Dropout | B |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| UCI-HAR | 64 | `2e-4` | `2e-4` | `none` | 0.2 | 4 |
| MHEALTH | 64 | `2e-4` | `2e-4` | `inverse_sqrt` | 0.15 | 8 |
| PAMAP2 | 64 | `1e-4` | `1e-4` | `inverse_sqrt` | 0.2 | 6 |
| IEMOCAP | 32 | `1e-4` | `1e-4` | `inverse_sqrt` | 0.3 | 6 |

### 7.4 Fusion variants

Formal Stage3 支持四种 fusion variants：`mean`、`attention`、`deepsets`、`set_transformer`。它们共享同一 projection / backbone / classifier topology，只替换 set fusion module。

### 7.5 Final metrics

Formal final metrics 写入 `metrics_final.json`：

| Metric | Definition |
| --- | --- |
| `accuracy` | paired test accuracy |
| `macro_f1` | macro-averaged F1 |
| `weighted_f1` | support-weighted F1 |
| `num_test_samples` | paired test sample count |

### 7.6 Convergence 与 60/75/90% targets

Target metric 为 Macro-F1。对 unit \(u\)：

\[
\tau_{u,\alpha}
=
\alpha M^{Oracle}_{u,200},
\qquad
\alpha\in\{0.60,0.75,0.90\}.
\]

First crossing 定义为：

\[
R_{u,\alpha}
=
\min
\{
r:
M_u(r)
\ge
\tau_{u,\alpha}
\}.
\]

若未达到目标，则 `target_reached=false`，round/time 为空。Target time 使用 `cumulative_training_seconds`，不包含 diagnostic evaluation time。

### 7.7 Post-hoc modality coverage

`posthoc_coverage.csv` 使用 hidden true modality 计算每轮真实模态覆盖情况。该文件用于解释 C2 调度机制是否提升真实 modality coverage；hidden modality 不参与 Ours scheduling 以外的训练决策，且 Ours scheduling 使用的是 `pred_cluster` 而不是真实模态。

## 8. 输出文件与论文结果映射

### 8.1 Stage1

| Artifact | Scientific role |
| --- | --- |
| `partition.json` | Stage1 split protocol、modalities 与 client canonical sample indices |
| `true-modality.csv` | truth-only provenance，用于 oracle、discovery post-hoc、Stage3 post-hoc 与 evaluation bank |

### 8.2 Stage2

| Artifact | Scientific role |
| --- | --- |
| `fingerprints/raw.csv` | unstandardized class-centroid-distance fingerprints |
| `fingerprints/standardized.csv` | clustering input |
| `fingerprints/standardization.json` | z-score statistics |
| `fingerprints/before_clustering.pdf` | true-modality grouping visualization |
| `methods/<method>/assignments.csv` | C1 to C2 interface |
| `methods/<method>/discovery.json` | C1 metrics and method metadata |
| `methods/<method>/after_clustering.pdf` | predicted-cluster grouping visualization |

`tools/discovery/search_isodata.py` 和 `mytools/runs/2-0discovery-search-isodata.sh` 仅用于 development-only ISODATA 阈值重校准；它们读取当前 `standardized.csv` 与 `true-modality.csv`，输出到 `local/development/discovery_search/<dataset>/`，不属于默认 formal simple pipeline。

### 8.3 Stage3

| Artifact | Scientific role |
| --- | --- |
| `config.json` | protocol / provenance |
| `training_log.csv` | round-level training behavior |
| `posthoc_coverage.csv` | true modality coverage mechanism analysis |
| `convergence.csv` | diagnostic trajectory |
| `metrics_final.json` | formal round-200 result |
| `run_summary.json` | run-level summary |
| `checkpoint_final.pt` | optional debug artifact，仅显式 `--save-checkpoint` 时生成 |

### 8.4 Paper-related outputs

| Source artifact | Paper usage |
| --- | --- |
| `partition.json` / `true-modality.csv` | dataset configuration 与 truth-only provenance |
| `methods/<method>/discovery.json` | Table II discovery metrics |
| `metrics_final.json` | Table III final performance |
| `convergence.csv` | Fig.3 与 Table IV convergence |
| `training_log.csv` / `posthoc_coverage.csv` / `run_summary.json` | scheduling mechanism analysis |
| `mytools/paper-related/paper_results/audit/paper_result_source_manifest.csv` | source completeness / provenance |

Paper-related 汇总直接读取上述 raw formal artifacts，默认 main-paper conditions 为 `random`、`ours_isodata`、`oracle`，并要求每个 run 的 `round=200` 且 `training_completed=true`。

## 9. 论文撰写时必须保持的实现边界

| Topic | 可以写 | 不应该写 |
| --- | --- | --- |
| Fingerprint invariance | invariant to translation and common orthogonal basis changes | invariant to arbitrary representation transformations |
| Unknown-Q | ISODATA does not require true Q as clustering input | all compared clustering methods are unknown-Q |
| Training pairs | label-conditioned weak semantic binding | naturally paired multimodal training |
| Cluster role | predicted clusters influence scheduling | predicted clusters define model slots or test routing |
| Oracle | upper bound scheduler using hidden modality | part of deployable Ours |
| Test | formal naturally paired multimodal inference | cluster-routed test inference |
| Parallelism | logical synchronous multi-client Split Learning protocol | current implementation provides real parallel network communication |
| D2D | C3 is a future/later-stage direction in this No-D2D document | active Stage3 already implements D2D acceleration |
| Communication budget | dataset-level externally fixed \(B\), same for all schedulers within a dataset | Ours reads true \(Q\) to set runtime budget |

推荐论文表述应保持温和：C1 的 fingerprint 是 task-conditioned empirical signal；C2 的 scheduling 使用 predicted clusters 改善每轮 group coverage；Stage3 的训练是 No-D2D、common-label weak binding、single-process sequential simulation of Split Learning。不要把实现没有提供的真实并行通信、D2D 加速、cluster-specific model routing 或任意 representation invariance 写入当前方法。
