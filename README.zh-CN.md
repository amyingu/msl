# MSL 项目代码库详细说明

本文档面向论文写作与代码查阅，独立说明当前仓库的真实实现。实验主线以 `src/`、`experiments/`、`tools/` 与当前正式产物目录约定为准；`code/` 与 `local/old-archive/` 下的内容属于历史参考或本地归档，不作为当前复现实验入口。

## 1. 数据集详情

| 数据集名称 | 模态名称 | 使用原生数据还是预处理后的数据 | 划分方式 | 总体样本量 | 任务类型 | 数据集类型 |
| --- | --- | --- | --- | --- | --- | --- |
| UCI-HAR | `acc`、`gyro` | 原生惯性信号；读取 `train/test/Inertial Signals` | 官方 subject-disjoint split；`repeat_01` 至 `repeat_05` 只改变客户端划分 seed | 10299 | 6 类活动分类 | 人类活动识别 |
| MHEALTH | `acc`、`gyro`、`mag`、`ecg` | 原生日志文件；代码内滑窗与训练集统计归一化 | 5-fold subject split；每折 train 8 人、test 2 人 | 5254 | 12 类活动分类 | 人类活动识别 |
| PAMAP2 | `acc`、`gyro`、`mag` | 预处理滑窗缓存；未使用外部特征模型 | 8-fold LOSO；使用 subject 101-108，排除 subject 109 | 19322 | 12 类活动分类 | 人类活动识别 |
| IEMOCAP | `audio`、`video`、`text` | 预处理冻结特征；MFCC、MobileViT-XS、DistilBERT | 5-fold session-LOSO；每折 test 1 个 Session | 5531 | 4 类情感分类 | 情感识别 |

总体样本量指配对样本数。Stage 1 会把每个真实模态拆成单模态客户端，因此 `client_meta.csv` 中各客户端样本数之和会按模态重复计数，不能直接当作配对样本总量。

### 1.1 默认数据目录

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

Stage 1 输出目录：

```text
results/partition/<dataset>/clients_per_modality_<N>/<unit>/
├── dataset_partition.json
├── client_meta.csv
├── train_clients/client_*.pt
└── test_multimodal.pt
```

`train_clients/client_*.pt` 是单模态客户端文件，包含 `client_id`、隐藏真实模态字段 `hidden_modality_id` / `hidden_modality_name`、单模态 `samples`、`labels`、`encoder_type`、`input_shape`；IEMOCAP 还包含 `sequence_lengths`。`test_multimodal.pt` 保存自然配对的多模态测试集。

### 1.2 数据预处理与划分细节

UCI-HAR 读取官方 9 个 inertial signal 文件。`acc` 由 `body_acc_x/y/z` 与 `total_acc_x/y/z` 组成，形状为 `[6,128]`；`gyro` 由 `body_gyro_x/y/z` 组成，形状为 `[3,128]`。标签从官方 `1..6` 映射到 `0..5`。训练 subject 为 `[1,3,5,6,7,8,11,14,15,16,17,19,21,22,23,25,26,27,28,29,30]`，测试 subject 为 `[2,4,9,10,12,13,18,20,24]`。

MHEALTH 读取 `mHealth_subject<SUBJECT_ID>.log`，每行 23 维特征加 1 维标签。按传感器类型拆分：`acc` 使用 9 通道，`gyro` 使用 6 通道，`mag` 使用 6 通道，`ecg` 使用 2 通道。滑窗参数固定为 `window_size=128`、`stride=64`、`min_label_purity=0.6`，丢弃空标签 `0`，标签减 1 后用于 12 类分类。每折先在训练集统计均值和标准差，再用于归一化 train/test。

PAMAP2 预处理读取 protocol subject 文件，先用列均值补全 NaN，再按传感器类型取列：`acc`、`gyro`、`mag` 均为 9 通道。滑窗参数固定为 `window_size=200`、`stride=100`、`min_label_purity=0.6`、`drop_other=True`。使用活动 ID `[1,2,3,4,5,6,7,12,13,16,17,24]` 并重映射为 `0..11`。缓存目录为 `processed/window_cache/sensor_type_w200_s100_purity0p6_dropother/`。当前本地缓存中 subject 101-108 的总窗口数为 19322；正式 loader 会校验缓存元数据，若原始文件变化则要求重新运行 `tools/preprocessing/prepare_pamap2.py`。

IEMOCAP 只保留 `ang`、`hap`、`exc`、`sad`、`neu`，其中 `hap` 与 `exc` 合并为 happy 类；最终标签为 angry、happy_or_excited、sad、neutral。manifest 固定要求 5531 条 utterance。音频使用 16 kHz MFCC，`n_mfcc=40`、`n_fft=400`、`win_length=400`、`hop_length=160`、`n_mels=64`、`max_frames=1200`，长序列通过 adaptive average pooling 压到最大帧数。文本使用 `distilbert-base-uncased` 的 frozen token embeddings，`max_tokens=64`。视频使用 `timm` 的 `mobilevit_xs.cvnets_in1k` frozen frame embedding，`num_classes=0`、`global_pool="avg"`，每条 utterance 取 16 帧，按说话人裁剪左右半屏并保留垂直 `[0.20,0.80]` 区域。三模态缓存形状分别为 `audio [1200,40]`、`video [16,384]`、`text [64,768]`。

## 2. 模态编码器

所有 Stage 2 与 Stage 3 客户端编码器由 `src/MSL/models/encoders.py` 创建，输出 latent 维度固定为 `LATENT_DIM=128`。

| 数据集 | 模态 | 输入形状 | 编码器类型 | 具体参数 |
| --- | --- | --- | --- | --- |
| UCI-HAR | `acc` | `[6,128]` | `temporal_conv_gru` | Conv1d 通道 `(64,128,128)`，kernel `(7,5,3)`；GRU hidden `128`，2 层，双向；attention pooling；dropout `0.2` |
| UCI-HAR | `gyro` | `[3,128]` | `temporal_conv_gru` | Conv1d 通道 `(64,128,128)`，kernel `(7,5,3)`；GRU hidden `128`，2 层，双向；attention pooling；dropout `0.2` |
| MHEALTH | `acc` | `[9,128]` | `temporal_conv_gru` | Conv1d 通道 `(64,128,128)`，kernel `(7,5,3)`；GRU hidden `128`，2 层，双向；attention pooling；dropout `0.15` |
| MHEALTH | `gyro` | `[6,128]` | `temporal_conv_gru` | 同 MHEALTH `acc` |
| MHEALTH | `mag` | `[6,128]` | `temporal_conv_gru` | 同 MHEALTH `acc` |
| MHEALTH | `ecg` | `[2,128]` | `temporal_conv_gru` | 同 MHEALTH `acc` |
| PAMAP2 | `acc` | `[9,200]` | `temporal_conv_gru` | Conv1d 通道 `(64,128,256)`，kernel `(7,5,3)`；GRU hidden `128`，2 层，双向；attention pooling；dropout `0.2` |
| PAMAP2 | `gyro` | `[9,200]` | `temporal_conv_gru` | 同 PAMAP2 `acc` |
| PAMAP2 | `mag` | `[9,200]` | `temporal_conv_gru` | 同 PAMAP2 `acc` |
| IEMOCAP | `audio` | `[1200,40]` | `conv_gru` | Conv1d 通道 `(64,128,256)`，kernel `5`；GRU hidden `256`，2 层，双向；length-aware attention pooling；dropout `0.2` |
| IEMOCAP | `video` | `[16,384]` | `gru` | GRU hidden `256`，2 层，双向；length-aware attention pooling；dropout `0.2` |
| IEMOCAP | `text` | `[64,768]` | `gru` | GRU hidden `256`，2 层，双向；length-aware attention pooling；dropout `0.2` |

`temporal_conv_gru` 的输入为 `[batch, channels, time]`，先经过 Conv1d/BatchNorm/ReLU/Dropout 堆叠，再转为时间序列输入 GRU，最后 attention pooling 并线性投影到 128 维。`conv_gru` 与 `gru` 的输入为 `[batch, time, dim]`；若提供 `sequence_lengths`，GRU 使用 `pack_padded_sequence`，attention pooling 也会 mask padding timestep。

## 3. Discovery 过程

### 3.1 客户端预训练使用的是什么

Stage 2 在每个单模态客户端上独立训练一个监督分类模型 `ClientClassifier`：客户端 encoder 后接 `Linear(128,num_classes)` 分类头。优化目标是本地标签的交叉熵分类损失。预训练结束后只保存 encoder checkpoint，分类头不会进入 Stage 3。

| 数据集 | epochs | batch size | lr | weight decay | class weighting | max grad norm |
| --- | --- | --- | --- | --- | --- | --- |
| UCI-HAR | 5 | 64 | `5e-4` | `1e-4` | `none` | 5.0 |
| MHEALTH | 5 | 64 | `5e-4` | `1e-4` | `inverse_sqrt` | 5.0 |
| PAMAP2 | 5 | 64 | `3e-4` | `1e-4` | `inverse_sqrt` | 5.0 |
| IEMOCAP | 5 | 32 | `2e-4` | `1e-4` | `inverse_sqrt` | 5.0 |

随机种子为 `BASE_SEED + client_index`，其中 `BASE_SEED=42`。优化器为 `Adam`。`inverse_sqrt` 类权重按客户端标签计数的平方根倒数构造，并按出现类别的均值归一化。

### 3.2 Fingerprint 的构造与原理

正式 fingerprint 类型为 `class_centroid_distance`。对每个客户端，代码先用预训练后的 encoder 计算本地全部样本 latent 表征 `z`，再按类别计算 centroid，最后计算所有类别中心两两欧氏距离并展平成向量。若类别数为 `C`，fingerprint 维度为 `C*(C-1)/2`：UCI-HAR 为 15 维，MHEALTH 与 PAMAP2 为 66 维，IEMOCAP 为 6 维。

该构造的直观原理是：同一物理模态下的客户端虽然不暴露模态名，但经过同构任务监督预训练后，其类别间相对几何结构应更接近；不同模态由于观测信号不同，类别可分性和类别间距离模式可能不同。正式聚类只读取标准化后的 fingerprint matrix 与 `client_id`；隐藏真实模态只用于 post-hoc 指标计算。

fingerprint 输出：

```text
results/discovery/<dataset>/clients_per_modality_<N>/<unit>/fingerprints/
├── raw.csv
├── standardized.csv
├── standardization.json
├── fingerprints.json
├── pca_coordinates.npy
├── before_clustering.png
├── before_clustering.pdf
└── client_encoders/client_*.pt
```

`raw.csv` 和 `standardized.csv` 第一列均为 `client_id`，后续列名为 `d_i_j`，表示类别 `i` 与类别 `j` 的 centroid distance。标准化采用当前 unit 内每个 fingerprint 维度的均值和标准差；若某维标准差为 0，则用 1 避免非有限值。

### 3.3 聚类算法介绍

正式方法集合为 `isodata`、`kmeans_2`、`kmeans_3`、`kmeans_4`、`kmeans_5`、`auto_kmeans`、`gmm_bic`。

`kmeans_K` 使用 `sklearn.cluster.KMeans(n_clusters=K, random_state=42, n_init=10)`，直接在标准化 fingerprint 上运行，K 固定为方法名中的数值。

`auto_kmeans` 在候选 K `(2,3,4,5,6,7,8)` 中搜索，跳过 `K >= 样本数` 的候选；每个候选运行同样的 KMeans，并以 silhouette score 最大者作为最终 K，分数相同时选择较小 K。

`gmm_bic` 在候选 Q `(2,3,4,5,6,7,8)` 中搜索，使用 `GaussianMixture(n_components=Q, covariance_type="full", n_init=1, random_state=42)`，选择 BIC 最小的 Q；若 BIC 相同选择较小 Q。

`isodata` 是仓库实现的 canonical-style ISODATA 变体。初始化先运行 KMeans，默认 `initial_clusters=2`、`q_max=8`、`min_cluster_size=2`、`max_iter=20`、`p_max=2`、`random_state=42`、`n_init=10`、`schedule="alternate_split_merge"`。奇数轮尝试 split，偶数轮尝试 merge。split 同时要求簇大小足够、最大维标准差超过 `split_std_threshold`、簇内平均距离 `delta_j` 超过全局平均距离；新中心沿最大标准差维度按 `split_gamma * sigma` 正负偏移。merge 会合并中心距离小于 `merge_center_distance_threshold` 的候选簇对，每轮最多合并 `p_max` 对。小簇会被修复合并到最近的大簇。

当前冻结 ISODATA 阈值：

| 数据集 | `split_std_threshold` | `merge_center_distance_threshold` | `split_gamma` |
| --- | --- | --- | --- |
| UCI-HAR | 1.3166753135621547 | 0.46232569217681885 | 0.25 |
| MHEALTH | 1.0334122627973557 | 6.805460495874286 | 0.5 |
| PAMAP2 | 0.44237129390239716 | 1.4517733454704285 | 0.5 |
| IEMOCAP | 0.7683531045913696 | 2.1845233673229814 | 0.5 |

ISODATA 阈值搜索工具仅用于 development。它对每个正式 unit 取 50% deterministic client subset，构造 9 x 9 x 3 网格搜索 `split_std_threshold`、`merge_center_distance_threshold`、`split_gamma`，选择所有 development unit 上有效且 aggregate silhouette 最大的参数。hidden truth 不参与选择，只在选定后计算 ARI、NMI、Hungarian accuracy、exact partition 等诊断指标。

### 3.4 Discovery 输出与指标

正式 discovery 输出：

```text
results/discovery/<dataset>/clients_per_modality_<N>/<unit>/methods/<method>/
├── assignments.csv
├── discovery.json
├── after_clustering.png
└── after_clustering.pdf
```

`assignments.csv` 仅包含 `client_id,pred_cluster`，是 Stage 3 `ours` 调度的输入接口。`discovery.json` 记录 `q_hat`、`true_q`、`q_correct`、ARI、NMI、Hungarian accuracy、exact partition、cluster sizes 以及方法元信息。

## 4. No-D2D Split Learning 训练过程

### 4.1 Stage 3 输入与默认配置

Stage 3 读取 Stage 1 单模态客户端、Stage 2 保存的预训练 encoder checkpoint，以及自然配对的 `test_multimodal.pt`。当 `scheduler=ours` 时，还读取指定 discovery 方法的 `assignments.csv`；`random` 和 `oracle` 不允许传入 `--discovery-method`。

| 数据集 | batch size | client lr | server lr | class weighting | dropout |
| --- | --- | --- | --- | --- | --- |
| UCI-HAR | 64 | `2e-4` | `2e-4` | `none` | 0.2 |
| MHEALTH | 64 | `2e-4` | `2e-4` | `inverse_sqrt` | 0.15 |
| PAMAP2 | 64 | `1e-4` | `1e-4` | `inverse_sqrt` | 0.2 |
| IEMOCAP | 32 | `1e-4` | `1e-4` | `inverse_sqrt` | 0.3 |

其他固定值包括：`global_rounds=200`、`steps_per_round=1`、`weight_decay=1e-4`、`max_grad_norm=5.0`、优化器 `AdamW`。`device=auto` 的解析顺序为 CUDA、MPS、CPU；显式请求不可用 CUDA 会 fail fast。

### 4.2 SL 的过程是什么

每轮训练流程如下：

1. 调度器采样本轮客户端。
2. `CommonLabelBinder` 构造 common-label weak multimodal batch。
3. 每个被调度客户端 encoder 前向，产生 cut activation `h`。
4. 在 cut 点执行 `h.detach().requires_grad_(True)`，把 cut activation 堆叠为 `[batch, selected_clients, 128]`。
5. 服务器执行 projection、fusion、backbone、classifier 前向，计算交叉熵 loss。
6. server backward 并更新服务器参数。
7. 读取每个 cut activation 上的梯度，逐个对原始客户端 `h.backward(grad)`，再更新客户端 encoder。

论文描述中可以称为 split learning 的 cut activation / gradient exchange。实现层面需要说明：当前代码是单进程顺序仿真，不是多进程或真实网络通信。

### 4.3 被调度客户端是否并行上传给服务器

当前实现不是并行上传。`src/MSL/training/split_learning.py` 中的 `split_learning_step` 依次遍历被调度客户端，顺序执行 encoder 前向、收集 cut activation；服务器端一次性接收堆叠后的 tensor 进行 forward/backward；随后再顺序把梯度回传到各客户端 encoder 并更新参数。因此实验协议模拟了多客户端参与的一轮 split learning，但代码执行方式是单 Python 进程内的顺序计算。

### 4.4 Scheduler 与客户端调度

`random` 每轮从全部客户端中随机无放回采样 `B=clients_per_round` 个客户端。

`ours` 使用 discovery 的 `pred_cluster` 作为调度分组；`oracle` 使用隐藏真实 `hidden_modality_id` 作为调度分组。二者都使用 fixed-total-budget group round-robin scheduler：若 `B <= group 数`，每轮选择轮转后的前 B 个 group 各 1 个客户端；若 `B > group 数`，先给每组分配基本预算，再按轮转顺序分配余数，并在组内按打乱后的游标取客户端。该设计保证每轮总客户端数固定为 B。

`ours` 只把 `pred_cluster` 用于调度分组，不用于 binding、fusion slot、projection ownership、classifier 或测试 routing。

### 4.5 Common-label weak multimodal binding

每轮选出客户端后，`CommonLabelBinder` 取所有被调度客户端本地标签集合的交集，得到 `common_labels`。若交集为空，该轮跳过优化。若非空，则把 batch size 按 common labels 平均分配，余数按游标轮转分配；每个客户端在每个 common label 内采样对应数量的本地样本。这样构成的训练 batch 是 weak / pseudo multimodal sets，标签来自 common label，不是自然配对训练样本。

配置字段中该协议写为：

```text
binding_protocol = all_scheduled_clients_common_label_multi_label
batch_semantics = total_local_samples_per_selected_client_per_round
label_allocation = balanced_all_common_labels_rotating_remainder
```

### 4.6 融合模块使用的是什么

服务器端融合模块由 `--fusion` 选择：

| 融合模块 | 实现细节 |
| --- | --- |
| `mean` | 对 mask 后的 set elements 求平均。 |
| `attention` | `Linear(128,128) + Tanh + Linear(128,1)` 得分后 softmax 加权求和。 |
| `deepsets` | `phi: Linear-GELU-Linear`，masked mean pooling，`rho: Linear-GELU-Linear`。 |
| `set_transformer` | `MultiheadAttention(embed_dim=128,num_heads=4)`，FFN `128->256->128`，两层 LayerNorm，一个 learned seed 通过 PMA 汇聚。 |

这些融合模块都接受 variable-cardinality set 表示和 boolean mask，并在测试中要求 permutation-invariant。

### 4.7 整体多模态模型架构

整体架构由客户端单模态 encoder 与服务器模型 `Stage3Server` 组成：

```text
client encoder -> cut activation h(128)
server shared projection: Linear(128,128) + LayerNorm(128) + GELU
permutation-invariant fusion
shared backbone: Linear(128,128) + GELU + Dropout
classifier: Linear(128,num_classes)
```

四种 fusion 使用同一套 server topology。代码中没有 cluster-specific fusion、cluster-specific classifier 或按 discovery cluster 拆分的服务器分支。客户端 encoder 初始权重来自 Stage 2 fingerprint 阶段保存的监督预训练 encoder checkpoint，并在 Stage 3 继续被训练。

### 4.8 测试流程

训练中每 `eval_every` 轮运行一次 diagnostic paired evaluation；`eval_every=0` 时只保留最终评估。测试读取 Stage 1 的自然配对 `test_multimodal.pt`。对每个真实模态，代码使用该模态对应的所有客户端 encoder 分别编码测试模态输入，再通过 server projection 后对同一模态的多个客户端表示取平均，作为该真实模态的测试表示。随后把所有真实模态表示组成 set，mask 全为真，进入同一个 fusion、backbone、classifier，计算 `accuracy`、`macro_f1`、`weighted_f1` 和 `num_test_samples`。

评估会保存并恢复 Python、NumPy、Torch RNG 状态，并检查 server 参数没有被评估过程修改。评估 routing 使用 `client_meta.csv` 中的隐藏真实模态名构造 encoder bank，不使用 discovery cluster。

### 4.9 输出文件与日志字段

单次训练输出目录：

```text
results/training/<dataset>/clients_per_modality_<N>/<unit>/<condition>/<fusion>/seed_<seed>/
```

`condition` 为 `random`、`oracle` 或 `ours_<discovery_method>`。成功训练至少包含：

```text
config.json
training_log.csv
posthoc_coverage.csv
convergence.csv
metrics_final.json
run_summary.json
checkpoint_final.pt
```

`training_log.csv` 记录每轮 loss、是否优化、被调度客户端、scheduler group coverage、common labels、binding 是否成功、weak set 基数、cut activation 数量和估算字节数等。`posthoc_coverage.csv` 用隐藏真实模态计算每轮真实模态覆盖率。`convergence.csv` 记录评估轮次、成功优化步数、累计训练时间、wall time 与测试指标；`cumulative_training_seconds` 不包含 diagnostic evaluation 时间。

`checkpoint_final.pt` 保存所有客户端 encoder state、client optimizer state、server projection/fusion/backbone/classifier state、server optimizer state、scheduler state、RNG state、resolved config 和 evaluation encoder banks。

### 4.10 聚合与收敛分析

正式聚合默认要求所有 formal units 的 `random`、`ours_isodata`、`oracle` 都存在，且 `metrics_final.json` 中 `round=200`、`training_completed=true`。输出目录：

```text
results/training/<dataset>/clients_per_modality_<N>/_aggregate/scheduler_comparison_<fusion>_B<clients_per_round>/
```

聚合输出：

```text
final_metrics_summary.csv
convergence_summary.csv
target_per_unit.csv
target_summary.csv
coverage_summary.csv
aggregate_manifest.json
```

`final_metrics_summary.csv` 汇总 `accuracy`、`macro_f1`、`weighted_f1` 的均值和总体标准差。`convergence_summary.csv` 按 round 聚合收敛曲线。`target_per_unit.csv` 与 `target_summary.csv` 使用每个 unit 的 Oracle final `macro_f1` 作为上界，检查方法是否达到 `0.60`、`0.75`、`0.90` 三个比例目标。`coverage_summary.csv` 汇总真实模态覆盖率、scheduler group coverage、成功和跳过步数。

## 5. 论文撰写可引用的实现边界

当前代码实现的是 No-D2D 设定：训练阶段不使用设备到设备的数据交换，也不使用自然配对训练样本；只通过共同标签构造 weak multimodal set。Discovery 阶段的隐藏真实模态只用于可视化和 post-hoc 指标，不参与正式聚类输入。`ours` 使用发现得到的 cluster 仅改变客户端调度覆盖，不改变模型结构、融合模块或测试 routing。

需要谨慎表述的地方：客户端并行通信并未在代码中实现，当前为单进程顺序仿真；PAMAP2 当前本地缓存曾被读取到 stale 校验错误，正式复现实验前应重新运行 `tools/preprocessing/prepare_pamap2.py` 以确保缓存元数据和原始文件一致。
