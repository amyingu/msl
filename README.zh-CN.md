# 论文写作参考

创新点摘要见 `paper-core.md`。复现命令见 `README.md`。本文只写论文可用的设定与口径，不替代代码。

当前分支已实现创新点 1（模态结构发现）与创新点 2（模态感知调度），以及层级组感知融合（hierarchical group-aware fusion）。创新点 3（端侧协同加速）尚未实现，写作时不要写成已完成实验。

## 1. 问题设定

场景是单模态客户端（unimodal client）参与多模态任务（multimodal task）的分割学习（Split Learning）：

- 每个客户端物理上只持有一种模态（modality）；
- 客户端群体联合覆盖多种物理模态（physical modality）；
- 本文方法（Ours）不向服务器提供真实模态标签（ground-truth modality label），也不假设模态数已知；
- 训练不要求原生配对的多模态样本（naturally paired multimodal sample）；
- 所有客户端共享同一下游分类任务（downstream classification）。

对照条件：

```text
随机（Random）：身份无关调度
本文方法（Ours）：使用发现得到的簇身份
预言机（Oracle）：使用真实模态身份
```

三者比较的是“身份信息如何进入调度与融合”，而不是只改调度器。

## 2. 三个创新点（写作口径）

### 2.1 无标签的潜在模态簇发现

客户端先独立监督预训练（supervised pretraining），再用编码器（encoder）隐空间构造指纹（fingerprint）。指纹是类别中心两两距离（class-centroid pairwise distance）拼接后的向量，并在同一正式单位（unit）内做按维标准化（z-score）。

在未知模态数时，用 ISODATA 对标准化指纹聚类，得到簇隶属（cluster membership）。固定 K 的 K-Means、自动 K-Means、高斯混合模型加贝叶斯信息准则（GMM+BIC）作为发现对照。

真实模态表（`true-modality.csv`）不进入本文方法的发现与训练身份；它只用于预言机、事后分析（post-hoc analysis）和测试时的物理输入路由（input routing）。

### 2.2 模态感知调度与组感知融合

调度：在发现簇上做固定预算的组轮转（fixed-budget group round-robin），每轮选 B 个不同客户端，尽量覆盖不同簇。预言机在真实模态组上使用同一调度算法。

训练：一轮只做一次调度，再对已选客户端做共同标签弱绑定（common-label weak binding）。各客户端样本标签对齐，但不是同一事件的原生配对。损失为不加权交叉熵（unweighted cross entropy）。客户端编码器与服务器联合训练，但不做联邦平均（FedAvg）。

融合（fusion）名称仍为组注意力（group attention），语义是层级仅组路径：

```text
客户端令牌（client token）
-> 指纹原型条件化（prototype conditioning）
-> 组内注意力（within-group attention）
-> 组间注意力（across-group attention）
-> 共享骨干与分类器（shared backbone and classifier）
```

随机条件把每个被选客户端视为单例组（singleton group），原型为零向量。本文方法使用预测簇与预测组指纹质心。预言机使用真实模态组与对应质心。测试复用训练时冻结的身份与原型，不在测试集上重新聚类。

### 2.3 异构端侧协同加速（规划）

不同客户端编码器计算速度不一致会造成掉队者（straggler），拉长同步分割学习的服务器等待。规划引入端侧协同计算（on-device cooperative computation），在保持客户端模型更新关系正确的前提下缩短等待。当前仓库没有这条系统路径，也没有对应实验结果。

## 3. 数据与正式预算

| 数据集 | 物理模态 | 模态数 Q | 类别数 | 正式单位 |
| --- | --- | ---: | ---: | --- |
| UCI-HAR | 加速度计（accelerometer）、陀螺仪（gyroscope） | 2 | 6 | 5 次重复（repeat） |
| MHEALTH | 加速度计、陀螺仪、磁力计（magnetometer）、心电（ECG） | 4 | 12 | 5 折（fold） |
| PAMAP2 | 加速度计、陀螺仪、磁力计 | 3 | 12 | 8 折留一主体（LOSO） |
| IEMOCAP | 音频（audio）、视频（video）、文本（text） | 3 | 4 | 5 折留一会话（session LOSO） |

每个物理模态正式构造 10 个客户端。阶段 3 训练种子固定为 101。论文均值±标准差（mean±std）只在独立折 / 重复之间统计。

每轮客户端预算 B：

```text
uci_har : {2, 3, 4}，主实验 B=2
mhealth : {4, 5, 8}，主实验 B=4
pamap2  : {3, 4, 6}，主实验 B=3
iemocap : {3, 4, 6}，主实验 B=3
```

每个 B 共 9 个条件：随机、7 个发现变体的本文方法、预言机。

## 4. 评估与记录

测试样本是数据集原生的配对多模态样本。每个检查点（checkpoint）用同一个由种子决定的 B 客户端面板（client panel），因此收敛曲线（convergence curve）反映模型随轮次变化，而不是面板重采样。

- 训练前（round 0）记录一次评估，之后每 5 轮再记（5, 10, …, 200），收敛曲线从初始化画起；训练循环内不在第 1 轮插评测；
- 正式训练 200 轮；
- `metrics_final.json` 直接复用最后一次收敛评估（即第 200 轮）；
- 主指标为宏平均 F1（macro-F1），同时报告准确率（accuracy）与加权 F1（weighted-F1）；
- `system.csv` 记录 No-D2D 基线的逻辑同步代价：各客户端前向/反向时间、屏障等待 `max(·)`、服务器计算、`logical_round_seconds = max(fwd)+server+max(bwd)`。`execution_mode=no_d2d`，`d2d_transfer_count=0`，`update_owner` 均为客户端本人。后续 D2D 用同一文件对比等待缩短与更新归属。

### 4.1 Target / Earliness 指标（方案 A）

不和随机调度（random）比时间。每个正式单位（unit）：

- Oracle 峰值 \(P\)：该单位上 Oracle 收敛曲线的最高主指标；
- 阈值 \(T=\rho P\)，\(\rho\in\{0.60,0.75,0.90\}\)；
- \(r\)：该方法首次达到 \(T\) 的记录轮次；从未达到则未达标；
- 预算提前度（budget earliness）：未达标为 \(0\)，达标为 \((200-r)/(200-0)\)。

因此分数在 \([0,1]\)：训练前达标为 \(1\)，第 200 轮才达标为 \(0\)，越大表示越早达到 Oracle 峰值的给定比例。表中同时给出达标率（hit rate）和达标 fold 上的首次轮次。

完整扫掠期望 621 次阶段 3 运行。论文后处理只读 `results/`，写入：

```text
results/training/paper-results/<dataset>/clients_per_modality_10/B<B>/
```

表格包括性能、调度机制（训练期真实模态全覆盖率）、上述提前度，以及发现质量（估计簇数、ARI、NMI、匈牙利准确率）。

## 5. 结果目录

```text
results/partition/      阶段 1 划分
results/discovery/      阶段 2 指纹与聚类
results/training/original-results/  阶段 3 组注意力训练（代码规定目录）
results/training/paper-results/     论文表图
results/training/实验结果.md        论文表图对照整理
```

阶段 1 / 阶段 2 产物可跨阶段 3 融合定义复用。协议版本字段仍为 `stage3_no_d2d_formal_v3`。
