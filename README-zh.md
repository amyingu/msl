# MSL：未知模态多模态 Split Learning

本仓库实现论文的三项工作：未知模态数下的客户端指纹聚类、由预测簇驱动的多模态 Split Learning，以及同轮已调度客户端之间的 D2D 编码器后缀卸载。D2D 是基于真实计算/字节 Profile 的事件级时间仿真，不是将 PyTorch 模型部署到真实多机。

正式参数的唯一来源是 `msl/config.py`：四个数据集、种子 101/202/303、200 轮、R0/R10/.../R200 评估、AdamW、每个真实模态十个客户端，以及主实验中“每个预测簇每轮一名客户端”。

## 环境与原始数据

使用 Python 3.10+。先安装与主机/CUDA 匹配的 PyTorch，再安装其余依赖：

```bash
pip install -r requirements.txt
```

将有授权的原始数据放在：

```text
data/raw/UCI-HAR/
data/raw/MHEALTH/
data/raw/PAMAP2/
data/raw/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release/
```

IEMOCAP 的外部特征模型缓存位于 `data/raw/IEMOCAP/model_cache/`。原始数据与结果目录均被 Git 忽略。

一次新的正式复现必须使用新的输出根目录，例如 `outputs/paper-run-01`。训练和时间 CSV 不会静默覆盖已有正式文件。

## 从原始数据复现主实验

仓库只有三个公开实验入口。默认不指定数据集、方法或种子时，处理四个数据集：

```bash
python experiment/prepare.py --data-root data/raw --output-root outputs/formal --device auto
python experiment/train.py --output-root outputs/formal --device auto
python experiment/simulate.py --stage profile --output-root outputs/formal
python experiment/simulate.py --stage timing --output-root outputs/formal
```

必须按此顺序运行。后续入口不会隐式运行上游入口；若缺少产物会直接报错。

主实验为 `M1`，即每个预测簇每轮调度一名客户端。它生成：

- 4 数据集 × 8 方法 × 3 种子 = 96 份分类训练 CSV；
- 4 数据集 × 4 时间策略 × 3 种子 = 48 份时间曲线 CSV；
- 4 数据集 × 3 种子 = 12 份 D2D 配对事件 CSV。

`M2`、`M3` 是可选的调度规模消融，分别代表每个预测簇每轮 2、3 名客户端，不计入上面的主实验数量。

## 输出目录与文件含义

一次完整主实验的核心目录如下。`<dataset>` 为 `uci_har`、`mhealth`、`pamap2` 或 `iemocap`；`<seed>` 为 101、202 或 303。

```text
outputs/formal/
├── prepare_manifest.json
├── preparation/
│   ├── <dataset>/
│   │   ├── dataset.pt
│   │   ├── partition.json
│   │   ├── formal_modality.csv
│   │   ├── encoders/client_XXX.pt
│   │   ├── fingerprint.csv
│   │   └── discovery/
│   │       ├── assignments.csv
│   │       ├── metrics.csv
│   │       └── isodata.json
│   │   └── hdc/{encoded.pt,encoded.json}
├── profiles/
│   ├── manifest.json
│   ├── measurements/{client_stages.json,server.json,hdc.csv}
│   └── simulation/client_compute_reports.json
├── training/
│   └── M1/
│       ├── schedule_budget.csv
│       └── <dataset>/<method>/seed_<seed>.csv
└── d2d/
    └── M1/<dataset>/seed_<seed>/
        ├── ours_no_d2d.csv
        ├── ours_d2d.csv
        ├── load_balance.csv
        ├── hdc.csv
        └── ours_d2d_pairings.csv
```

若运行调度规模消融，`training/M2`、`training/M3` 以及 `d2d/M2`、`d2d/M3` 具有同样结构。

### 根目录 manifest

- `prepare_manifest.json`：准备命令的实参、Git commit、开始/结束时间、处理的数据集及成功/失败状态。
- `logs/`、`*_SUCCESS`：如存在，是外部批处理或人工运行留下的日志/标记，不是后续程序的输入，也不是论文结果。

### `preparation/<dataset>/`：固定数据和模态发现

- `dataset.pt`：由原始数据生成的固定训练/测试张量、标签、输入形状与序列长度。
- `partition.json`：固定客户端划分、客户端样本索引、编码器类型与模态顺序。
- `formal_modality.csv`：真实模态审计表。它只允许用于数据构建、完整配对测试代表选择和聚类独立审计，不能用于服务器训练、分组修正、调度或 D2D 决策。
- `encoders/client_XXX.pt`：客户端独立预训练后的编码器 checkpoint；后续神经训练从这里加载。
- `fingerprint.csv`：标准化后的客户端指纹；第一列为 `client_id`，其余列为类别中心距离特征。
- `discovery/isodata.json`：本数据集 ISODATA 搜索得到的分裂/合并阈值。
- `discovery/assignments.csv`：`client_id,method,pred_cluster`。包含 ISODATA、KMeans-2/3/4、GMM+BIC 五种方法的预测簇标签。
- `discovery/metrics.csv`：独立聚类审计。字段为 `method,q_hat,true_q,q_correct,ari,nmi,hungarian_acc,exact_partition`；仅用于报告发现质量。
- `hdc/encoded.pt`：静态 HDC 客户端编码缓存；`encoded.json` 记录输入签名、大小与构建时间。它是准备产物，不是训练性能结果。

### `profiles/`：一次校准、多次时间仿真

- `measurements/client_stages.json`：每种客户端编码器合法 stage 的前向/反向 cycles/sample、激活/梯度字节、参数/缓冲区字节和优化器开销。
- `measurements/server.json`：神经服务器与 HDC 服务器的测量时间，按数据集和 `M1/M2/M3` 分类。
- `measurements/hdc.csv`：静态 HDC 编码的 cycles/sample 与输出字节数。
- `simulation/client_compute_reports.json`：按 `client_id` 分发的**不含真实模态名称**的 opaque compute-profile ID，以及 stage/HDC profile catalog。D2D 调度只消费该文件的 ID 和测量值。
- `manifest.json`：Profile 协议版本、来源 preparation 路径、成功状态、每个 Profile 的 SHA256 和 HDC 校准来源信息。时间模拟会校验它。

Profile 只要架构、合法切分点、输入形状/序列处理、dtype、协议字节和校准环境不变即可复用。改变模拟 CPU 频率或无线参数无需重新 Profile；改变模型或输入则必须重新校准。

### `training/M*/`：真实分类训练结果

- `schedule_budget.csv`：每个数据集/方法的发现来源、预测簇数 `q_hat`、每簇客户端数、每轮总预算、调度规则与融合规则。它说明 `M1/M2/M3` 到底调度了多少客户端。
- `<dataset>/<method>/seed_<seed>.csv`：正式分类曲线：

  ```csv
  round,accuracy,macro_f1,weighted_f1
  ```

  包含 R0 到 R200 共 21 行。方法为 `isodata`、`kmeans_2`、`kmeans_3`、`kmeans_4`、`gmm_bic`、`random`、`load_balance`、`hdc`。

`isodata`、KMeans、GMM 使用预测簇槽位融合、R0 参考编码器复制和每十轮兼容浮点 state 聚合；`random` 仅借用 ISODATA 的簇数量作为均匀采样预算，采用无槽位均值融合，不进行初始化复制或聚合；LB 使用 ISODATA 组织但以 CPU 频率分配 ragged batch；HDC 使用同一 ISODATA 调度和可训练服务器，但客户端编码器是静态的。

### 投稿对比基线

新增方法按需启用。原来的八种训练条件和四种计时策略仍按默认配置执行。以下示例用已有的 `preparation/` 在独立目录跑 UCI-HAR 的短实验。把两个入口的 `--rounds 10` 和 `--seed 101` 都去掉即可运行默认 200 轮、三个种子。可重复添加 `--dataset`。

```bash
src=outputs/formal/preparation
out=outputs/comparisons
python experiment/train.py --source-root "$src" --output-root "$out" --dataset uci_har \
  --method fedavg_lf --method cool_inspired --method mu_splitfed --method isodata \
  --seed 101 --rounds 10 --device auto
python experiment/simulate.py --stage profile --source-root "$src" --output-root "$out" --dataset uci_har
python experiment/simulate.py --compare-csfl-g --source-root "$src" --output-root "$out" \
  --dataset uci_har --seed 101 --rounds 10
```

| 方法 | 实现和限制 |
|---|---|
| `fedavg_lf` | 已知真实模态。在全部客户端中均匀无放回抽样，各模态内按本地训练集大小平均更新，测试时等权平均各模态的类别概率。未参与的模态保留上一轮状态。 |
| `cool_inspired` | 已知真实模态。使用固定总人数的 MOCS 适配版，按模态容量重分溢出名额。组内等权平均。对当轮共有类别独立加权重采样，每类生成 4 组特征训练注意力融合头。缺模态或无共同类别时只保留本地更新。 |
| `mu_splitfed` | 继承 ISODATA 分组和调度。单次上传后服务器在同一批特征上更新 5 次，前 4 次分离特征，最后一次回传梯度。客户端只更新一次。 |
| `--compare-csfl-g` | 仿真对照。早完成的设备先从可达慢设备与合法切点中选择双设备预计节省时间最多的方案，只接受正收益。所有配对一起回放，计入链路竞争。 |

两种联邦方法只读取 ISODATA 簇数作为总人数预算的依据，使用真实模态内 ID 最小客户端的编码器和相同种子的分类头初始化。每轮每名入选者用重置的 AdamW 做一次本地更新。COOL-inspired、MU-SplitFed 和 CSFL-G 都是项目适配版。训练 CSV 旁的 JSON 记录每轮参与者、更新或融合信息。联邦方法另存各模态测试指标，通信字段只包含标注的载荷。更新准备产物或方法后使用新输出目录。

已有校准可通过 `--profile-root` 复用。已有 ISODATA 曲线可用 `--results-root <含 M1 的 training 目录>` 直接回放。新对照在真实训练批次上逐模态、逐合法切点检查 CPU 单步等价性，通过后共享 ISODATA 分类曲线。输出位于 `d2d_csfl_g/M*/<dataset>/seed_<seed>/`，包括无卸载、CSFL-G 和 MSL 三条曲线、逐轮 `rounds.csv` 和来源记录 `comparison.json`。短实验统一放在 `development/r10_e10/` 等目录。模拟轮时延含前向、服务器和反向，未含启动、调度计算与定期聚合。曲线的 `round_time_s` 仍表示整个评估区间，逐轮统计请用 `rounds.csv` 的 `round_s`。

### 冻结编码器与调度消融

用已有的 `preparation/` 运行四组 M1 配对实验，并汇总第 200 轮的结果。

```bash
python experiment/train.py --encoder-ablation --dataset uci_har --dataset mhealth --dataset pamap2 --device cuda --output-root outputs/formal
python -m msl.evaluation.encoder_ablation --results-root outputs/formal/ablations/encoder/M1
```

四组都使用 ISODATA 分组、簇内参考编码器初始化和分槽融合，调度预算等于预测簇数。`grouped` 每簇轮选一名客户端。`uniform` 在全部客户端中均匀无放回抽取，缺失槽位补零，同簇特征取均值。这里的 `uniform` 与主实验的 `random` 使用不同的融合方式。

同一调度下，`trainable` 运行标准分割学习并定期聚合。`frozen` 固定参考编码器的参数和 BatchNorm 统计量，关闭客户端 Dropout 和聚合，仅训练服务器。两组用相同批次，冻结组回放相同的服务器 Dropout 随机数状态。差值衡量完整微调流程相对固定特征的收益。

输出位于 `ablations/encoder/M1/<dataset>/<grouped|uniform>/`。每个种子的 JSON 保存更新次数、覆盖轮数及状态校验值。汇总文件 `seed_results.csv` 和 `summary.csv` 以百分数记录指标，`paired_effects.csv` 用百分点表示同一种子下的差值及其均值和样本标准差。只跑部分种子时，汇总命令也需指定对应的 `--seed`。更改数据或预训练权重后请使用新的输出目录。

### `d2d/M*/`：四种策略的时间结果

每个 `<dataset>/seed_<seed>/` 目录都有四条曲线：

- `ours_no_d2d.csv`：ISODATA 神经训练的无卸载事件时钟；
- `ours_d2d.csv`：与 `ours_no_d2d.csv` 使用完全相同分类值，仅替换为 D2D 协作时间；
- `load_balance.csv`：LB 的分类值和 ragged-batch 事件时间；
- `hdc.csv`：HDC 分类值和时间；R0 的 `cumulative_time_s` 包含离线编码成本。

四个 CSV 都具有：

```csv
round,accuracy,macro_f1,weighted_f1,round_time_s,cumulative_time_s
```

其中 `round_time_s` 是上一个评估窗口（通常 10 轮）的累计时长，`cumulative_time_s` 是从 R0 开始的累计时长。

`ours_d2d_pairings.csv` 只记录被接受的协作事件。字段包括轮次、Owner/Helper 客户端 ID、合法 cut、协作前后 Owner 到达时间、协作前后前向同步时间、activation/suffix state/反向参数梯度/缓冲区/协议字节数和端到端距离。空文件（仅表头）表示该 seed 下没有任何候选协作能严格降低完整轮次时间。

## 三个入口的常用命令

准备单个数据集：

```bash
python experiment/prepare.py --dataset uci_har --stage all --data-root data/raw --output-root outputs/formal --device auto
```

训练单个方法和种子：

```bash
python experiment/train.py --dataset uci_har --method isodata --seed 101 --device auto --output-root outputs/formal
```

校准与模拟单个数据集/种子：

```bash
python experiment/simulate.py --stage profile --dataset uci_har --output-root outputs/formal
python experiment/simulate.py --stage timing --dataset uci_har --seed 101 --output-root outputs/formal
```

运行 M1/M2/M3 调度规模消融：

```bash
python experiment/train.py --dataset uci_har --clients-per-cluster 1 --clients-per-cluster 2 --clients-per-cluster 3 --output-root outputs/formal
python experiment/simulate.py --dataset uci_har --seed 101 --clients-per-cluster 1 --clients-per-cluster 2 --clients-per-cluster 3 --output-root outputs/formal
```

敏感性实验可以覆盖 CPU/无线参数，但必须使用独立输出根目录并保留生效参数。例如：

```bash
python experiment/simulate.py --stage timing --dataset uci_har --seed 101 \
  --cpu-min-ghz 0.5 --cpu-max-ghz 1.8 --d2d-bandwidth-ghz 0.8 \
  --output-root outputs/sensitivity-cpu-radio
```

该目录必须已有相匹配的 preparation、training 与 Profile 输入；它不属于正式论文结果。

## 正确性检查

```bash
python -m msl.d2d.validation
```

该回归检查合法切分点、D2D 后缀数值/参数更新等价性、字节计费、opaque compute report 隔离，以及不能降低完整轮次时间的协作必须被拒绝。最终性能优劣不写死在程序中；应从 `metrics.csv`、训练 CSV 和时间 CSV 中实际统计。
