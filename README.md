# MSL

本仓库实现单模态客户端—多模态服务器场景下的模态发现、聚类调度和 D2D 慢客户端加速实验。客户端只执行本模态编码器；服务器根据发现的客户端分组数量动态构造 concat 融合入口，不同客户端的数据只做标签级弱对齐，不要求事件级对齐。

## 冻结实验协议

- 数据集：UCI-HAR、MHEALTH、PAMAP2、IEMOCAP。
- 每个真实模态 10 个客户端；客户端先本地预训练 5 轮，再由类中心两两距离构造模态指纹。
- 模态发现/调度方法：Random、KMeans-2、KMeans-3、KMeans-4、GMM+BIC、Ours-ISODATA。
- D2D 对比方法：Ours-no-D2D、LB、HDC、Ours-D2D。
- 调度使用三个每簇客户端倍数 `M ∈ {1,2,3}`。聚类方法的总预算为 `B=M×Q̂_method`；Random 使用 `B=M×Q̂_ISODATA`，随机种子为 `101/202/303`，每组训练 200 个通信轮次。
- 调度训练从 5 轮预训练得到的客户端 encoder 权重开始；客户端 encoder 和新初始化的服务器模型随后共同训练。
- 聚类方法使用其实际发现的 `Q̂` 个簇构造 `Q̂` 个融合槽；客户端在训练和测试时始终进入其预测簇对应的槽，同簇多客户端均值池化，当前轮缺失的预测簇槽填零。Random 没有簇身份，使用 `B` 个位置槽；集中式对照使用真实模态数 `Q` 个槽。
- 每个评估点使用与训练状态独立、固定 seed 的方法自身调度器生成测试 panel，直到全部客户端至少出现一次；测试 panel 不使用真实模态分组。测试样本仍是同一事件的配对数据行，服务器只使用客户端预测簇决定融合槽。
- HDC 只替换客户端 encoder，其数据划分、ISODATA 分组、调度、弱对齐、固定槽融合和服务器分类流程不变。

所有冻结常量以 [`src/msl/protocol.py`](src/msl/protocol.py) 和 [`configs/d2d.json`](configs/d2d.json) 为准。

## 环境

建议使用项目约定的 Conda 环境：

```bash
conda create -n msl python=3.11 -y
conda activate msl
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
```

GPU 训练需要与本机 CUDA 匹配的 PyTorch。若 `pip` 默认安装的 PyTorch 不匹配，应先按 PyTorch 官方方式安装对应构建，再执行 requirements 安装。

## 数据目录

将原始数据放在以下位置：

```text
local/datasets/
├── UCI-HAR/
│   ├── train/Inertial Signals/
│   └── test/Inertial Signals/
├── MHEALTH/
│   └── mHealth_subject1.log ... mHealth_subject10.log
├── PAMAP2/
│   └── PAMAP2_Dataset/PAMAP2_Dataset/Protocol/subject101.dat ... subject109.dat
└── IEMOCAP/
    └── IEMOCAP_full/IEMOCAP_full_release/Session1 ... Session5
```

IEMOCAP 必须先生成冻结的 MFCC、MobileViT-XS 和 DistilBERT 特征：

```bash
python scripts/prepare_iemocap.py --device cuda
```

完成后应存在：

```text
local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1/
├── manifest.json
├── audio.pt
├── video.pt
└── text.pt
```

## 完整复现顺序

以下命令均在仓库根目录执行。训练队列最多使用 4 个并行进程；发生显存不足等工作进程错误时，会按 `4→3→2→1` 自动降低并发。

### 1. 模态发现

```bash
python scripts/run_discovery_parallel.py --workers 4
```

该阶段重新生成数据划分、5 轮预训练权重、指纹和五种聚类结果。UCI-HAR 直接使用冻结的 ISODATA 参数；MHEALTH、PAMAP2 和 IEMOCAP 在各自确定性开发子集上执行 silhouette 参数搜索。成功标志为：

```text
local/runs/scheduling/DISCOVERY_ALL_DONE.json
```

其中必须有 `"status": "complete"`、`"completed_datasets": 4` 和 `"expected_datasets": 4`。

### 2. 聚类调度训练与结果导出

```bash
python scripts/prepare_dynamic_slot_root.py
python scripts/run_centralized_parallel.py --run-root local/runs/scheduling/dynamic_cluster_slots --condition centralized_weak --workers 4 --device cuda
python scripts/freeze_quality_targets.py --run-root local/runs/scheduling/dynamic_cluster_slots
python scripts/run_scheduling_parallel.py --run-root local/runs/scheduling/dynamic_cluster_slots --workers 4 --device cuda
python scripts/run_centralized_parallel.py --run-root local/runs/scheduling/dynamic_cluster_slots --workers 4 --device cuda
python scripts/run_scheduling.py --source-root local/runs/scheduling/dynamic_cluster_slots --output-root output/scheduling/dynamic_cluster_slots
```

`prepare_dynamic_slot_root.py` 只读复用当前冻结的预处理数据、客户端预训练权重和发现结果；动态槽训练、检查点与完成标志写入 `local/runs/scheduling/dynamic_cluster_slots/`，不会覆盖固定 8 槽历史结果。

也可以一次执行完整的动态槽调度、集中式基线、D2D 基线、计算 profile、四策略时延模拟与全部导出：

```bash
python scripts/run_dynamic_slot_experiment.py --workers 3 --device cuda
```

全部成功后会生成 `local/runs/scheduling/dynamic_cluster_slots/DYNAMIC_SLOT_ALL_DONE.json`，其中 `status` 为 `complete`、`expected_runs` 为 `240`，并记录 D2D 的 36 组 HDC、36 组 LB 与 12 组 trace summary。该标志只会在上述阶段全部完成后写入。

训练矩阵为 `4 数据集 × 3 个 M × 3 个种子 × 6 种方法 = 216` 组。小簇不足 `M` 个不同客户端时，先保留该簇全部客户端，再把缺额轮转分配给仍有未选客户端的其他簇；每轮仍选择恰好 `B=M×Q̂` 个不同客户端。成功标志为：

```text
local/runs/scheduling/dynamic_cluster_slots/TRAINING_ALL_DONE.json
```

其中必须有 `"status": "complete"`，且 `completed_runs` 与 `expected_runs` 都为 `216`。

集中式配对基线另包含 `4 数据集 × 3 个种子 = 12` 组预算无关的运行，成功标志为 `local/runs/scheduling/dynamic_cluster_slots/CENTRALIZED_ALL_DONE.json`。该方法为每个真实模态使用一个在完整训练 split 上预训练 5 轮的 encoder，正式训练时按同一行索引读取严格配对的全部模态，并与原 `Stage3Server` 联合训练 200 轮。其同一组 seed 结果复用到三个 multiplier 页面，只作为集中式性能上界，不参与模态发现、调度覆盖率或 D2D 比较。

`Centralized-Weak` 复用上述预训练 encoder、服务器初始化和训练参数，但每个模态从同一目标标签中独立抽取样本，不保留事件级对应关系，用于隔离严格配对本身的收益。其 12 组运行成功标志为 `local/runs/scheduling/dynamic_cluster_slots/CENTRALIZED_WEAK_ALL_DONE.json`，同样不受 `M` 影响。

完成这 12 组运行后，`freeze_quality_targets.py` 对每个 seed 的最后五个评估点取 Macro-F1 均值，再跨三个 seed 求数据集级 `F_ref`，将 `0.60/0.75/0.90 × F_ref` 冻结到 `local/runs/scheduling/dynamic_cluster_slots/QUALITY_TARGETS.json`。Scheduling 和 D2D 只读取这一份绝对阈值，不能按方法、seed 或 `M` 重新计算。

### 3. D2D 的 HDC 与 LB 学习曲线

```bash
python scripts/run_hdc_parallel.py --source-root local/runs/scheduling/dynamic_cluster_slots --workers 4 --device cuda
python scripts/run_lb_parallel.py --source-root local/runs/scheduling/dynamic_cluster_slots --workers 4 --device cuda
```

两个阶段都使用 ISODATA 预测簇，动态融合槽数为 `Q̂_ISODATA`，并按 `B=M×Q̂_ISODATA` 调度。各包含 `4 数据集 × 3 个 M × 3 个种子 = 36` 组，成功标志分别为：

```text
local/runs/d2d/HDC_ALL_DONE.json
local/runs/d2d/LB_ALL_DONE.json
```

每个标志的 `status` 必须为 `complete`，且 `completed_runs` 与 `expected_runs` 都为 `36`。

LB 与 Ours-no-D2D 复用相同的预训练客户端权重、`Stage3Server` 结构和 server 初始化 seed；两者的差异仅来自 capability-proportional `n_k`、ragged batch 与对应 mask。LB binder 先确定完整的固定批量共同标签候选位置，再为每个客户端保留前 `n_k` 个位置；只有保留位置进入 encoder 和上传路径，其余位置仅用于维持服务器端固定行语义，不产生 encoder 计算或通信。

### 4. 本机计算 profile

profile 在 CPU 上测量等效 cycles/sample；`--cpu-id` 是执行计算的核心，`--monitor-cpu-id` 是采集频率的另一核心。两者必须不同且在本机可用。

```bash
PYTHONPATH=src python -m msl.d2d.stage_profile --cpu-id 0 --monitor-cpu-id 1
PYTHONPATH=src python -m msl.d2d.hdc_profile --cpu-id 0 --monitor-cpu-id 1
PYTHONPATH=src python -m msl.d2d.server_profile --cpu-id 0
```

应生成：

```text
local/runs/d2d/profiles/stage_profiles_formal.json
local/runs/d2d/profiles/hdc_encoder_profiles.csv
local/runs/d2d/profiles/server_profiles_formal.json
```

`stage_profile` 对每个安全切分 stage 同时测量真实 forward 和 backward；`server_profile` 测量 server forward/loss/backward，不包含 optimizer。`hdc_profile` 保留一次性离线编码成本与 packed payload 大小。payload 大小进入逐轮时延；编码 cycles 按各客户端本地训练样本数和冻结频率计算一次性并行预编码 barrier，只加入 HDC 的累计时间和 time-to-target，不在 200 轮中重复计算。

### 5. 四方法时延模拟与结果导出

```bash
python scripts/run_d2d_experiment.py --dataset all --phase all
```

完整四方法 trace 和报表成功后会生成 `local/runs/d2d/ALL_EXPERIMENTS_DONE.json`；其中 `status` 必须为 `complete`，`trace_summaries` 与 `output_groups` 都必须为 `12`。

冻结的设备频率为 `0.3–2.0 GHz`。无线速率不再从固定 Mbps 区间抽样：client→server 上行采用 `1 MHz`、`0.2 W`、`-174 dBm/Hz`、距离损耗与逐轮 Rayleigh fading；server→client 下行采用 `20 MHz`、`1 W` 和相同的大尺度模型。并发 client-server 流使用等分 FDMA，并在流释放或完成时重新分配带宽。

D2D 采用 `60 GHz`、`1 GHz`、`10 dBm`、`-163 dBm/Hz`、`4 m` 邻接半径与自由空间路径损耗。期望链路使用球冠近似方向增益 `G_tx=2/(1-cos(theta/2))`，其中 `theta=pi/9`；并发链路按接收端是否落入其他发射波束主瓣累计干扰。每个 dataset–seed 只生成一次与模态/聚类无关的坐标、CPU 和 200 轮 fading trace，四种策略共享相同 world digest。通信时间统一为：

```text
8 × bytes / rate_bps
```

单轮时间为：

```text
T_round = T_fwd_sync + T_server_forward_loss_backward + T_bwd_sync
```

不增加 RTT，也不计 optimizer 时间。Ours-D2D 的 helper 必须来自当前轮已调度客户端、与 owner 距离不超过 `4 m`，可跨模态，在完成自身 forward/upload 后帮助慢客户端；每个客户端一轮最多属于一个 pair，每轮最多 `floor(B/2)` 个 pair。每加入一个候选 pair 都会重新执行事件级通信竞争模拟，且必须同时严格降低 forward barrier 和完整的 `T_fwd_sync + T_bwd_sync` 才会采用。

time-to-target 与调度实验读取相同的 `QUALITY_TARGETS.json`，主阈值为 `0.90 × F_ref`，`0.60/0.75` 为补充难度。HDC 的累计时间从一次性端侧预编码 barrier 开始，其他方法从零开始；逐轮 HDC 时间仍只包含缓存 payload 上传和服务器训练。Macro-F1 主收敛图横轴仍是通信轮次，补充的 Macro-F1-vs-time 图使用上述累计时间口径。

## 结果目录

原始、可重新生成的中间结果位于：

```text
local/runs/scheduling/
local/runs/d2d/
```

正式结果位于：

```text
output/scheduling/dynamic_cluster_slots/<dataset>/
output/scheduling/dynamic_cluster_slots/<dataset>/M<multiplier>/
output/d2d/dynamic_cluster_slots/<dataset>/
output/d2d/dynamic_cluster_slots/<dataset>/M<multiplier>/
```

每类数据单独保存为 `.xlsx`，图保存为高清 `.pdf`，不生成综合 `results.xlsx`。调度目录包含发现指标、聚类分配、PCA 坐标与图、三个 `M` 的最终指标、实际 `Q̂/B`、测试 panel 数、客户端覆盖率、模态覆盖率、round-to-target 和 Macro-F1 收敛结果。每个 D2D 的 `M` 目录独立保存四方法在线单轮时间对比及其实际 `Q̂/B`、均值、标准差、P95、最小值和最大值，同时包含 time-to-target、逐轮 Macro-F1、最终指标、forward-sync 汇总、`d2d_systems_by_seed.xlsx` 和按 client_id 排序的四方法前向到达时间柱状图。系统表记录节点度、可达 pair 比例、合法 helper 轮次比例、接受卸载率、helper 使用率与无边拒绝数。单轮时间图将 Ours-no-D2D 与 Ours-D2D 相邻放置，并直接标注端到端单轮时延下降百分比。

所有训练指标同时保留 `101/202/303` 三个 seed 的逐次结果和跨 seed 汇总；正式汇总报告均值与样本标准差（`n=3`）。收敛图仅绘制 seed 均值线，不添加阴影，逐 seed 曲线和逐轮汇总保存在对应 `.xlsx`。由于集中式基线没有通信或客户端预算，包含该基线的调度收敛图横轴统一标为 Training Round，其覆盖率为 N/A。D2D 单轮时延的均值与标准差以每个 seed 的 200 轮均值为独立单位，P95、最小值和最大值则描述三个 seed 共 600 个在线轮次的合并分布。time-to-target 同时报告命中 seed 数，少于两个 seed 命中时不报告标准差。

## HDC 基线实现边界

HDC 参考 [QuanlingZhao/DATE-24-MultimodalHD](https://github.com/QuanlingZhao/DATE-24-MultimodalHD) 的 commit `229aaa0c8ed4c3c6259b02317dbaebc4caed9064`，核心参考文件为 `MultimodalHD/src/encoder.py`。本项目独立实现其数值量化、level HV 与 channel-ID HV 异或、按时间步循环移位和时间维异或，并以 little-endian bit packing 上传每个原始 channel 的 1000 维 HV。由于该客户端编码器完全静态且确定，`run_hdc_parallel.py` 会先为每个数据集生成一次共享 packed cache；所有 M、seed、训练轮和评估轮都只索引该 cache，不重复执行 HDC 编码。cache 位于 `local/runs/d2d/cache/hdc/`，源数据或 cache 协议变化时自动失效。

冻结参数为：UCI-HAR `D=1000,Q=10,P=0.01`；MHEALTH、PAMAP2 和 IEMOCAP 为 `D=1000,Q=100,P=0.02`。IEMOCAP 参数是针对连续高维预提取特征的冻结工程适配，原仓库没有 IEMOCAP 官方设置，不通过标签或分类性能选择。每个模态只用自身训练 split 计算 min/max；其他适配仅包括 batch/GPU、变长 mask、跨模态不冲突的全局 channel ID、bit packing 和确定性预编码复用。客户端 HDC 无可训练参数；服务器以共享 `Linear(1000,128)` 逐 channel 投影，在客户端内均值池化后进入原 `Stage3Server`。未使用 descriptor、ridge 选择、客户端校准或额外 trainable adapter。HDC 的每轮模拟时间不再包含离线一次性编码，只包含缓存 payload 上传与服务器计算。

## 验证

```bash
python -m compileall -q src scripts
pytest -q
```

测试包含协议约束、D2D 数值等价、LB ragged backward、HDC 向量化与逐样本 oracle 等价，以及结果导出检查。
