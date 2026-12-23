# 固定模拟时间预算与首次达标时间

[六数据集实验操作手册](RUNBOOK.md)覆盖完整重训、时间预算、评估间隔、换种子、读取 CSV、绘图和制表。

[六数据集等长曲线](results/budget/auto/budget.pdf) · [局部放大](results/budget/auto/budget_zoom.pdf) · [预算精度](results/budget/auto/summary.csv) · [多目标达标表](results/budget/auto/tta.csv) · [LaTeX 宽表](results/budget/auto/tta_wide.tex) · [CREMA-D 90 秒实训日志](results/budget/cremad90/train.txt)

## 双计时结果

[六数据集对照及复现](CLOCKS.md)使用修正后的端到端时间。本文顶部 auto 链接、下文逐轮及临时聚合对照均为旧版计时，仅供历史复现。指定预算或 --replay 时默认 --clock end-to-end，--clock training 从协同训练开始计时，--clock legacy 复现历史时间。不带预算的旧版 200 轮报告仍沿用历史计时。

## 运行

在仓库根目录使用[重训环境与本地输入](REPRODUCE.md)。不带 --budget 和 --replay 时保留原 200 轮训练，同时新增达标日志。固定划分可指定六个数据集，默认前三个。--all-folds 仅支持原三数据集。额外三数据集的训练输入见[补充实验](EXTRA.md)，其中 KU-HAR 使用新分组的 balanced 目录。

```bash
source /home/gming/miniconda3/etc/profile.d/conda.sh
conda activate dev
cd /home/gming/workspace/research/msl
export CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MSL_CLUSTER_TRAIN=outputs/weak-cluster-gpu
set -o pipefail
mkdir -p outputs/time-study

# 查看三数据集的可用预算范围，检查名单和分组
python -m experiment.weak_formal.retrain --budget auto --check

# 真正按时间预算截断训练，时间单位为模拟秒
python -u -m experiment.weak_formal.retrain --device cuda \
  --budget pamap2=4340,dsads=650,cremad=120 \
  --targets pamap2=70,75,80,85,90 --targets dsads=70,75,80,82,85 \
  --targets cremad=55,60,65,70,72,75 --out outputs/time-study \
  2>&1 | tee -a outputs/time-study/train.log

# 手动预算可超过原始 200 轮的完成时间，例如 DSADS 1000 模拟秒
python -u -m experiment.weak_formal.retrain --device cuda --datasets dsads \
  --budget 1000 --targets dsads=65,70,75,80,82,85 --out outputs/dsads-1000 \
  2>&1 | tee outputs/time-study/dsads-1000.log

# 各数据集独立指定超长预算，先检查配置，去掉 --check 后执行
python -m experiment.weak_formal.retrain --budget pamap2=6500,dsads=1000,cremad=260 \
  --device cuda --out outputs/long-study --check

# 任意正整数间隔，下面每轮评估，仍每 10 轮同步
python -u -m experiment.weak_formal.retrain --device cuda --datasets cremad \
  --clock legacy --budget 90 --eval-every 1 --targets cremad=50,60,65,70,75 \
  --out outputs/check-eval 2>&1 | tee outputs/time-study/cremad-dense.log

# 将上面的逐轮记录与归档每 10 轮的结果比较，输出到 results/budget/cremad90_eval1
python -m experiment.weak_formal.compare_interval outputs/check-eval/budget_train_fixed_eval1

# 单个数据集，固定 90 秒，八种方法各三个种子
python -u -m experiment.weak_formal.retrain --device cuda --datasets cremad \
  --budget 90 --targets cremad=50,60,65,70,75 --out outputs/cremad-90 \
  2>&1 | tee outputs/time-study/cremad-90.log

# 从 Git 中的归档曲线复算六个数据集，不进行 GPU 训练
python -m experiment.weak_formal.retrain --replay --budget auto \
  --datasets pamap2 dsads cremad uci_har kuhar mhealth --out outputs/time-study
```

训练写入 budget_train_fixed，复算写入 budget_replay_fixed。多折将 fixed 换为 all。除 legacy 外，目录附加 _end-to-end 或 _training，再附加评估间隔等后缀。使用相同输出路径、参数和设备可续跑，已完成的训练会重放达标日志，修改配置时应更换 --out。只改变阈值时可直接用归档复算，--replay 读取仓库原始归档，不读取用户新训练目录。

## 计时与日志

- 默认以系统启动为零点，使用已标定的模拟时间轴，包含初始化、规划、计算、通信和同步，排除测试时间。设定的秒数不控制本机 GPU 的实际运行时长。输入来自 extra_curves.csv，原三数据集多折使用 eight_curves.csv、fast_shared_runs.csv 和 decay_curves.csv 等归档。改动网络、硬件、调度或学习策略后需要重新生成时间轴。
- auto 在同一数据集的全部方法和种子中取最早完成第 200 轮的时间。手动训练预算必须是大于最晚初始化时间的有限秒数，不受 200 轮上限约束。只有 --replay 仍受归档长度限制。旧实验按场景给不同截止点，本表按数据集共用一个截止点。
- 默认按完整同步周期评估。若本次运行的第 200 轮晚于截止点，选择不超预算的最后一个评估点。若更早完成，则在线模拟后续轮次。第 0 轮也计入，未够一个周期只保留初始模型。保持原学习率曲线，不随预算压缩。使用 --eval-every 1 可以精确到单轮。
- 各方法从本方法全部种子和划分就绪时起绘，截止点统一。每个时刻先取每次运行最近已评估的模型，再计算准确率均值。允许回落，不插值，不将截止点当成新的测量。图前已发生的命中仍记录。PAMAP2 共同窗口仅约 82 秒，其中种子 303 的四种方法赶不上首次同步。因此建议同时展示首次达标表和[完整训练曲线](results/extra_time.pdf)。
- TTA 表示第一次测得准确率大于等于目标的时刻，控制台实时打印目标、轮次、模拟秒和实测值。一次跨过多个目标时记录相同时间。达标不触发早停。未命中记空值，仅对成功运行求平均和中位数，需同时比较命中数。不同阈值的命中集合可能不同。阈值单位为百分数，各数据集默认设置见 [config.json](results/budget/auto/config.json)。

|文件|用途|
|---|---|
|数据集/划分/方法/种子|含 checkpoints.csv 和 targets.csv|
|runs.csv|每次停止轮次、末次实测时间、准确率、预算及未用秒数|
|summary.csv|预算精度均值、样本标准差和平均完成轮次|
|targets.csv|每次每个目标的命中标记、轮次、秒数和当时精度|
|tta.csv、tta.tex、tta_wide.tex|达标统计及两种 LaTeX 表格，宽表单元格为平均秒数和命中数|
|grid.csv|所有方法共同可用的时间网格，便于按时间比较|
|method_grid.csv、budget.pdf、budget_zoom.pdf|按方法起绘的均值数据和全景、放大图|

## 自定义评估间隔

训练入口支持 `--eval-every N`，N 是正整数，默认 10。该参数同时适用于固定 200 轮和按时间停止的训练。非默认结果目录增加 `_evalN` 后缀，例如 `budget_train_fixed_eval1`。不支持从旧的每十轮归档补出其间准确率，--replay 和 --smoke 沿用原频率。

- 评估轮次为 0、N、2N 等。固定 200 轮模式始终评估末轮。预算模式取截止时间内最后一个完整评估点，例如预算可完成 17 轮，N=1、3、5、10 时分别取 17、15、15、10 轮。延长到第 200 轮之后仍沿用同一频率。多目标达标记录使用全部这些观测点。
- 模型聚合独立保持每 10 轮一次，同步轮先聚合再评估。额外评估不触发聚合。分割学习的轮间精度由当时的服务器和固定测试代表客户端的本地编码器测得，此时同组客户端权重可能不同。测试集不用于调度、学习率和提前停止。计时仍排除评估，逐轮测试会增加真实 GPU 与墙钟开销。
- 细粒度评估需要本地逐轮时延、标定文件和 decay/events.csv。按每轮成本分配归档中每个十轮时间段，保证同步点时间不变。KU-HAR 的两个新分组对照会重新回放调度成本，CPU 耗时可能有小幅波动。准确率必须重新训练实测。
- 预算图 budget.pdf 和 budget_zoom.pdf 用阶梯表示当时已发布的结果。budget_lines.pdf 和 budget_lines_zoom.pdf 用直线连接观察点，便于读图。连线中间的数值不用于计算达标时间。单次运行的首次命中可能早于该方法的均值曲线起点。
- 对比不同评估频率时，预算内最后可评估轮次可能不同。验证不改变训练应比较相同轮次的精度。论文主表应在所有方法上使用相同评估频率，另保留同步点对照。

## 超出归档后的训练

各次运行前 200 轮使用相应的原始时间轴。手动预算高于某一运行的第 200 轮时，在该次训练中直接延续模型、优化器、随机数和采样状态。MSL 的服务器学习率从第 200 轮起保持初始值的 10%，不重新预热。全周期名单按原顺序循环，不重复收取初始化或首轮规划开销。

第 201 轮起根据数据集、种子、信道方向、轮次和客户端生成新衰落，保留设备算力和拓扑。用实际选择的客户端和原来的设备标定计算时延。MSL 和 CSFL-G 逐轮重算卸载，联邦基线按实际模型传输量和参与配额计费。选人及搜索的 CPU 开销采用各自归档第 21 至 200 轮均值。每次超长训练需要原设备配置、标定和时延记录，额外依赖 outputs/weak-cluster/timing 和各数据集 timing 目录。训练预检只检查预算、归档、分组与名单。

每个延长运行的 extension.csv 从第 201 轮开始记录逐轮开销。最后一行为超预算边界探测，within_budget=0。分割学习在更新前判定，联邦学习在获得该轮实际融合状态后判定并舍弃越界更新。只发布已完成的评估点，最后一次评估后的更新不进入精度和达标统计。runs.csv 的 unused_s 为截止点减最后一次评估时间。续跑时核验曲线和延长轨迹摘要。修改预算应使用新输出目录。

## 验证

CREMA-D 的 90 秒预算实际执行了 24 次 GPU 训练，完成 10 至 120 轮。预算内 115 个检查点的准确率与原归档逐一相同。MSL 平均完成 86.67 轮，准确率 74.04%，MU-SplitFed 平均完成 53.33 轮，准确率 73.46%。两者达到 70% 的均值为 56.54 和 63.41 秒，均为 3/3。自动预算 125.26 秒时分别为 74.90% 与 75.23%。不同预算会改变排名，论文应事先说明预算选择规则，报告多个目标，避免只展示获胜区间。

[90 秒训练结果](results/budget/cremad90/summary.csv) · [90 秒逐次记录](results/budget/cremad90/runs.csv) · [90 秒达标表](results/budget/cremad90/tta.csv)

### 超过 200 轮的 GPU 验证

CREMA-D 固定划分，单种子 303，预算 260 模拟秒。调用与命令行相同的训练函数分别运行八种方法，初始至第 200 轮的 168 个检查点精度均与归档相同，所有方法最后发布的轮次在 280 至 490 之间。逐项重载完成记录并核对超时边界。MSL 的第 490 轮评估在 258.18 秒，第 496 轮预计需到 260.19 秒，故未纳入该轮，也没有发布第 500 轮评估。该单种子验证仅用于检查功能。完整命令默认运行全部三个种子。

[停止轮次和超时边界](results/budget/long_check/summary.csv) · [全部评估记录](results/budget/long_check/checkpoints.csv)

### CREMA-D 90 秒评估间隔对照

固定划分、8 种方法、每种 3 个种子，逐轮实训共记录 1,034 个检查点（含初始模型）。与原归档重合的 115 个检查点，准确率和模拟时间全部一致。按每个种子首次实测达到 70% 的时间统计，均值只包含达标种子。

| 方法 | 每 10 轮，秒（达标数） | 每轮，秒（达标数） |
|---|---:|---:|
| MSL | 56.54（3/3） | 52.70（3/3） |
| MU-SplitFed | 63.41（3/3） | 56.23（3/3） |
| CSFL-G | 81.70（2/3） | 81.46（3/3） |
| StatCluster-SL | 83.50（1/3） | 78.27（1/3） |

其余四种方法均为 0/3。MSL 与 MU-SplitFed 的平均首次达标时间差由 6.87 秒缩小到 3.53 秒。更密集的评估能捕捉短暂达标，不能将记录时间提前归因于训练提速。曲线展示跨种子平均精度，均值曲线越过阈值的时间与逐种子首次达标时间的均值可能不同。

[间隔对照图](results/budget/cremad90_eval1/interval.pdf) · [逐轮折线图](results/budget/cremad90_eval1/budget_lines.pdf) · [局部放大](results/budget/cremad90_eval1/budget_lines_zoom.pdf) · [全部阈值](results/budget/cremad90_eval1/interval.csv) · [逐轮记录](results/budget/cremad90_eval1/checkpoints.csv)

在仓库根目录运行以下命令可核对原归档并重建间隔对照图和表。

```bash
python -m experiment.weak_formal.compare_interval outputs/check-eval/budget_train_fixed_eval1
```

## 固定代表与临时聚合评估

沿用上面的 CREMA-D 90 秒命令生成固定代表结果，再运行以下命令。

```bash
python -u -m experiment.weak_formal.retrain --device cuda --datasets cremad \
  --clock legacy --budget 90 --eval-every 1 --aggregate-eval --targets cremad=50,60,65,70,75 \
  --out outputs/check-eval 2>&1 | tee outputs/time-study/cremad-aggregate.log
python -m experiment.weak_formal.compare_aggregation outputs/check-eval/budget_train_fixed_eval1_aggregate
```

- 固定代表使用当前服务器与各固定测试代表的本地编码器。临时聚合在两次正式同步之间复制每个客户端的编码器，在副本上调用相同的组内平均函数。只平均同组同名且形状和类型兼容的浮点张量，保留本地不兼容层与非浮点缓冲区。随后使用相同代表和服务器测试，丢弃副本。第 0 轮同用原始初始化，每 10 轮正式同步后直接测量。
- 此开关适用于 MSL、MU-SplitFed、CSFL-G、StatCluster-SL、UpdateCluster-SL。RandomSL 无可用分组，FedAvg-LF 与 COOL-inspired 使用各自的联邦更新和评估流程，三者作为不变对照。训练用真实参数及优化器均不接收临时平均结果。
- 模拟器可访问所有编码器，临时聚合属于离线诊断。时间预算不包含收集额外编码器或运行测试的费用。若在设备上实时部署，需要额外计入通信与计算。首次达标时间描述在该评估方式下首次观测到的表现，不能用于声称临时聚合加速了训练。
- [完整对照](results/budget/cremad90_aggregate/comparison.csv)中的 delta_pp 为临时聚合减固定代表的预算终点均值差。mean_abs_pp 和 max_abs_pp 统计全部非同步检查点的绝对差，单位均为百分点。[多目标达标时间](results/budget/cremad90_aggregate/targets_comparison.csv)对每个种子单独判定，均值仅含成功种子。比较脚本读取归档的固定代表结果，验证逐轮时间、全部同步点及不变对照后输出报告。

### CREMA-D 结果

24 次运行的 1,034 个检查点时间一致，含初始化的 115 个同步或初始检查点精度一致。三种不变对照逐轮一致。90 秒时，MSL 从 74.77% 变为 74.39%，MU-SplitFed 从 74.36% 变为 74.30%，两者差距按未舍入结果从 0.41 缩至 0.09 个百分点。两种评估下首次达到 70% 的三种子平均时间均为 MSL 52.70 秒、MU-SplitFed 56.23 秒。单一数据集和三个种子不足以证明终点优势稳定。

MSL 的 251 个非同步轮次中，与上一轮精度相同的次数由 32 降至 21（fixed_flat、aggregate_flat）。两方案逐点绝对差平均 0.23 个百分点。曲线中仍然存在平台段。建议以固定代表作为当前协议的主结果，临时聚合作为评估方式敏感性分析。

[评估方式局部对照](results/budget/cremad90_aggregate/comparison.pdf) · [固定代表全景](results/budget/cremad90_eval1/budget_lines.pdf) · [临时聚合全景](results/budget/cremad90_aggregate/budget_lines.pdf) · [临时聚合逐轮记录](results/budget/cremad90_aggregate/checkpoints.csv)
