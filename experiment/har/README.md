# DSADS 与 KU-HAR 的正式模型扩展实验

在 `paper/isodata-msl-submission` 分支的 `fbf596e` 基础上增加独立实验入口。沿用 `paper/core` 版 MSL、五个对比方法和 200 轮训练协议。原论文的四个数据集、默认入口与主表保持不变。详见[两数据集实验结果](RESULTS.md)。

## 比较口径

- 优先看第 200 轮测试准确率，辅以宏平均 F1、加权 F1、含启动的 200 轮模拟时间、80% 首次达标情况和通信量。不按各自峰值排名。种子固定 101、202、303，先等权平均同折三次训练，再等权平均各折。离散程度用折均值的样本标准差。KU-HAR 各折样本量不同。
- 每一折独立重建时序输入、训练归一化参数、分发数据、预训练客户端并运行 ISODATA。阈值仅由该折训练指纹的轮廓系数等无监督指标选择。每折三个种子和所有方法共用这一套初始化数据。受试者跨折轮流测试，一折内训练与测试人员无交集。种子复用了数据划分，不把 27 个配对条件当成 27 个独立受试群体。
- 同一个数据集和种子下，所有折和方法复用相同的模拟设备及无线环境。每轮总人数等于 ISODATA 发现的组数，所有基线均按同一人数预算运行。算法的先验信息、更新次数、计算量和通信量有所不同。
- MSL 用预测分组轮转、同类弱配对、分组拼接融合、端到端更新，每 10 轮组内同步。RandomSL 均匀抽客户端并平均表示。FedAvg-LF、COOL-inspired 知道真实模态，分别使用概率平均和注意力融合。MU-SplitFed 共享预测分组，每轮在服务器更新五次。CSFL-G 和 MSL 本机执行对照仅改变卸载策略，与 MSL 共用学习轨迹，由逐轮回放计算时延。
- 准确率有四个独立对手。按方法平均准确率排名，同时逐折、逐种子与当次最强独立对手比较。所有比较均使用未舍入指标。CSFL-G 随 MSL 共用准确率，严格超过五个基线的准确率在当前设计下不可能。时延比较则包含 CSFL-G。`joint.csv` 中同时领先要求高于其余四条学习曲线并快于全部五个基线。
- `oracle` 额外保留真实分组对照。在预测分组完全正确的折上复用原结果，其他折重新训练三个种子，保持预训练权重、参与人数、初始化规则、预算和训练算法一致。替换分组会同时影响选人、参考编码器、组内聚合和测试路由，因此差值反映整体分组影响。它使用额外的模态先验，不能写成 MSL 主方法成绩。

## 数据和模型

两个压缩包与互补性[预实验](../complementarity/README.md)相同，文件名和 SHA-256 固定在 `msl/datasets/har_extension.py`。下方命令默认从 `outputs/cn-pilot/raw` 读取，可用 `--raw` 指定其他目录。预实验仅提供划分依据，本次所有输入均重新从原始时序生成。

| 数据集 | 数据文件 | 任务和模态 | 训练与测试 |
|---|---|---|---|
| [DSADS](https://archive.ics.uci.edu/dataset/256/daily) | `dsads.zip` | 19 类，五个位置按加速度、角速度和磁场重组，每路 15×125 | 8 人共 9,120 段，四折依次测试 1–2、3–4、5–6、7–8 号，每折 6,840 训练，2,280 测试 |
| [KU-HAR v5](https://data.mendeley.com/datasets/45f952y38r/5) | `kuhar/2.Trimmed_interpolated_data.zip` | [FedMultimodal 八类子集](https://github.com/usc-sail/fed-multimodal/blob/main/fed_multimodal/features/data_partitioning/ku-har/data_partition.py)，加速度与角速度各 3×128 | 去掉 1101，隔点取样到 50 Hz，单记录内无重叠切窗。79 人共 8,979 窗，按人分层五折，种子 42，冻结受试者名单 |

每个模态模拟 10 个单模态客户端，按类分层，分区种子为 42 加模态下标。输入逐通道使用本折训练集均值和标准差归一化。完整模型复用 UCI-HAR 的时序编码器和学习率。三个一维卷积层输出宽度 64、128、128，核宽 7、5、3，随后是两层双向 GRU、注意力池化及 128 维投影。每个客户端以 Adam、学习率 0.0005 预训练 5 轮。协同训练使用 AdamW、学习率 0.0002、权重衰减 0.0001、批量 64、dropout 0.2。每 10 轮评估一次，包含第 0 轮。

客户端指纹使用全部无序类别对的中心距离。DSADS 共 30 个客户端、171 维指纹，GMM-BIC 的完整协方差在单精度下出现数值错误。两个新数据集仅在这个分组对照上显式启用双精度，保留原有正则、候选组数和种子。MSL 沿用原有 ISODATA 计算。GMM 结果没有用于主实验选人。

## 训练和时延复现

从仓库根目录运行。建议使用新的输出目录重训。使用已有结果目录时会核对划分和输入哈希，跳过已完成且核验通过的训练。显存不足 5 GiB 时 GPU 工作进程等待。CPU 运行时设置 `CUDA_VISIBLE_DEVICES=''` 并把设备改为 `cpu`。

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
out=outputs/har-v1
python -m experiment.har.prepare --root "$out" --workers 4
python -m experiment.har.discover --root "$out" --device cuda
python -m experiment.har.train --root "$out" --device cuda
python -m experiment.har.oracle --root "$out" --device cuda

for ds in dsads kuhar; do
    n=4; cpu=8
    if [ "$ds" = kuhar ]; then n=5; cpu=24; fi
    for ((i=0; i<n; i++)); do
        folder="$out/$ds/fold_$i"
        params=(--root "$folder" --dataset "$ds" --fold "$i")
        stage=()
        if ((i>0)); then stage=(--stage-source "$out/$ds/fold_0"); fi
        python -m experiment.har.timing "${params[@]}" --phase profile --cpu "$cpu" --monitor "$((cpu+1))" "${stage[@]}"
        if [ ! -f "$folder/tables/paired_results.csv" ]; then
            python -m experiment.har.timing "${params[@]}" --phase replay --cpu "$((cpu+2))"
        fi
    done
done
```

时延口径同[原论文复现实验](../submission/README.md)。CPU 标定核可随主机调整。各数据集共享第一折的编码器分段测量，逐折核验网络与输入尺寸，再逐折标定服务器、聚合和发现开销。另用完整单批更新测得的时间对分段估计作敏感性检查。无线仿真计入模型载荷、激活、梯度、标签、D2D 传输及同步。总时间含启动，不含测试和磁盘读写。时延由 CPU 实测与无线模型共同估算，不能视为 RTX 4090 训练墙钟时间或真实设备部署测量。

## 离线核验

在项目根目录或解压后的核验包根目录执行。以下三个命令只使用 Python 标准库和随附脚本。

```bash
python3 -m experiment.har.metrics --root outputs/har-v1
python3 -m experiment.har.timing --summary-root outputs/har-v1
python3 -m experiment.har.compare --root outputs/har-v1
```

核验包另可在重算前后执行 `sha256sum --check --quiet manifest.sha256`。完整重训需要 MSL 仓库和两个数据集，不分发输入时序、样本索引和模型权重。大表在 `outputs/har-v1/tables/` 中。原始训练曲线的准确率和 F1 范围为 0–1，汇总表使用百分数。折号从 0 开始，报告显示时从 1 开始。

| 表 | 含义 |
|---|---|
| `summary.csv`、`fold_scores.csv`、`runs.csv`、`curves.csv` | 方法均值、分折和原始检查点 |
| `discovery.csv`、`routing.csv` | 组数、ARI、每个组的组成和测试融合位置 |
| `comparisons.csv`、`joint.csv`、`paired_comparisons.csv` | 各方法差值、同种子胜负及联合比较 |
| `known_groups.csv`、`head_scores.csv` | 真实分组对照和两个联邦基线各自的单模态分类头 |
| `timing_summary.csv`、`timing_folds.csv`、`timing_runs.csv` | 模拟时延、达标次数、相同时间预算的准确率及通信量 |
| `schedule_runs.csv`、`calibration_sensitivity.csv` | 七项调度回放、整步校准影响 |
| `metric_inputs.csv` | 训练和分组核验文件的相对路径及 SHA-256 |

在仓库中执行 `python -m experiment.har.figures` 可从曲线重绘 PDF 和 PNG。执行 `python -m experiment.har.package` 可重建 `outputs/MSL-HAR.zip`，生成程序会解压到临时目录，独立重算表格并校验文件哈希。结果解读文件 `RESULTS.md` 对应本次实验，其他运行需按新结果单独撰写。
