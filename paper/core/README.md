# ISODATA 版 MSL 论文实验溯源

2026 年 12 月 19 日核验。阅读[英文稿 PDF](multimodal.pdf)或从 [LaTeX 主文件](multimodal.tex)开始。方法和实验分别在 [methods.tex](methods.tex) 和 [experiments.tex](experiments.tex)。原稿作者栏为空，本稿沿用。本文档中的 `experiment/` 和 `outputs/` 相对 MSL 仓库根目录，`evidence/` 和 `generated/` 相对本文件。

## 这一版要回答的问题

独立分支 `paper/isodata-msl-submission` 从 `exp/formal-msl-optimized` 的 `0ace66e` 分出，保留原来的训练器和基线。上一版 `paper/multimodal.tex` 与本版 `paper/core/multimodal.tex` 各自编译。本版的 MSL 对应上一版的 MSL-Base。训练记录用 `isodata`，计时记录中 `msl` 表示开通 D2D，`isodata` 表示同一模型在本机执行。本版没有采用增强分组、分阶段增加服务器步数、流量定价、模态可靠性加权、上下文或测试时校准。

**本版检验原稿的三个核心思路，实验结论适用于下列实现。** 如果要求每条原稿伪代码原样执行，现有主表不能用作该实验的结果。

| 原稿位置 | 本版做法 | 对解释的影响 |
|---|---|---|
| 第 V 节按相邻类别的中心距离聚类 | 保留本地有监督预训练和 ISODATA。采用全部无序类别对，逐坐标标准化，以训练集轮廓系数选阈值。表 V 另跑了相邻类别对照 | 相邻距离在 MHEALTH、IEMOCAP S5 分别得到 3 组和 2 组，真值为 4 组和 3 组。相邻距离只做分组对照，主表未用它训练 |
| 第 VI 节每组抽人，客户端独立采样后融合 | 每组轮转，共同标签按行匹配，服务器单次反向传播，兼容编码器组内初始化和每十轮同步。主实验每组每轮选 1 人 | 原稿独立采样没有定义各路标签冲突时的联合目标。当前训练只保证同类，不保证来自同一事件。测试使用对齐事件和真实路由 |
| 第 VII 节慢设备优先，按双设备收益选切点 | 维持一对一后缀卸载，按整轮前反向关键路径重新评估每个候选，计入状态、梯度及并发传输。表 VII 保留 Slow-first 对照 | Slow-first 按前向完成顺序近似原稿，沿用同一双向计时模型。整轮算法增加搜索成本，不能直接套用旧复杂度 |
| 第 VIII 节五项实验框架 | 给出完整基线、分组对照、固定融合的选人与梯度消融、D2D 调度和参与率比较 | 参与率的学习实验覆盖 UCI-HAR 的 60 轮。时间敏感性另在三个传感器数据集各回放 200 轮 |

## 主结果和适用范围

| 固定测试划分 | MSL 第 200 轮准确率，均值 ± 样本标准差 | 最高均值 | MSL 模拟完成时间相对本机降低 |
|---|---:|---|---:|
| UCI-HAR | 90.93 ± 0.64% | COOL-inspired 91.62% | 8.60% |
| MHEALTH | 94.36 ± 0.83% | FedAvg-LF 99.27% | 14.38% |
| PAMAP2 | 88.82 ± 0.45% | MSL 和 CSFL-G 共用预测，88.82% | 7.46% |
| IEMOCAP S5 | 59.58 ± 1.53% | FedAvg-LF 65.40% | 未纳入本版计时 |

三个传感器数据集上，固定融合与训练规则后，组内轮转比均匀抽样更早达到 80% 准确率的配对有 8/9，另一次持平。第 200 轮优势有限。同一学习轨迹启用 D2D 节省了模拟总时间，增加了 1.20–9.98 GB 的双向设备间通信。按达到 80% 所需的完整时间，三个数据集各有其他基线更快。不能把组件收益推断成整体领先。

五种基线按本项目协议适配。RandomSL 只用给定人数均匀抽样。FedAvg-LF 和 COOL-inspired 已知真实模态，分别采用概率平均和服务器融合。后者按客户端状态选人，12 个任务的 2,400 轮均为每模态 1 人。MU-SplitFed 复用 ISODATA 分组，服务器每轮更新五次。CSFL-G 只改变执行计划，与 MSL 共用分类曲线。MSL (local) 是额外执行对照。模型更新量、先验信息和流量均有差异。

每个数据集只有一个固定测试划分，三个种子 101、202、303 共用划分和预训练编码器。模型开发期间看过测试曲线。这些结果适合探索性比较。IEMOCAP 用授权缓存，保留了 39 条视频特征恒定的 S5 样本，未做跨五折推断。训练客户端由同一批记录分流和按标签分层模拟。对缺类、天然不对齐数据及不同真实设备的结论需要独立验证。

## 每张表和图的依据

| 论文位置 | 数据文件 | 核算方法 |
|---|---|---|
| 表 I | [datasets.csv](evidence/datasets.csv) | 四个数据集按受试者或会话先划分。检查训练测试人员无交集、每个训练样本在每个模态恰好分发一次 |
| 表 II、图 2 上排 | [curves.csv](evidence/curves.csv) | 4 个划分 × 5 条不同训练轨迹 × 3 个种子，共 60 份既有 CSV、1,260 个检查点。第 0 轮起每 10 轮测试，表格取第 200 轮，图按相同轮次平均 |
| 表 III、IV、图 2 下排 | [costs.csv](evidence/costs.csv)、[cost_points.csv](evidence/cost_points.csv) | 3 个数据集 × 7 个执行方案 × 3 个种子，共 63 条仿真轨迹。每轮合计选人、搜索、标签协调、设备与网络、服务器及同步。加启动时间后取首次到达目标的检查点。未全数到达只显示成功数。表 IV 取同一数据集和种子的本机版 MSL 总时长内、最晚且不超过第 200 轮的检查点 |
| 表 V、VIII-C 节 | [discovery.csv](evidence/discovery.csv)、[discovery_stress.csv](evidence/discovery_stress.csv) | 在四份固定预训练指纹上重新计算六种分组。压力测试核对 45 个历史划分和已有分组，含 3 个主划分。18 个划分缺类，未定义的 ARI 留空。其余 27 个划分中 ISODATA、轮廓系数选组数的 K-means 和 Ward 成员相同，24 个完全正确 |
| 表 VI | [controls.csv](evidence/controls.csv) | 3 个数据集 × 2 种选人 × 2 种编码器更新规则 × 3 个种子，共 36 份历史曲线。分组并微调的 9 条与主实验逐点一致。冻结组关闭同步并固定归一化状态，消融测得两者的共同影响 |
| 表 VII、图 3 | [schedule_runs.csv](evidence/schedule_runs.csv)、[schedule_summary.csv](evidence/schedule_summary.csv)、[调度复核说明](schedule_notes.md) | 387 条回放记录含补算的 9 条 Slow-first。表 VII 只比较设备与无线关键路径 W。图 3 固定 20% 参与率，分子分母都加搜索时间，按均值之比计算节省比例 |
| 表 VIII | [participation.csv](evidence/participation.csv)、[schedule_uci.csv](evidence/schedule_uci.csv) | 2026 年 12 月 18 日新增 9 次 CPU 训练，UCI-HAR 每组 1、2、3 人各 3 个种子。每次 60 轮，逐轮核对共 540 份名单。等轮数取第 60 轮，等 120 次客户端更新取第 60、30、20 轮。两组统计共享相同训练 |
| VIII-G 节 | [intact_clock_check.csv](evidence/intact_clock_check.csv)、[calibration_sensitivity.csv](evidence/calibration_sensitivity.csv) | 9 路整步 CPU 复测与分段估计的绝对偏差为 2.34%–25.15%。按二者比值重算设备工作量后，PAMAP2 的全程最快方案改为 COOL-inspired |

图 1 沿用原稿的 D2D 示意图，条形长度无实验含义。论文的分布式时长来自计算剖面与无线仿真，不代表 GPU 用时、单机训练日志耗时或实机部署时长。流量采用十进制 GB，含双向有效载荷。差值与降幅使用未舍入的原值。105 份训练曲线文件中有重合的实验条件，不能当成 105 次独立重复。

## 数据来源及归档范围

传感器主实验参见仓库 `experiment/submission/README.md`，其基准提交为 `14a7a98`。主表原始指标位于 `outputs/submission-v1/training/M1` 和 `outputs/iemocap-v1/training/M1`。消融在 `outputs/pilot-m1-09z8l21q/ablations/encoder/M1`。本次新增训练在 `outputs/paper-core-v1/participation`。所有训练曲线都保留了 `source` 相对路径。时延逐轮记录在 `outputs/submission-v1/timing/<dataset>/<seed>/<method>.csv`。

[主实验清单](evidence/panel_inputs.csv)、[分组清单](evidence/discovery_inputs.csv)和[回放清单](evidence/schedule_inputs.csv)合并去重后有 494 个源文件的 SHA-256。原 482 份输入外，增加了 12 份 COOL-inspired 选人日志。哈希用于确认一致性，单独的哈希不能替代源数据。

`outputs/MSL-ISODATA-submission.zip` 附带稿件、汇总依据、核验程序、绘图与复现实验脚本。`reproduction/records/` 保留 105 份原始曲线 CSV、63 份逐轮模拟日志、12 份 COOL-inspired 审计记录、9 份新训练的选人记录及 9 份控制台日志。未分发数据集、IEMOCAP 转写、音视频、特征、样本索引和模型权重。完整重训需要项目仓库、授权数据和对应预处理产物。IEMOCAP 的缓存条件见仓库 `docs/IEMOCAP实验.md`。

## 离线复核与编译

在解压后的 `MSL-ISODATA-submission` 目录中执行。前两步仅需系统校验工具、Make 和 Python 标准库。无需下载数据或占用 GPU。仓库内也可在 `paper/core` 运行 `make verify`，默认读取本版 CSV。

```bash
sha256sum --check --quiet manifest.sha256
make verify
python3 verify.py --write
python3 reproduction/experiment/submission_core/figures.py --root .
make
```

`--write` 重建八张表的数据行。重绘两张实证图需要 Matplotlib，已附现成 PDF，可跳过重绘。编译使用 pdfLaTeX、BibTeX、IEEEtran、newtx 和 algorithm2e 等宏包。验证环境为 Python 3.11.15、PyTorch 2.4.1、NumPy 2.3.0、scikit-learn 1.8.0、Matplotlib 3.10.9 和 TeX Live 2026。更换字体、绘图库或 TeX 版本可能改变 PDF 字节。

## 在保留本地 outputs 的仓库复查

下列命令从仓库根目录运行。先校验存档和源文件，再按需重新聚类、回放和重绘。仅进行检查时执行第一段即可。

```bash
python3 paper/core/verify.py --repo .
```

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m experiment.submission_core.discovery
python -m experiment.submission_core.scheduling
python -m experiment.submission_core.collect
python paper/core/verify.py --repo . --write
python -m experiment.submission_core.figures
make -C paper/core
python -m unittest discover -s tests -v
python -m msl.d2d.validation
python -m experiment.submission_core.package
```

若要独立复跑新增的九次训练，以下命令复用同一份 UCI-HAR 预训练检查点，串行写到新目录，不改归档结果。脚本校验每轮参与者、服务器更新次数和每十轮同步。原始日志里的 elapsed_s 只供运行诊断。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
run_root=$(mktemp -d outputs/participation-repeat-XXXXXXXX)
for m in 1 2 3; do
    for seed in 101 202 303; do
        python -m experiment.submission_core.participation "$m" "$seed" --root "$run_root"
    done
done
```
