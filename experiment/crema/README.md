# CREMA-D 跨演员视听情绪分类

本实验在 `paper/isodata-msl-submission` 的 `5112f0e` 基础上增加独立入口。沿用原始 ISODATA-MSL 和五个对照，补测同一套训练器分别只给音频、只给视频时的表现。默认数据集和论文主表保持原样。参见[数据与模型来源](SOURCES.md)和[实验结果](RESULTS.md)。

## 数据与方法

- 91 位演员，六类表演情绪。按[作者的问题清单](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/README.md)预先排除四对异常片段。音频和视频经冻结的特征提取器得到 149×768 和 6×1280 的输入。每折只用训练演员的所有帧计算各通道均值与总体标准差。标准差下限为 0.000001。
- 使用 NumPy `default_rng(42)` 打乱升序演员编号并用 `array_split` 等分五组，轮流留出 19、18、18、18、18 人。每一折独立分区、预训练、估计分组和训练。统计时每折、每个种子等权。五折测试集合互斥，训练集彼此重叠。每折三个种子反映同一划分下的随机性，不能当成三个独立人群。
- `paper_cn.pdf` 的 CREMA-D 部分采用按片段随机划分的 6,698/744 方案及缺失模态评估。本实验按演员留出，训练 200 轮，单模态对照分别重新训练。数据筛选、划分、输入及训练安排都有差异，结果不能直接与参考稿的数字排名比较。
- 每路 10 个模拟单模态客户端，按类别分层，分区种子分别为 42 和 43。客户端是模拟分区，与演员身份没有一一对应关系。客户端依次执行线性映射至 128 维、ReLU、单层单向 GRU 和时间均值池化。预训练使用 Adam，学习率 0.0005，5 个 epoch。各折复用本折预训练权重，每折 20 个客户端独立生成权重和 15 维类中心距离指纹。ISODATA 在本折训练指纹上无监督选阈值。仅 GMM-BIC 对照使用双精度。
- 协同训练种子为 101、202、303，批量 64，MSL 使用 AdamW，客户端和服务器学习率均为 0.0002，服务器 dropout 为 0.2。MSL 按预测组轮换选人。训练时按同一情绪弱配对，允许来自不同片段。评估时按真实片段对齐两路输入，各路选择该模态编号最小的代表客户端。每 10 轮组内聚合和测试一次，含初始状态共 21 次评估。主指标固定为第 200 轮测试准确率。
- 每轮参与人数等于 ISODATA 发现的组数。RandomSL 不接收分组，只按人数预算随机选人并均值融合。FedAvg-LF、COOL-inspired 可用真实模态，分别进行概率平均及注意力融合。MU-SplitFed 沿用预测分组，每轮服务器更新五次。CSFL-G 和关闭卸载的本机执行对照仅改变调度，复用 MSL 分类轨迹。每折每种子共训练五条独立的主实验曲线。
- 已知模态对照只在预测分组错误时追加训练。若组数有变化，模型槽数与每轮人数也随之改变，解释时需区分。单模态对照分别复用本折对应的 10 个客户端、预训练权重及分区，单组、一个槽、每轮一人，共 200 轮。它们与双模态的参与人数、训练输入量和融合参数有差异。对照反映在此配置下使用两路输入的总效果，不能单独识别融合算法的贡献。

## 复现实验

在仓库根目录执行。先按 [SOURCES.md](SOURCES.md) 核验数据、准备权重、提取并校验两路特征。重新训练请使用独立工作目录。相同配置重跑会核验已有结果及其输入摘要并跳过已完成的训练。不同版本的模型或预处理需要独立缓存。

```bash
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
out=outputs/crema-v1
CUDA_VISIBLE_DEVICES='' python -m experiment.crema.run prepare
python -m experiment.crema.run train --device cuda
python -m experiment.crema.unimodal train --device cuda
for i in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES='' python -m experiment.crema.timing --fold "$i" --phase profile
    CUDA_VISIBLE_DEVICES='' python -m experiment.crema.timing --fold "$i" --phase replay
done
```

训练时大张量留在主机，每批传输。GPU 进程限制 PyTorch 分配器使用显存的 6%，每条训练开始前等待至少 2 GiB 空闲。该限制不包含驱动和 CUDA 上下文开销。可用 `CUDA_VISIBLE_DEVICES=''` 和 `--device cpu` 改用 CPU。时延标定、频率监测和回放默认使用 CPU 8、9、10，可用 `--cpu` 和 `--monitor` 更换。

时延采用[现有系统仿真协议](../submission/README.md)，从冻结特征已就绪开始，计入并行启动和 200 轮训练。第 1 折实测编码器分段和整步用时，后续折核验架构和载荷后复用分段成本。服务器、聚合与分组等开销逐折标定。通过无线模型估计传输与卸载，另用整步标定检查结果对计算成本的敏感性。时延不含冻结特征提取、磁盘读写和测试评估，不能解释为实机部署或显卡训练的墙钟时间。

## 从记录离线重算

以下命令可在仓库或核验包根目录运行，需 Python 3.11 或更高版本，仅使用标准库。核验包还可在重算后执行 `sha256sum --check --quiet manifest.sha256`。

```bash
python3 -m experiment.har.metrics --cremad
python3 -m experiment.crema.timing --summary-root outputs/crema-v1
python3 -m experiment.har.compare --cremad
python3 -m experiment.crema.unimodal summary
```

原始训练曲线和运行记录位于 `outputs/crema-v1/cremad/fold_*/`。文件折号从 0 开始，报告显示从 1 开始。曲线中准确率及 F1 取值为 0 到 1，汇总表用百分数。以下表位于 `outputs/crema-v1/tables/`。

| 文件 | 核验内容 |
|---|---|
| `summary.csv`、`fold_scores.csv`、`runs.csv`、`curves.csv` | 全部主实验分类结果 |
| `discovery.csv`、`routing.csv`、`known_groups.csv` | 分组、测试路由和已知模态对照 |
| `head_scores.csv`、`unimodal_*.csv` | 联邦基线分类头和独立训练的单模态对照 |
| `timing_summary.csv`、`timing_folds.csv`、`timing_runs.csv` | 模拟时延、通信量和达标情况 |
| `schedule_runs.csv`、`calibration_sensitivity.csv` | 逐次调度比较和整步标定的影响 |
| `comparisons.csv`、`paired_comparisons.csv`、`joint.csv` | 平均差、逐条件差值和准确率与时延同时领先的次数 |
| `metric_inputs.csv`、`unimodal_inputs.csv` | 源文件路径与 SHA-256 |

在项目环境用 `python -m experiment.crema.figures` 重绘图表。运行 `python3 -m experiment.crema.package` 可生成 `outputs/MSL-CREMA-D.zip`。生成程序会在独立临时目录解压、重算各表并核验文件摘要。核验包不含媒体、样本分配明细、特征张量或模型权重。
