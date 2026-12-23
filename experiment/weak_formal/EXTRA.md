# 六个数据集的时间与准确率曲线比较

[六数据集局部放大](results/extra_zoom.pdf) · [逐数据集分组放大（六页）](results/extra_detail.pdf)

放大图读取同一份 extra_curves.csv，保留三个种子的阶梯均值，不平滑或外推。不同数据集使用不同坐标范围。每页左上为全景，阴影框对应下排放大区，右上为早期训练。下排两组共用坐标，MSL 在两组中均为红色星标线。落在局部坐标范围外的曲线可在全景查看。
[原始时间轴](results/extra_time.pdf) · [逐时刻领先差值](results/extra_gap.pdf) · [逐检查点数据](results/extra_curves.csv) · [汇总](results/extra_summary.csv) · [逐种子结果](results/extra_runs.csv) · [一对一比较](results/extra_paired.csv) · [领先时长](results/extra_gap.csv)

## 设计

采用[固定划分](FIXED_EIGHT.md)的同一套八种方法。保留 PAMAP2、DSADS、CREMA-D，增加 UCI-HAR、KU-HAR 第 0 号受试者划分、MHEALTH。每个数据集取种子 101、202、303，200 轮，每 10 轮评估一次，使用 Warm-20 加服务器余弦衰减。时间为计入启动、规划、计算和传输的模拟秒，排除测试。每个数据集取一个划分，不能据此推断跨划分显著性。

- 时间平均准确率按每个种子分别计算。从八种方法都完成初始化到首个方法完成 200 轮，将已发布准确率按持续时间加权，不插值，然后对种子等权平均。表中最强基线按此均值选定。共同时间段较短时，这个指标可能主要反映后期表现。
- 领先时长占比使用同一窗口。每个时刻用 MSL 减去当时七种基线中的最高精度，严格大于零才算领先。最强基线可以随时间和种子变化，这比对比一个固定方法更严格。差值图横轴为每个种子共同时间段内的相对进度，各子图纵轴刻度独立。原始时间图显示三个种子均值，从各方法三个种子均可用时开始。
- 一对一比较使用该对方法共同可用的区间，可比八方法共同区间更长。汇总中的附加达标目标沿用前三个数据集的设置，三个新数据集统一用 80% 作参考，未达到目标保留空值。筛选主要看时间平均和持续领先，无需选择达标阈值。

## 来源和差异

新增三个数据集的 MSL 及缺失的聚类基线使用 GPU 补训。保留归档中的 RandomSL、FedAvg-LF、COOL-inspired。UCI-HAR 和 MHEALTH 复用同分组 MU-SplitFed 和 CSFL-G 的分类曲线并共享参考预训练启动时间。UCI-HAR 的 StatCluster-SL 与原 ISODATA 轮询组相同，复用对应分类轨迹并独立计算启动和训练成本。

KU-HAR 历史分组为 5 和 15 人，新输入统计量指纹配合 ISODATA 得到两个 10 人组。按新分组重新生成名单，另训同组 MU-SplitFed 与 CSFL-G 分类器，并对相同物理场景重新计时。分组结果与模态真值的比对只用于核验。MHEALTH 四组沿用整数规划，每周期每个客户端恰好参与一次。枚举 10000 个候选组合的规划耗时计入首轮。三套新数据均复用已有数据、预训练权重及设备标定。

## 复现

使用[项目环境](REPRODUCE.md)并保留 outputs 中的 submission-v1、pilot-m1-09z8l21q、baseline-check-v1、har-v1 及原三数据集结果。命令从仓库根目录执行。CPU 计时会随机器负载浮动，准备与聚类计时使用逻辑核 8。

```bash
export MSL_CLUSTER_TRAIN=outputs/weak-cluster-gpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m experiment.weak_formal.extra prepare
python -m experiment.weak_formal.extra cluster
python -m experiment.weak_formal.extra train
python -m experiment.weak_formal.extra baselines
python -m experiment.weak_formal.extra_report
python -m experiment.weak_formal.extra_zoom
```

## 结果

|数据集|MSL 时间平均精度|最强固定基线|基线时间平均精度|差值（百分点）|领先全部基线的时间占比|MSL 最终精度|
|---|---:|---|---:|---:|---:|---:|
|pamap2|89.00%|CSFL-G|86.75%|+2.25|91.9%|89.83%|
|dsads|79.63%|MU-SplitFed|78.15%|+1.48|32.2%|81.65%|
|cremad|74.87%|MU-SplitFed|74.45%|+0.42|61.7%|75.16%|
|uci_har|90.62%|MU-SplitFed|90.02%|+0.60|44.9%|90.43%|
|kuhar|46.97%|MU-SplitFed|46.76%|+0.21|31.9%|46.18%|
|mhealth|94.64%|MU-SplitFed|94.19%|+0.45|36.4%|93.69%|

PAMAP2 在差值和持续领先两方面都最突出。DSADS 在少量早期时段领先较多，按持续时间看只在约三分之一的共同区间领先所有基线。CREMA-D 差值小，但领先时长占比更高。新数据集没有同时改善这两个指标。UCI-HAR 的差值略高于 CREMA-D，持续领先占比低于 CREMA-D。

共同窗口的起点会影响结论。单独与 MU-SplitFed 比较，从双方初始化完成到先结束训练为止，MSL 在 PAMAP2、DSADS、CREMA-D、UCI-HAR、KU-HAR、MHEALTH 上的时间平均准确率差依次为 +7.28、+2.93、+1.82、+2.28、+0.99、−4.25 个百分点。MHEALTH 的规划耗时分别为 34.73、38.42、36.49 秒，八方法共同窗口截去了部分早期劣势。达到 80% 时，MSL 平均耗时约 145.7 秒，MU-SplitFed 为 122.2 秒。KU-HAR 两者都未达到 80%。建议保留原三数据集并把本轮作为补充分析，不根据测试结果挑选替换数据集。
