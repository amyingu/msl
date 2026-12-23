# 六个数据集的逐轮 GPU 实验

[六数据集实验操作手册](RUNBOOK.md)覆盖完整重训、时间预算、评估间隔、换种子、读取 CSV、绘图和制表。

在 613d3c6 的双计时实现上运行，固定划分 fold 0，种子 101、202、303。每个数据集八种方法，共 144 次下游训练。复用冻结的分区、预训练权重、分组、调度输入和模拟设备环境。每次运行 200 轮，记录第 0 到 200 轮。按原协议每十轮同步的分割学习方法保留同步间隔，轮间用固定代表和当前服务器评估，未启用临时聚合。测试结果没有反馈给优化器或用于早停。

[逐轮实测记录](results/dense_clocks/checkpoints.csv)中 accuracy 为百分数，F1 为 0 到 1 的比例，seconds 为校正后的端到端模拟秒。共 28,944 行数据。[校验值](results/dense_clocks/sources.csv)对应本地每次训练的 curve.csv。[归档核验](results/dense_clocks/validation.csv)包含 3,024 个与旧版同轮的实测点，最大准确率差为 0。新增 25,920 个轮间结果均由 GPU 实测。

## 同一预算的精度

每种口径按数据集取最快完成 200 轮的运行时间作为共同预算。每个种子使用预算内末次实测精度，三种子等权。两种口径各自定预算，横向比较同一列的方法。图中连线仅用于展示。计时规则及参考客户端预训练修正见 [CLOCKS.md](CLOCKS.md)，不计测试开销；模拟秒不代表单机 GPU 耗时。

|数据集|协同预算 s|MSL %|最佳基线 %|端到端预算 s|MSL %|最佳基线 %|
|---|---:|---:|---|---:|---:|---|
|PAMAP2|1926.57|89.41|CSFL-G 88.44|4342.72|88.62|CSFL-G 86.05|
|DSADS|364.55|81.48|COOL-inspired 84.30|668.31|81.45|COOL-inspired 83.30|
|CREMA-D|90.52|75.20|MU-SplitFed 75.08|125.26|74.90|MU-SplitFed 74.56|
|UCI-HAR|348.48|91.28|CSFL-G 91.66|564.32|91.22|CSFL-G 91.47|
|KU-HAR|366.21|45.87|COOL-inspired 60.32|498.13|48.22|COOL-inspired 54.85|
|MHEALTH|398.45|94.42|FedAvg-LF 98.28|487.28|93.43|FedAvg-LF 98.37|

- 协同训练从各自第 0 轮计时。[统计和标准差](results/dense_clocks/training/summary.csv) · [折线图](results/dense_clocks/training/budget_lines.pdf) · [局部放大](results/dense_clocks/training/budget_lines_zoom.pdf)
- 端到端包含[必要启动开销](results/dense_clocks/startup.csv)。[统计和标准差](results/dense_clocks/end-to-end/summary.csv) · [折线图](results/dense_clocks/end-to-end/budget_lines.pdf) · [局部放大](results/dense_clocks/end-to-end/budget_lines_zoom.pdf)
- [CREMA-D 两个时钟均取 90 秒](results/dense_clocks/cremad90.pdf)时，MSL 分别为 75.18% 和 74.77%，MU-SplitFed 为 75.08% 和 74.36%。[对应数据](results/dense_clocks/cremad90.csv)
- [统一 200 轮的最终精度](results/dense_clocks/final200.csv)中 MSL 仅在 PAMAP2 排第一。CREMA-D 的 MSL 为 75.16%，MU-SplitFed 为 76.35%。同时间和同轮数的排名有区别。此前每 10 轮评估可能漏掉中间的波动，CREMA-D 和 UCI-HAR 的预算第一名均发生过变化。

## 首次达标时间

[完整 200 轮多目标表](results/dense_clocks/paired_200.csv)和[逐次命中记录](results/dense_clocks/paired_200_runs.csv)不受自动预算截断。每次取首次测试精度达到目标的实测时刻，再对命中的种子求均值，不代表后续持续达标。预算内的统计另见两个目录中的 tta.csv 和 tta_wide.tex。

[逐目标对照](results/dense_clocks/ranks.csv)按六个数据集各六个预设目标统计，只比较三个种子都达标的方法。34 个目标有 MSL 和至少一个基线可比。MSL 的平均时间严格低于最快合格基线的目标数为协同训练 26 个，端到端 21 个。PAMAP2 的 90% 目标，MSL 仅命中 1/3，基线均未全部命中。DSADS 的 85% 目标，MSL 为 0/3，有两个基线全部命中。不同目标共享训练轨迹，不能当作独立实验；这些计数仅作描述性分析。三个种子和固定划分不足以证明微小差异具有统计显著性。

## 运行

在仓库根目录按 [BUDGET.md](BUDGET.md) 配置 dev 环境和数据。以下命令顺序执行以节省显存。本次实跑在约 24 GB 空闲显存下按种子并行，各自独立写入同名种子目录。已有完整曲线且校验通过时复用，独立重训可使用干净的 outputs/dense-clocks 目录。

```bash
export MSL_CLUSTER_TRAIN=outputs/weak-cluster-gpu MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for seed in 101 202 303; do
  python -u -m experiment.weak_formal.dense_train --seed "$seed" || exit 1
done
python -m experiment.weak_formal.dense_report --collect
```

仅从仓库中的逐轮记录重建全部图表和统计可运行 `python -m experiment.weak_formal.dense_report`。
