# 协同训练与端到端计时对照

最新的逐轮 GPU 实验见 [DENSE_CLOCKS.md](DENSE_CLOCKS.md)。本页保留每 10 轮评估的历史结果。
采用六个固定划分、八种方法、三个种子（101、202、303）。[原始准确率和时间](results/extra_curves.csv)来自 144 次完整训练，每次 200 轮，第 0 轮和每 10 轮评估，共 3,024 个实测点。两种计时共用准确率、客户端选择和轮内开销。此次为模拟时间复算，没有重新训练或补造轮间精度。所有计时均排除离线数据准备和测试集评估。

## 计时规则

- training 以每条轨迹的第 0 轮为零点，保留归档中协同训练阶段的调度、计算、传输、D2D 和同步开销。它回答初始化已完成后，需要多少时间达到某一表现。
- end-to-end 从模拟系统启动计时。按协议计入发现、必要的预训练和模型传输。FedAvg-LF 与 COOL-inspired 从每个已知模态编号最小的客户端初始化全局编码器，后续本地更新从全局副本出发。两者扣除全员并行预训练时间，加入所有参考客户端中最慢者的时间，保留原网络成本。单客户端按 5 × 样本数 / 64 × 每批标定周期数 / 设备频率计算。这是按必要工作量建模，假设未使用的预训练可跳过。历史训练通过预生成检查点加载模型。
- RandomSL 保留独立本地编码器，UpdateCluster-SL 依赖全员更新。StatCluster-SL 已对可复用的兼容权重减免预训练。MSL、MU-SplitFed、CSFL-G 共享参考初始化。这六种方法保留归档成本。[标定快照](results/clocks/pretraining.csv)与[逐次启动成本](results/clocks/end-to-end/startup.csv)可追溯修正量。
- 同一数据集和同一口径，取 24 条轨迹中最早完成 200 轮的时间为公共预算，取预算内最后实测准确率，允许下降。两列的绝对秒数不同，不能将其差值解释成启动收益。每个方法从全部种子就绪时起绘，先取各自最近实测点再求平均。折线纯用于展示。

## 公共预算下的准确率

|数据集|协同预算 s|MSL %|最强基线 %|端到端预算 s|MSL %|最强基线 %|
|---|---:|---:|---|---:|---:|---|
|PAMAP2|1926.57|89.69|CSFL-G 88.57|4342.72|88.62|CSFL-G 85.77|
|DSADS|364.55|81.46|MU-SplitFed 83.00|668.31|81.45|COOL-inspired 82.56|
|CREMA-D|90.52|75.16|MU-SplitFed 75.38|125.26|74.90|MU-SplitFed 75.23|
|UCI-HAR|348.48|91.29|COOL-inspired 91.10|564.32|91.51|COOL-inspired 91.18|
|KU-HAR|366.21|46.71|COOL-inspired 59.90|498.13|48.39|COOL-inspired 55.25|
|MHEALTH|398.45|94.33|FedAvg-LF 98.33|487.28|93.60|FedAvg-LF 97.60|

[协同训练曲线](results/clocks/training/budget_lines.pdf) · [协同统计](results/clocks/training/summary.csv) · [端到端曲线](results/clocks/end-to-end/budget_lines.pdf) · [端到端统计](results/clocks/end-to-end/summary.csv)。各目录内 runs.csv 含各次截止点，tta.csv 仅统计预算内命中，summary.csv 提供样本标准差。三个种子的均值排名不足以判定显著性。

## 同一目标与同一秒数的核对

[200 轮配对时间](results/clocks/paired_200.csv)和[逐种子记录](results/clocks/paired_200_runs.csv)不施加自动预算截断。每个目标以首次实测达到或超过该值的轮次为准，两个时间戳对应相同检查点。均值仅含达标种子，未命中留空。单次命中不能保证后续维持。CREMA-D 达到 70% 时，MSL 和 MU-SplitFed 均为 3/3，协同训练分别为 9.79、16.66 秒，端到端分别为 56.54、63.41 秒。两者初始化相同，差值来自协同训练。

[CREMA-D 相同 90 秒对照图](results/clocks/cremad90.pdf)和[八方法结果](results/clocks/cremad90.csv)单独固定两个时钟的读数为 90 秒。MSL 协同训练精度 75.03%，低于 MU-SplitFed 的 75.38%。端到端精度 74.04%，高于 MU-SplitFed 的 73.46%。固定秒数包含初始化时可用于训练的时间更少。排名对预算敏感，不宜选择单一截止点宣称普遍领先。

## 复现

在仓库根目录使用 [BUDGET.md](BUDGET.md) 的 dev 环境。以下命令使用 Git 中的固定归档和标定快照。

```bash
for clock in training end-to-end; do
  python -m experiment.weak_formal.retrain --replay --budget auto --clock "$clock" \
    --datasets pamap2 dsads cremad uci_har kuhar mhealth --out outputs/clock-study
done
python -m experiment.weak_formal.compare_clocks outputs/clock-study
```

若需重新生成预训练时间快照，准备完整本地分区、硬件标定及所有折的设备配置后运行 `python -m experiment.weak_formal.clocks`。若需 GPU 逐轮重训，在上述循环中将 `--replay` 换成 `--device cuda --eval-every 1`。输出在对应的 budget_train_fixed 目录下，compare_clocks 仅针对每 10 轮评估的归档复算。自定义秒数仍可使用 --budget，超过归档长度需重新训练。
