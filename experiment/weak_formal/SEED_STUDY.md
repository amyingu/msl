# 七个种子的独立对照

[七种子首次达标统计](results/seed_study/seven_tta/README.md)包含两种时间口径、七个单独种子的明细和方法间比较。
固定第 0 折，复用 [原实验](DENSE_CLOCKS.md) 的数据、分区、预训练编码器、硬件标定与模型设置。新种子同时用于下游训练和设备场景。每个种子单独运行六个数据集、八种方法、200 轮。每轮测量固定代表模型，沿用原同步策略。每个种子有 48 次 GPU 训练，含初始点共 9,648 次测量。没有合并种子或选择最优种子。

|种子|分数据集的表格与曲线|逐轮记录|预算和第 200 轮|首次达标|
|---|---|---|---|---|
|1|[报告](results/seed_study/1/README.md)|[CSV](results/seed_study/1/checkpoints.csv)|[CSV](results/seed_study/1/summary.csv)|[CSV](results/seed_study/1/targets.csv)|
|42|[报告](results/seed_study/42/README.md)|[CSV](results/seed_study/42/checkpoints.csv)|[CSV](results/seed_study/42/summary.csv)|[CSV](results/seed_study/42/targets.csv)|
|7|[报告](results/seed_study/7/README.md)|[CSV](results/seed_study/7/checkpoints.csv)|[CSV](results/seed_study/7/summary.csv)|[CSV](results/seed_study/7/targets.csv)|
|3407|[报告](results/seed_study/3407/README.md)|[CSV](results/seed_study/3407/checkpoints.csv)|[CSV](results/seed_study/3407/summary.csv)|[CSV](results/seed_study/3407/targets.csv)|
|101|[报告](results/seed_study/101/README.md)|[CSV](results/seed_study/101/checkpoints.csv)|[CSV](results/seed_study/101/summary.csv)|[CSV](results/seed_study/101/targets.csv)|
|202|[报告](results/seed_study/202/README.md)|[CSV](results/seed_study/202/checkpoints.csv)|[CSV](results/seed_study/202/summary.csv)|[CSV](results/seed_study/202/targets.csv)|
|303|[报告](results/seed_study/303/README.md)|[CSV](results/seed_study/303/checkpoints.csv)|[CSV](results/seed_study/303/summary.csv)|[CSV](results/seed_study/303/targets.csv)|

种子 101、202、303 从原始 [28,944 条逐轮记录](results/dense_clocks/checkpoints.csv) 直接拆分，保留原始端到端时间，逐条轨迹减去第 0 轮时间得到协同训练时间。这里的预算按单个种子计算，可能与原三种子共同预算下的结果不同。复算这三份报告只需执行以下命令，无需重新训练。

```bash
python -m experiment.weak_formal.seed_report --seeds 101 202 303
```

## 读表

- training_s 从第 0 轮开始，end_to_end_s 含必要初始化，两者都是模拟秒，排除冻结特征提取与测试开销。accuracy 为百分数，F1 为 0 至 1。cycle 表示 MSL。完整每轮精度来自真实训练，通信及分布式计算采用仿真。sources.csv 记录设备环境摘要及原始曲线 SHA-256。
- 每个种子、数据集和时钟独立取八种方法最早完成第 200 轮的时刻作为共同预算。summary.csv 中 accuracy 是截止时最后一个已完成评估的精度，final200 是固定轮次结果。不同种子的截止点可能不同。seed 42 的 PAMAP2 端到端截止时，RandomSL 和 UpdateCluster-SL 尚未完成初始化，标 NA。full200.pdf 展示不截断的全部轨迹。
- targets.csv 的 first_s 是完整 200 轮内的首次命中时间，空白表示未命中。within_budget 指是否在对应预算内命中。各报告加粗预算精度最高值，平分时一并标出。论文合并原三种子时建议预先确定种子集合，对相同固定秒数重新截断每条轨迹，报告所有种子和未达标数，避免按胜负选取种子。
- 仅对新增的四个种子重新计算其下的发现分组、物理环境、全周期调度和传输时延。24 个 ISODATA 分组均与原始固定分组等价。plan.inputs 通过旧场景 101 获取并核验固定模型开销与分组，重新生成每个新种子的设备和衰落。旧时延轨迹不参与新结果。服务器和设备沿用原标定，调度与搜索的 CPU 开销会因运行环境而波动。

## 复现

沿用 [环境和输入](RUNBOOK.md)。从仓库根目录只重绘新增四个种子的图表用以下命令。

```bash
python -m experiment.weak_formal.seed_report --seeds 1 42 7 3407
```

本机重训按下列顺序执行。逐种子串行可降低显存压力。准备阶段沿用标定 CPU 核 8。已有的 outputs/seed-study-v1 目录可续跑，完全重训应先备份并移开该目录。新结果保存在独立的 results/seed_study 下。

```bash
python -m experiment.weak_formal.seed_study
for seed in 1 42 7 3407; do
  python -u -m experiment.weak_formal.seed_study --seed "$seed" || exit 1
done
python -m experiment.weak_formal.seed_report --collect --seeds 1 42 7 3407
```

本次四路并行启动，3407 在 CREMA-D 后因显存余量保护暂停，待其他任务释放显存后复用已完成曲线续跑。训练日志、调度、分项时延和联邦选择记录保存在 outputs/seed-study-v1。--collect 会校验原始训练输出并重新计量部分 CPU 开销，精确重画当前图请省略此选项。
