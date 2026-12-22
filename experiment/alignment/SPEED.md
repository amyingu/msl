# 组内 FedAvg 按预计耗时分批

基于提交 `a66bc74` 的[方案 C](PARTICIPATION.md)。30 对的固定轮数模拟时延全部下降，最终准确率 8 胜 2 平 20 负。建议保留随机轮换作为对照，速度分组作为时延优先选项。

## 方法

沿用 1 个本地 epoch 的指纹、ISODATA 与随机初始化。用每个客户端的本地样本数除以 64，乘以离线标定的每批计算周期数，再除以场景中的设备主频，估计一个 epoch 的耗时。标定依赖已有客户端模型配置，部署时需提供相应实测信息。每组按耗时升序排列，同耗时按编号排序。各组同时选前 5 人，再同时选后 5 人，固定重复一次。对照每两轮重新随机排列。每人参与两次，总计 3 个 epoch。改变了搭档、顺序与两轮后是否重新分组，无法单独归因于其中一项。

PAMAP2 固定划分、DSADS 4 折、CREMA-D 5 折，各用 101、202、303 三个种子。每个设备场景单独训练，复用 C 的 30 条曲线，新跑 30 条。下游共同 ID、跨周期调度、D2D 和批量 64 不变。逐对核对模型与曲线摘要、样本批次、预训练样本量、步数及通信量。分类来自真实训练，时间来自原设备与信道回放。种子共享数据划分，差异仅作描述。

## 200 轮结果

箭头从随机轮换指向速度分组。固定轮数总通信量相同，时延差全部来自初始化。等待估计假设同轮同时开始计算，将各参与者与当轮最慢者的计算时长差求和，不包含网络等待。

| 数据集 | 准确率 % | 宏 F1 % | 累计计算等待减少 | 初始化时延减少 | 总时延 s | 总时延减少 |
|---|---:|---:|---:|---:|---:|---:|
| PAMAP2 | 84.30 → 84.33 | 82.86 → 83.11 | 34.10% | 14.50% | 6613.23 → 6056.54 | 8.42% |
| DSADS | 84.67 → 83.97 | 83.27 → 82.53 | 42.12% | 18.31% | 853.55 → 786.14 | 7.90% |
| CREMA-D | 72.47 → 72.37 | 72.27 → 72.15 | 22.92% | 10.94% | 198.73 → 190.15 | 4.32% |

每 10 轮评估一次。按 80%、80%、70% 的首次达标门槛，两方案均全部达标。平均总时延分别减少 5.80%、10.98%、5.46%，累计通信分别增加 38.85%、3.86%、1.27%。固定轮数通信相同，首次达标所需轮数可不同。测试轨迹仅用于事后比较。

## 复现

保留上轮数据与结果，在 dev 环境执行。预训练的 CREMA-D 使用 CPU，其他预训练及下游训练使用 GPU。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for ds in pamap2 dsads cremad
do
  python -m experiment.alignment.speed_prepare "$ds"
  python -m experiment.alignment.speed_train --dataset "$ds"
done
python -m experiment.alignment.speed_results
MSL_HAR_PILOT=outputs/cn-pilot CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests
```

[汇总](../../outputs/speed-v1/tables/summary.csv)、[逐次记录](../../outputs/speed-v1/tables/runs.csv)、[配对差值](../../outputs/speed-v1/tables/pairs.csv)、[达标成本](../../outputs/speed-v1/tables/targets.csv)。达标表 first 表示随机轮换，fedavg 表示速度分组。本地 outputs 由 Git 忽略。
