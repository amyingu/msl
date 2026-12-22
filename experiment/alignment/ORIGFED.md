# 原始分区上的弱配对与组内 FedAvg

在 d717922 上验证原分区、弱配对、随机半员 FedAvg、全周期调度和 D2D 的组合。**固定全周期调度时，替换初始化在三个数据集均缩短模拟时间，但只有 CREMA-D 的平均准确率提高。** 上一轮的初始化优势不能直接推广至原分区。

## 第 200 轮准确率 %

| 原始分区 | PAMAP2 | DSADS | CREMA-D |
|---|---:|---:|---:|
| 本地 5 轮 + 轮询 | 88.82 | 84.40 | 72.10 |
| 本地 5 轮 + 全周期 | 88.17 | 84.62 | 72.04 |
| 组内 FedAvg + 轮询 | 86.58 | 84.61 | 72.46 |
| 组内 FedAvg + 全周期 | 85.77 | 84.57 | 72.45 |
| 另列新分区 G，组内 FedAvg + 全周期 | 84.77 | 84.80 | 72.72 |

## 固定全周期调度，仅替换预训练方案

| 数据集 | 准确率差（百分点） | 胜 / 平 / 负 | 总模拟时间 s（本地 → 组内） | 节时 | 总通信增幅 |
|---|---:|---:|---:|---:|---:|
| PAMAP2 | −2.40 | 1 / 0 / 2 | 6286.64 → 5763.56 | 8.32% | 2.24% |
| DSADS | −0.05 | 5 / 0 / 7 | 774.67 → 737.39 | 4.81% | 5.76% |
| CREMA-D | +0.41 | 9 / 1 / 5 | 202.03 → 185.17 | 8.35% | 4.03% |

PAMAP2 的三个下游种子依次变化 +0.06、−4.11、−3.15 个百分点。与[新分区 G](FACTOR.md)相比，相同组合换回原分区后分别变化 +1.00、−0.23、−0.27 个百分点。原分区在 PAMAP2 上的优势没有与 FedAvg 增益简单叠加。固定组内预训练后，将轮询切换至全周期，三套数据分别节时 13.02%、11.01%、6.75%。以上差值均由未舍入数据计算。

## 设计与证据

- PAMAP2 固定划分，DSADS 4 折，CREMA-D 5 折。每折复用预训练权重，下游种子 101、202、303。60 条历史曲线经摘要核验，另跑 60 条 GPU 训练。样本量和分区按历史记录核对。10 个划分独立提取第一个本地 epoch 的指纹并搜索 ISODATA 阈值，全部与原分组一致，ARI 均为 1。
- 本地方案训练 5 个 epoch 后采用最低编号参考编码器。组内方案重新随机初始化，每组每轮 5 人，4 轮中每人参加两次，合计实际遍历 3 次。因训练量也变化，不能将所有差异归因于聚合。组内训练 CREMA-D 用 CPU，其余用 GPU。弱配对使用相同的类别采样规则、种子及选人计划，回放核对覆盖率和匹配数。测试使用真实配对模态。检查评估代码并用合成输入验证改变测试标签不改变 logits，该检查不涵盖全部数据处理流程。
- 分类来自实测。时间与通信基于固定历史调度和 D2D 方案回放，含初始化。扣除 4 个本地 epoch 后加入 4 轮模型传输、本地计算和同步聚合。未单独消融 D2D。分区比较同时改变训练样本分发和预训练数据。小幅均值变化不代表统计显著。

[汇总](results/origfed/summary.csv)、[配对](results/origfed/pairs.csv)、[胜负](results/origfed/contrasts.csv)、[曲线](results/origfed/curves.csv)、[逐次来源](results/origfed/runs.csv)、[聚类记录](results/origfed/discovery.csv)。配对表以 fed_cycle 减 reference，saved_s 为对照耗时减 fed_cycle 耗时。

保留 order-cycle-v1、原始训练输入与标定、alignment-v1 汇总和三因素结果。仓库根目录 dev 环境运行。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for ds in pamap2 dsads cremad
do
  python -m experiment.alignment.origfed_prepare "$ds"
  python -m experiment.alignment.origfed_train --dataset "$ds"
done
python -m experiment.alignment.origfed_results
```
