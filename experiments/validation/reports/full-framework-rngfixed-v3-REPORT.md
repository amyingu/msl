# SL 受控探针结果

当前汇总 10 个已完成配置；已创建划分目录内另有 2 个条件未完成。未创建的划分不在此计数中。
同一seed内初始化、训练基础配置和10个测试面板一致。
评估随机状态隔离：conditional。
融合设置：matched。matched表示调度和融合一起采用各条件的分组；singleton表示只改变调度。

| 数据集/划分 | seed | 条件 | Acc | macro-F1 | 训练秒 | 完整覆盖率 |
|---|---|---|---:|---:|---:|---:|
| mhealth/fold_01 | seed_101 | correct | 0.8314 | 0.8054 | 9.36 | 1.000 |
| mhealth/fold_01 | seed_101 | wrong | 0.6029 | 0.5422 | 9.25 | 0.100 |
| pamap2/fold_08 | seed_101 | correct | 0.3900 | 0.2727 | 8.59 | 1.000 |
| pamap2/fold_08 | seed_101 | wrong | 0.4232 | 0.3192 | 8.07 | 0.200 |
| pamap2/fold_08 | seed_101 | random | 0.4487 | 0.3421 | 8.39 | 0.300 |
| pamap2/fold_08 | seed_101 | isodata | 0.4078 | 0.3289 | 8.45 | 0.165 |
| uci_har/repeat_01 | seed_101 | correct | 0.8734 | 0.8725 | 6.12 | 1.000 |
| uci_har/repeat_01 | seed_101 | wrong | 0.8248 | 0.8023 | 6.25 | 0.800 |
| uci_har/repeat_01 | seed_101 | random | 0.8728 | 0.8717 | 5.90 | 0.615 |
| uci_har/repeat_01 | seed_101 | isodata | 0.8734 | 0.8725 | 6.52 | 1.000 |

达标轮数与时间见 comparison.csv，空值为未达到。连续两个评估点的记录为首个点，须待下一评估点确认，不等于此后永远达标。
本机单GPU顺序执行训练时间不等于分布式同步/D2D时间。小规模机制探针不证明所有数据集上的普遍优势。
共享GPU上的计算时间仅作开发记录，不作为正式加速证据；达标轮数也需要多种子验证。
singleton只验证调度；matched验证调度与融合的整体组合。均需多fold和多seed后才能作范围更广的结论。

未完成条件：

- `mhealth/fold_01/B4/seed_101/random`
- `mhealth/fold_01/B4/seed_101/isodata`
