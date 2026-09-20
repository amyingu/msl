# 已有ISODATA分组与调度审计

只读取已有分组，使用现有调度器模拟200轮，seed101，B为数据集模态数；不训练、不修改分组。
真实模态仅用于离线评分，不传入预测簇调度器。选中次数不代表已完成的梯度更新次数。

| 数据集/划分 | 预测/真实簇数 | 所有簇内部纯净 | 完整模态覆盖率 | 各模态选中次数 |
|---|---:|---|---:|---|
| uci_har/repeat_01 | 2/2 | True | 1.000 | acc: 200, gyro: 200 |
| uci_har/repeat_02 | 2/2 | True | 1.000 | acc: 200, gyro: 200 |
| uci_har/repeat_03 | 2/2 | True | 1.000 | acc: 200, gyro: 200 |
| uci_har/repeat_04 | 2/2 | True | 1.000 | acc: 200, gyro: 200 |
| uci_har/repeat_05 | 2/2 | True | 1.000 | acc: 200, gyro: 200 |
| mhealth/fold_01 | 4/4 | True | 1.000 | acc: 200, ecg: 200, gyro: 200, mag: 200 |
| mhealth/fold_02 | 4/4 | True | 1.000 | acc: 200, ecg: 200, gyro: 200, mag: 200 |
| mhealth/fold_03 | 4/4 | True | 1.000 | acc: 200, ecg: 200, gyro: 200, mag: 200 |
| mhealth/fold_04 | 4/4 | True | 1.000 | acc: 200, ecg: 200, gyro: 200, mag: 200 |
| mhealth/fold_05 | 4/4 | True | 1.000 | acc: 200, ecg: 200, gyro: 200, mag: 200 |
| pamap2/fold_01 | 4/3 | True | 0.500 | acc: 150, gyro: 300, mag: 150 |
| pamap2/fold_02 | 7/3 | True | 0.000 | acc: 171, gyro: 260, mag: 169 |
| pamap2/fold_03 | 5/3 | True | 0.200 | acc: 240, gyro: 240, mag: 120 |
| pamap2/fold_04 | 7/3 | True | 0.140 | acc: 258, gyro: 258, mag: 84 |
| pamap2/fold_05 | 6/3 | True | 0.165 | acc: 302, gyro: 199, mag: 99 |
| pamap2/fold_06 | 6/3 | True | 0.165 | acc: 302, gyro: 199, mag: 99 |
| pamap2/fold_07 | 8/3 | True | 0.000 | acc: 225, gyro: 225, mag: 150 |
| pamap2/fold_08 | 6/3 | True | 0.165 | acc: 201, gyro: 300, mag: 99 |
| iemocap/fold_01 | 3/3 | True | 1.000 | audio: 200, text: 200, video: 200 |
| iemocap/fold_02 | 3/3 | True | 1.000 | audio: 200, text: 200, video: 200 |
| iemocap/fold_03 | 3/3 | False | 0.910 | audio: 218, text: 200, video: 182 |
| iemocap/fold_04 | 3/3 | False | 0.910 | audio: 218, text: 200, video: 182 |
| iemocap/fold_05 | 3/3 | True | 1.000 | audio: 200, text: 200, video: 200 |

纯净不等于正确分区：同一模态拆成多簇时，按簇均分机会会偏向被拆得更多的模态。
覆盖率高不保证最终精度高；精度与收敛必须通过独立训练对照验证。
