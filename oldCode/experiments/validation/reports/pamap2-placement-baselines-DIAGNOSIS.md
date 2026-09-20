# PAMAP2 / IEMOCAP 全链路定位与体部位修正

## IEMOCAP：不是划分或发现失败

Session 5 hold-out 与 MM-DFN 等开源设定一致。ISODATA 精确还原三模态（Q̂=3，ARI=1）。槽位拼接上三种子均为 ISODATA = Oracle > Random（0.583 vs 0.532）。KMeans-5 均值 0.587，差值 0.4 个百分点，小于种子标准差，不能当作发现算法输给乱设 K。GMM+BIC 选 Q̂=8 是未知 Q 基线偏弱，不是测试协议错误。

## PAMAP2 传感器类型：三处叠加

1. **划分/模态定义**：acc/gyro/mag 把三只 IMU 的同类通道拼在一起。开源 HAR/FL（AttnSense、ailabteam/Multi-Modal-FL）按 **手/胸/踝** 当模态。同类传感器跨部位差异大，ISODATA 把 acc/gyro 再切开（Q̂=6），调度变成偏加速度，槽位拼接上过分裂 Acc 甚至高于 Oracle。
2. **阈值搜索**：单 hold-out 上再切 50% 客户端（15 人）时，ISODATA 网格只出现 Q̂=2 或 4，选不到 KMeans 在全量 30 人上轮廓系数最高的精确三簇。
3. **训练**：槽位拼接本身有效（Oracle > Random）；问题在身份不是真模态。

## 修正（仅审计）

模态改为手/胸/踝（每路仍 9 通道：该部位 ±16g acc+gyro+mag）；512 窗；hold-out 107+108；ISODATA 在 **全部 30 个训练客户端** 上用轮廓系数选参（仍不用 ARI）。得到 ISODATA Q̂=3、ARI=1。

Acc 均值：Random 0.457，GMM+BIC 0.500，KMeans-2 0.593，KMeans-5 0.700，KMeans-3 / **ISODATA / Oracle 0.726**。三种子同向。
