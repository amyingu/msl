# 论文核心思想

面向单模态客户端参与多模态任务的分割学习。

## 创新点 1：无模态标签的潜在模态簇发现

客户端预训练编码器提取类中心距离指纹，未知模态数时用 ISODATA 聚类。对照为固定 K 的 K-Means 与 GMM+BIC。

## 创新点 2：模态感知客户端调度

按发现簇做固定预算组轮转调度，融合为固定 8 槽拼接（宽度对齐 `q_max`，不随 Q̂ 改网络形状）。对照为 Random。训练预算为 \(B\in\{Q,Q+1,2Q\}\)，**主表为 \(B=Q\)**。正确 K 的 K-Means 在本协议下与真模态划分 ARI=1 时与 Oracle 重合，主表可不单列 Oracle；Target 分母用同一 seed 的 `kmeans_Q` 曲线峰值。

## 创新点 3：异构端侧协同加速

D2D 快帮慢、Load-Balancing、Model-Lightweight（按模态 HDC）已在 `src/msl/d2d/` 与 `src/msl/hdc/` 实现；学习数字来自 `outputs/`。系统表必须用 `d2d-frozen-1.0`。物理测试床未做。
