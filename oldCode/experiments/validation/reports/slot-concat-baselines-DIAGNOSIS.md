# 槽位拼接：发现基线对照

日期：2026-09-18。正式融合仍为 `group_attention`；本表用审计 `group_slot_concat`（8 槽，无原型）。ISODATA 阈值按新 hold-out 用轮廓系数重搜（真值不参与选参）。UCI 在单 repeat 上重搜会过分裂，改回全部 5 个 repeat 的数据集级搜索，阈值与旧冻结合相同。

## 发现质量（本 hold-out）

| 数据集 | ISODATA Q̂ / ARI | 正确 K 的 K-Means | GMM+BIC Q̂ / ARI |
|---|---|---|---|
| UCI-HAR | 2 / 1.00 | kmeans_2 精确 | 4 / 0.48 |
| MHEALTH | 4 / 1.00 | kmeans_4 精确 | 2 / 0.32 |
| PAMAP2 | 6 / 0.65 | kmeans_3 精确 | 2 / 0.42 |
| IEMOCAP | 3 / 1.00 | kmeans_3 精确 | 8 / 0.44 |

## Acc 均值（3 种子）

| 数据集 | Random | KMeans-2 | KMeans-3 | KMeans-4 | KMeans-5 | GMM+BIC | ISODATA | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UCI-HAR | 0.868 | **0.880** | 0.869 | 0.878 | 0.865 | 0.873 | **0.880** | **0.880** |
| MHEALTH | 0.688 | 0.487 | 0.828 | **0.887** | 0.872 | 0.487 | **0.887** | **0.887** |
| PAMAP2 | 0.449 | 0.458 | 0.687 | 0.678 | 0.708 | 0.559 | **0.752** | 0.687 |
| IEMOCAP | 0.532 | 0.484 | 0.583 | 0.564 | **0.587** | 0.556 | 0.583 | 0.583 |

GMM+BIC 在 MHEALTH 上与 KMeans-2 同为 Q̂=2，训练覆盖率 0，Acc 低于 Random。PAMAP2 上 ISODATA 过分裂但 Acc 高于精确三模态的 Oracle / KMeans-3。IEMOCAP 上 KMeans-5 均值略高于 ISODATA，覆盖率只有 0.20。
