# 槽位拼接融合：Random vs Oracle

日期：2026-09-17。正式 `group_attention` 未改。审计融合为组号槽位均值池化后拼接，`Linear(B×128 → 128)`，不使用 Stage2 原型。

## 协议

PAMAP2：512 窗口主表 hold-out，B=3。MHEALTH：主表 hold-out 8–10，B=4。种子 `{101,202,303}`，200 轮，弱绑定，共同完整测试面板，条件评估 RNG。只比 Random / Oracle。

## Acc

| 数据集 | Random 均值 | Oracle 均值 | 三种子是否同向 |
|---|---:|---:|---|
| PAMAP2 | 0.456 | **0.657** | 是 |
| MHEALTH | 0.703 | **0.901** | 是 |

相对原 `group_attention`：PAMAP2 512 上 Oracle 从低于 Random（0.492 vs 0.522）转为明显高于 Random；MHEALTH 原 Oracle 0.836 vs Random 0.727，此处差距进一步拉大。

## 结论

在当前审计设定下，**槽位拼接让 Oracle 明显优于 Random**。生产融合尚未切换。下一步才是把该融合接到 Ours/其他聚类。
