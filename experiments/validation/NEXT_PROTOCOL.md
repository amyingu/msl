# 下一分支主表协议（已冻结，禁止看完精度再改人）

本文件记录已同意、但**尚未改正式训练入口**的评估协议。当前分支只保存审计代码与结论；主表实验在新分支 `v6ex/paper-idea-verify` 上跑。

## 主实验（证明调度/发现思想）

每数据集 1 个跨人/跨 session 划分 × 训练种子 `{101, 202, 303}` × 主 B × 条件 `{random, correct/ours-isodata, oracle}`。

| 数据集 | 主划分 | 主 B |
|---|---|---|
| UCI-HAR | 官方 train/test；客户端切分种子 42（`repeat_01`） | 2 |
| MHEALTH | 训练 subject 1–7，测试 8–10 | 4 |
| PAMAP2 | 排除 109；训练 101–106；测试 107+108 | 3 |
| IEMOCAP | 训练 session 1–4，测试 session 5 | 3 |

200 轮、每轮 1 步、弱绑定、matched 融合、条件评估 RNG。PAMAP2 正式缓存仍为 200 点，直到另行切换 512。

mean±std 只在 3 个训练种子上计算，不与 LOSO 折混合。

## 附录稳健性

Random / Ours / Oracle，种子 101，主 B：PAMAP2 8-fold LOSO；IEMOCAP 5-fold session LOSO。

## 仓库中的重量级数值

`results-validation/` 被 `.gitignore` 的 `/results-*/` 排除。结论快照在 `experiments/validation/reports/`。完整曲线与 checkpoint 仍在本机 `results-validation/`。
