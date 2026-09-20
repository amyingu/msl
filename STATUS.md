# 仓库状态（2026-09-20）

当前活代码是 `src/msl/` + `scripts/` + `tests/` + `configs/`。论文协议见 `paper/paper.md`、`paper/D2D-2.md`。

## 用这些

| 路径 | 用途 |
|---|---|
| `src/msl/` | 正式实现（发现、调度、8 槽融合、HDC、LB、D2D 时钟） |
| `scripts/run_experiment.py` | 神经主表：划分 / 发现 / 训练 / 汇总 |
| `scripts/run_hdc.py` | Model-Lightweight：按模态适配的冻结 HDC，结果在 `outputs/.../hdc/` |
| `scripts/run_lb.py` | Load-Balancing：交织标签、\(n_k\) 前缀，结果在 `outputs/.../load_balance/` |
| `configs/d2d.json` | 正式系统配置 `d2d-frozen-1.0` |
| `outputs/REPORT.md` | 神经 Loop A 主表 |
| `outputs/HDC_REPORT.md` | 正式 HDC Acc/F1（`static_hdc_holdout_v1`） |
| `outputs/LB_REPORT.md` | 正式 LB Acc/F1 |
| `outputs/d2d/time_plots/frozen/` | frozen 时钟下的 Gantt / F1–time |
| `local/datasets/` | 唯一数据入口 |

HDC 客户端：sensor / MFCC / embedding 描述 + 训练组内选 mode；**不要**再用全时间 XOR。IEMOCAP `batch_size=32`，HAR 为 64。LB 标签交织只在 LB binder。

## 不要当论文数字

| 路径 | 原因 |
|---|---|
| `outputs/d2d/runs/latency/` | 解析 compute-makespan 旧脚本输出；链路与 frozen 协议未对齐，禁止直接贴表 |
| `outputs/d2d/simulation/` 与 `outputs/d2d/time_plots/moderate/` | `d2d-2.0` / placeholder 链路，已被 `d2d-frozen-1.0` 取代 |
| `hdc_mmhd/` | 已删除。未按模态适配的时间 XOR，Acc 接近或低于 Random |
| `oldCode/` | 旧流水线（`MSL`、`results/`、group-attention），只作对照 |
| `local/old-results/` | 历史训练/HDC/审计；不参与当前复现 |
| `paper/msl.md` 中算术 D2D 表 | 已撤回 |

物理测试床 MAPE、Ours-D2D 与 No-D2D 的逐步数值等价，仍未关闭。

## 归档（保留、不跑）

- `oldCode/` — 见其中 `README_ARCHIVE.md`
- `local/old-results/` — 见其中 `README.md`
- `local/retention/` — 缓存保留清单；条目日期 2026-09-18，**以本文件为准**
