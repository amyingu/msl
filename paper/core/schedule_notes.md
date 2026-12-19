# D2D 调度实验复核

## 回放范围

主方法采用 ISODATA 的分组和轮转选人方案。固定每轮参与者、设备计算剖面、布局与衰落序列，比较执行策略对同一轮工作的影响。UCI-HAR、MHEALTH、PAMAP2 分别有 2、4、3 个组，每组 10 人。每组取 1 人（M1，10%）或 2 人（M2，20%），各运行 200 轮，取种子 101、202、303 的均值。设备速度和无线链路为仿真输入。搜索成本沿用当时的单核 CPU 计时。

- [schedule_runs.csv](evidence/schedule_runs.csv) 含 387 条逐种子汇总，其中 378 条可追溯到 `outputs/submission-v1/sensitivity/M{1,2}/<dataset>/<seed>/<scene>.csv` 和同名 JSON。另 9 条是本轮按原始物理环境、参与名单和计算剖面补算的 M2 默认环境 Slow-first。新回放与旧记录的计时环境不同，这 9 条的 `search_s` 留空。原始输入的 149 个 SHA-256 见 [schedule_inputs.csv](evidence/schedule_inputs.csv)。
- [schedule.tex](generated/schedule.tex) 取 `scene=default` 的设备与无线时长。每轮由 `modeled_s` 减去 `outputs/baseline-check-v1/profiles/measurements/server.json` 对应数据集和参与率的服务端常数，得到设备前向、上行、下行、反向、优化器和 D2D 传输组成的关键路径 `W_t`。补算的 9 条直接回放同一口径。每行报告三个种子各自累计 200 轮后求得的均值。主表中的搜索秒数和双向 D2D 流量（十进制 GB）单独报告。此时长排除启动、服务端计算、选人、搜索、标签协调、周期同步和测试。
- [schedule_summary.csv](evidence/schedule_summary.csv) 中 `saving_pct` 用 `100 × (1 − MSL 的平均累计 W / 对照的平均累计 W)` 计算。`saving_with_search_pct` 在比值两侧各计入相应策略的搜索耗时。[schedule.pdf](generated/schedule.pdf) 使用后者，固定 20% 参与率。正值表示 MSL 所需时间更短，接近零的柱形可能难以看清。上排与 Local 比较，下排与 CSFL-G 比较，纵轴范围不同。
- [schedule_uci.csv](evidence/schedule_uci.csv) 对接独立的 UCI-HAR 参与率训练，按相同种子和设备环境回放 M1、M2、M3 分别 2、4、6 人的前 60 轮，共 540 行。M1 和 M2 逐轮核对历史参与者、匹配、切点、时长和 D2D 字节，M3 使用相同事件模型计算。三档参与率均只报告设备与网络关键路径以及双向 D2D 流量。各策略的分类结果应查对应训练记录，不能从调度时长推断。

## 策略对应关系

| 表中策略 | CSV 标识 | 回放规则 |
|---|---|---|
| Local | `isodata` | 所有编码器在拥有者本机完成计算 |
| CSFL-R | `csfl_r` | 随机排列拥有者，从可达且前向先完成的空闲设备中随机选帮助者，再为该对选择最佳切点 |
| CSFL-G | `csfl_g` | 优先考虑早完成的帮助者，按双设备收益选择拥有者和切点 |
| Slow-first | `slow_first` | 优先考虑前向完成较晚的拥有者，按双设备收益选择帮助者和切点。这是原稿贪心顺序的近似，排序使用前向到达时刻，收益按现有双向事件模型计算 |
| Fixed cut | `fixed_cut` | 按整轮收益选对，每个拥有者只允许合法切点的下中位数 |
| MSL | `msl` | 双向整轮贪心，所有合法切点参与搜索，流量价格为零 |
| Exhaustive | `exhaustive` | 枚举所有可行配对、方向、切点及本机方案，每轮取最小 W，仅 M1 |

## 解释与限制

默认 20% 参与率下，计入搜索后，MSL 相对 Local 的降幅按上述数据集顺序为 31.75%、35.75%、39.22%，相对 CSFL-G 为 7.66%、1.27%、1.39%。各数据集仅改变一个参数，其余保持默认。最低设备频率从 0.3 GHz 提到 1 或 2 GHz，上限固定为 2 GHz。可达距离为 0、4 或 8 m，位置不移动。D2D 带宽为 0.54、1.08 或 2.16 GHz，默认值为 2.16 GHz。所有设备均为 2 GHz 时，计入搜索后 MSL 比 Local 分别慢 0.37%、4.59%、0.33%。在 MHEALTH 上，带宽降低到 0.54 GHz 时 MSL 比 CSFL-G 慢 3.04%。扩大可达范围会带来更多候选和更高的搜索开销。

## 重算

在具备原始实验目录的 MSL 仓库根目录运行。脚本只使用 CPU。已有 `schedule_uci.csv` 会先逐值核验，差异会终止运行。M2 补算也采用 `experiment/submission/sensitivity.py` 的选择与时延函数。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiment.submission_core.scheduling
```
