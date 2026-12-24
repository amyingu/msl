# 六数据集实验操作手册

从仓库根目录运行。当前论文的逐轮结果见 [DENSE_CLOCKS.md](DENSE_CLOCKS.md)，首次完整归档为 `a922181`。要读已有数据或重新出图，直接看[第 4 节](#4-读数据绘图制表)。要改参数，先选入口。

|目的|入口|范围|
|---|---|---|
|复现完整 GPU 实验|第 1 节 dense_train + dense_report|六数据集、八方法、三个种子，每轮评估，一次训练生成两种计时|
|自选时间、目标、评估频率|第 2 节 retrain --budget|可选数据集和计时口径，每个固定划分数据集跑 24 次|
|换随机种子|第 3 节|区分已有场景、新训练随机性、新设备场景|
|重算历史每 10 轮结果|[CLOCKS.md](CLOCKS.md) 的 retrain --replay|读取旧归档，不读取新的逐轮 GPU 输出|

## 1. 重跑完整实验

先进入已装依赖的环境。离线读表不需要 GPU。重新训练还需要[本地输入](REPRODUCE.md#6-本地依赖与迁移)和[补充数据集](EXTRA.md)，包括预训练权重、设备标定、分组、固定名单及逐轮时延。

```bash
cd /home/gming/workspace/research/msl
source /home/gming/miniconda3/etc/profile.d/conda.sh
conda activate dev
export CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/outputs/my-mpl-cache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MSL_CLUSTER_TRAIN=outputs/weak-cluster-gpu
set -o pipefail
python -m experiment.weak_formal.retrain --help
python -m experiment.weak_formal.dense_train --help
```

先检查固定划分的 144 条输入轨迹，再按种子串行训练，降低显存压力。单个种子覆盖 6 × 8 = 48 次。每次 200 轮含第 0 轮共 201 个点。显存预检阈值 10500 MiB，单进程分配器上限 8000 MiB。

```bash
nvidia-smi
python -m experiment.weak_formal.retrain --check --budget auto --eval-every 1 \
  --datasets pamap2 dsads cremad uci_har kuhar mhealth
mkdir -p outputs/dense-clocks
for seed in 101 202 303; do
  python -u -m experiment.weak_formal.dense_train --seed "$seed" \
    2>&1 | tee -a "outputs/dense-clocks/$seed.log" || break
done
find outputs/dense-clocks -name complete.json | wc -l
```

确认三份日志均正常结束、共有 144 份完成标记后，运行以下命令。它会更新仓库中的正式结果文件，含两个时钟的曲线和表格。想保留旧版本时先用 Git 保存已有结果或在独立工作副本执行。

```bash
python -m experiment.weak_formal.dense_report --collect
wc -l experiment/weak_formal/results/dense_clocks/checkpoints.csv
```

含表头应为 28,945 行。检查 validation.csv 的 matched 和 max_delta_pp，与旧版同轮精度逐次核对。换硬件时可能有数值差异。

**续跑和全新重训**　dense_train 固定写到 `outputs/dense-clocks/<dataset>/0/<method>/<seed>/`。同命令重跑会验证并复用已完成的 curve.csv，中断的单次训练从头开始。本机已有正式缓存。需要完全重训时，先确认没有进程正在写入，在运行上面训练循环之前将旧目录整体改名备份，例如：

```bash
mv -T --no-clobber outputs/dense-clocks "outputs/dense-clocks.backup-$(date +%Y%m%d-%H%M%S)"
```

只在原目录存在并确实要全新重训时执行。重新运行 mkdir 和训练循环。改动模型、输入、种子语义或设备时不要混用旧缓存。

## 2. 按预算跑实验

例一，CREMA-D 只计算协同训练的 90 秒，每轮评估。先在末尾加 `--check` 可以只预检。输出根目录为 `outputs/my-crema/budget_train_fixed_training_eval1/`。

```bash
python -u -m experiment.weak_formal.retrain --device cuda --datasets cremad \
  --clock training --budget 90 --eval-every 1 \
  --targets cremad=50,60,65,70,72,75 --out outputs/my-crema
```

例二，三个数据集按端到端模拟秒分别停止，每 5 轮评估。未指定的目标沿用各数据集默认值。

```bash
python -u -m experiment.weak_formal.retrain --device cuda \
  --datasets pamap2 dsads cremad --clock end-to-end \
  --budget pamap2=4400,dsads=650,cremad=120 --eval-every 5 \
  --targets pamap2=75,80,85,90 --targets dsads=75,80,85 --out outputs/my-e2e
```

|参数|取值与影响|
|---|---|
|`--budget`|单一秒数、覆盖全部所选数据集的逗号分隔映射，或 auto。auto 分数据集和时钟取最早完成第 200 轮的时间。手动值需大于最晚初始化时刻，training 只需大于 0。真实训练可超过 200 轮，归档复算不能外推。|
|`--clock`|training 从每条轨迹第 0 轮开始。end-to-end 为预算入口默认值，含必要启动成本。legacy 复现旧版全员预训练成本。测试开销不计入模拟秒。|
|`--eval-every N`|正整数，retrain 默认 10，推荐正式实验用 1。分割学习原有每 10 轮同步规则不变。预算允许 17 轮时，间隔 1、5、10 的末次评估分别在 17、15、10 轮。固定 200 轮模式另保留末轮。|
|`--targets`|每个数据集指定一次，单位为百分数，70 表示 70%。首次达到或超过目标只做记录，不提前停止。默认值见 [budget.py](budget.py) 的 DEFAULTS。|
|`--datasets`、`--all-folds`|默认 pamap2 dsads cremad，可再选 uci_har kuhar mhealth。多折只支持原三个数据集。|
|`--aggregate-eval`|对支持组内聚合的方法临时平均副本，原模型不变。默认固定代表。只在非同步评估点才可能看出差异。|
|`--out`|复用同参数目录可续跑。改预算、目标或代码时换新目录。目录依次附加 fixed 或 all、时钟（旧版除外）、非默认间隔和可选 aggregate。|
|`--replay`|从旧的每十轮归档复算，不能与自定义间隔或临时聚合联用。仅重画最新结果用 dense_report。|

`--datasets` 和 `--clock` 要配合预算或回放。直接运行 retrain 不加预算默认是较早的三数据集固定轮数方案。dense_train 没有这些预算参数。只要改变截止点或阈值且已有逐轮记录覆盖所需时间，可按第 4 节从 CSV 重新统计。

## 3. 选择与更换随机种子

新种子 1、42、7、3407 已有[独立完整实验入口和报告](SEED_STUDY.md)。本节的种子限制仅针对原有 dense_train 和 retrain。

**已有场景**　以下命令查看协议和重跑单个场景。例如将 202 换成 101 或 303。既有缓存规则同第 1 节。预算入口 retrain 自动运行整套种子，没有单独的 --seed 参数。

```bash
python -c 'from msl.protocol import SEEDS; print(SEEDS)'
python -u -m experiment.weak_formal.dense_train --seed 202
```

**只改变训练随机性**　如果要先看模型对随机初始化、Dropout 和批次采样是否敏感，可固定 CREMA-D 第 0 折、预训练权重、分组和场景 101 的 MSL 调度名单，只更换下游训练种子。下面的独立示例使用 CPU 和两轮做快速验证。正式比较可将 rounds 改为 200，device 改为 cuda，并使用新输出目录。该示例调用底层训练函数，只比较轮次精度，不会生成新设备环境或八方法时间报告。

```bash
python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
from experiment.weak_formal import budget
from experiment.weak_formal.retrain import activate, paths, Policy, NUM_CLASSES, train_formal

d, rounds, device = "cremad", 2, "cpu"
activate(d, 0)
_, plans = budget.training_inputs(budget.archived([d], False))
plan = plans[d, "0", "101"][:rounds]
root = Path(mkdtemp(prefix="seed-check-", dir="outputs"))
for seed in (404, 505, 606):
    path = train_formal(d, "isodata", seed, paths(d, 0)[1], root, device,
                        rounds=rounds, eval_every=1, sync_every=10,
                        selection_plan=plan, update_policy=Policy("decay", NUM_CLASSES[d]))
    print(seed, path)
PY
```

**完整换场景**　当前正式入口只支持 101、202、303。直接传 `dense_train --seed 404` 会被拒绝。完整新种子实验需要额外准备以下输入，不能复制旧时延改种子名。

1. 独立保存原归档。若只测随机性，保持固定划分、预训练和测试样本不变。设备与调度种子和数据分区种子分开管理。
2. 在 [msl/config.py](../../msl/config.py) 同步更换 _SCHEDULING 和 _D2D 的 seeds。核对 [msl/protocol.py](../../msl/protocol.py) 导出的 SEEDS，以及 [decay_eight.py](decay_eight.py) 等脚本中写死的种子清单和三种子断言。
3. 按[上游依赖](REPRODUCE.md#6-本地依赖与迁移)与[补充数据集](EXTRA.md)重建对应种子的设备场景、分组、调度、各方法时延、更新日志和每十轮对照记录。重点核对 [round_clock.py](round_clock.py) 的输入、results/extra_curves.csv 和每个 seed 目录。旧的校验快照不适用于新场景。
4. 完成上游准备后，按 [CLOCKS.md](CLOCKS.md) 运行 `python -m experiment.weak_formal.clocks` 重建预训练时间快照（该脚本还读取原三数据集的多折轨迹）。通过第 1 节的六数据集预检后，用新清单重跑全部方法和报告。跨方案比较应配对相同的种子和划分。

## 4. 读数据、绘图、制表

正式归档根目录为 `experiment/weak_formal/results/dense_clocks/`。如需重建正式报告，在项目环境中执行 `python -m experiment.weak_formal.dense_report`，省略 --collect 就只读归档，不加载本机 GPU 训练输出。此命令会重写图表与统计文件。以下自定义示例只写 outputs，不改正式结果。

|文件或相对路径|数据含义|
|---|---|
|checkpoints.csv|六个数据集所有逐轮记录。键为 dataset、method、fold、seed、round。seconds 是端到端模拟秒。accuracy 已为百分数，macro_f1 和 weighted_f1 为 0 到 1。|
|startup.csv|start_s 是修正后的启动成本，original_s 是旧版本。协同时间为每行 seconds 减去同一轨迹第 0 轮的 seconds。|
|training/ 或 end-to-end/ 下的 method_grid.csv|各方法按自身全部种子就绪时间起绘，accuracy 已是跨种子均值。grid.csv 只取所有方法共同就绪的区间。|
|两目录下的 runs.csv、summary.csv|预算内末次测量和方法均值。sd 是种子间样本标准差，mean_round 是平均完成轮数。|
|两目录下的 targets.csv、tta.csv、tta_wide.tex|预算内首次达标明细、命中数与均值中位数、可供 LaTeX 引入的表格。|
|paired_200_runs.csv、paired_200.csv、ranks.csv|完整 200 轮的逐次达标、两时钟均值和排名。与受预算截断的 tta.csv 分开使用。|
|final200.csv|统一第 200 轮结果，不是最佳精度，也不是同一预算结果。|

绘图数据中的方法名为内部标识，`cycle` 对应 MSL，`mu_splitfed` 对应 MU-SplitFed。summary.csv 和 tta.csv 使用显示名。映射见 [decay_eight.py](decay_eight.py) 的 LABELS。单独运行第 2 节时，method_grid.csv、summary.csv 和 tta.csv 直接位于本次预算输出根目录，逐轮 checkpoints.csv 位于其下的 `<dataset>/<fold>/<method>/<seed>/`。底层 curve.csv 的 accuracy 仍为 0 到 1。

### 4.1 画某个数据集的时间精度曲线并导出论文表格

下面使用 CREMA-D、协同训练、70% 目标。切换端到端时将 clock 改成 end-to-end。第 2 节自定义结果可以直接将 folder 指向其预算输出根目录，goal 要选该次配置已有的阈值。方法均值由每个种子截至该时刻最近一次评估得到。阶梯图不会把连线中间的精度当成实测值。

```bash
python - <<'PY'
from pathlib import Path
from experiment.weak_formal.budget import LABELS, METHODS, read_csv, write_csv, style, plt

dataset, clock, goal = "cremad", "training", 70
folder = Path("experiment/weak_formal/results/dense_clocks") / clock
out = Path("outputs/my-figures") / clock
out.mkdir(parents=True, exist_ok=True)
grid = read_csv(folder / "method_grid.csv")
summary = {r["method"]: r for r in read_csv(folder / "summary.csv")
           if r["dataset"] == dataset}
tta = {r["method"]: r for r in read_csv(folder / "tta.csv")
       if r["dataset"] == dataset and float(r["target"]) == goal}
fig, ax = plt.subplots(figsize=(9, 5))
table = []
for m in METHODS:
    name = LABELS[m]
    points = sorted((float(r["seconds"]), float(r["accuracy"])) for r in grid
                    if r["dataset"] == dataset and r["method"] == m)
    x, y = zip(*points)
    ax.step(x, y, where="post", markevery=[-1], **style(m))
    s, t = summary[name], tta[name]
    assert abs(y[-1] - float(s["accuracy"])) < 1e-8
    table.append(dict(method=name, budget_s=s["budget_s"], accuracy_pct=s["accuracy"],
                      sd_pp=s["sd"], target_pct=goal, hits=t["hits"], n=t["n"],
                      mean_hit_s=t["mean_s"]))
ax.set(xlabel=f"Simulated time (s), {clock}", ylabel="Mean test accuracy (%)",
       title=dataset, ylim=(0, 100))
# 可选局部放大，按数据集和时钟设置，例如 ax.set(xlim=(0, 30), ylim=(60, 78))
ax.grid(alpha=.2)
ax.legend(fontsize=8, ncol=2)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(out / f"{dataset}.{ext}", dpi=180)
plt.close(fig)
write_csv(out / f"{dataset}-{goal}.csv", table)
print(out, len(table), "methods")
PY
```

CSV 可以直接用 Excel 打开。写论文时也可直接用 `\input{experiment/weak_formal/results/dense_clocks/training/tta_wide.tex}` 导入全部预设目标的表格，路径相对编译工作目录。空白的 mean_hit_s 表示无人达标，不能填 0。达标均值应与 hits/n 一起报告。

### 4.2 从原始记录自定时间和精度目标

下例完全从逐轮记录复算 CREMA-D、MSL 的 90 秒预算精度和首次达到 70% 的时间。更换 dataset、method、limit、goal 即可复用。必须先逐种子找首次命中，再求均值。直接读取平均曲线的首次交点会得到不同结果。

```bash
python - <<'PY'
import csv
from collections import defaultdict
from statistics import mean, stdev

dataset, method, limit, goal = "cremad", "cycle", 90, 70
trajectories = defaultdict(list)
with open("experiment/weak_formal/results/dense_clocks/checkpoints.csv", newline="") as f:
    for r in csv.DictReader(f):
        if (r["dataset"], r["method"]) == (dataset, method):
            trajectories[r["fold"], r["seed"]].append(
                (int(r["round"]), float(r["seconds"]), float(r["accuracy"])))
assert len(trajectories) == 3
for clock in ("training", "end-to-end"):
    final, hits = [], []
    for key, rows in trajectories.items():
        rows.sort()
        assert [i for i, _, _ in rows] == list(range(201))
        shift = rows[0][1] if clock == "training" else 0
        if not rows[0][1] - shift <= limit <= rows[-1][1] - shift:
            raise ValueError(f"{key} 的可用时间不覆盖预算，需修改预算或重训")
        points = [(t-shift, a) for _, t, a in rows if t-shift <= limit]
        final.append(points[-1][1])
        first = next((t for t, a in points if a >= goal), None)
        if first is not None:
            hits.append(first)
    print(clock, f"{mean(final):.2f} ± {stdev(final):.2f}%",
          f"{len(hits)}/{len(final)}", f"{mean(hits):.2f} s" if hits else "未达标")
PY
```

本次归档应得到 training 75.18% 和 end-to-end 74.77%，两者均为 3/3 达标。首次达标均值分别为 5.95 和 52.70 模拟秒。局部放大只改变显示范围，表格仍使用全部预算内测量。
