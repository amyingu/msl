# 八种方法重训与论文结果复算

[六数据集实验操作手册](RUNBOOK.md)覆盖完整重训、时间预算、评估间隔、换种子、读取 CSV、绘图和制表。

按模拟时间停止、输出等长曲线和多阈值达标表见[时间预算实验](BUDGET.md)。

本机仓库根目录为 `/home/gming/workspace/research/msl`，分支为 `paper/weak-paired-msl`。以下命令使用 Bash。下文第 1、2 节复现早期三个数据集的 72 次固定划分实验。最新六数据集的 144 次逐轮实验见上方操作手册。 多折版和只核验论文表格的命令分别见第 3、4 节。

## 1. 环境、输入和冒烟测试

```bash
cd /home/gming/workspace/research/msl
source /home/gming/miniconda3/etc/profile.d/conda.sh
conda activate dev
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/outputs/my-mpl-cache"
export MSL_CLUSTER_TRAIN=outputs/weak-cluster-gpu
set -o pipefail
git log -1 --oneline
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
python -m experiment.weak_formal.retrain --check
python -u -m experiment.weak_formal.retrain --device cuda --smoke --out outputs/my-eight
```

预检应显示 72 次。冒烟测试在三个数据集上对八种方法分别用 101 跑两轮，共 24 次，写入 `outputs/my-eight/smoke`，不生成正式表格。单进程串行训练，每次开始前要求空闲显存至少 10500 MiB，PyTorch 分配器上限 8000 MiB。显存不足时等待其他任务结束后重试，或将训练参数换为 `--device cpu` 并使用新目录。CPU 和 GPU 数值可能不同。不要使用 `python -O`，否则部分核验会失效。

## 2. 固定划分重训 72 次

```bash
run=outputs/my-eight
mkdir -p "$run"
python -u -m experiment.weak_formal.retrain --device cuda --out "$run" 2>&1 | tee -a "$run/fixed.log"
```

需要后台运行时，用下面的命令替代上一段。不要并发向同一目录写入。

```bash
run=outputs/my-eight
mkdir -p "$run"
nohup python -u -m experiment.weak_formal.retrain --device cuda --out "$run" > "$run/fixed-background.log" 2>&1 &
echo $! > "$run/fixed.pid"
tail -f "$run/fixed-background.log"
```

按 Ctrl+C 可退出 tail，后台训练继续。断线重连后先重新设置第 1 节环境。可用以下命令查看进度。

```bash
run=outputs/my-eight
find "$run/fixed_eight" -name complete.json | wc -l
ls -lh "$run/fixed_eight"/fixed_eight*
```

中断后确认旧进程已结束，再用原命令、原设备和原目录续跑。已完成的运行按曲线 SHA-256 核验后跳过，未完成的一次从第 1 轮重新训练。**要全新重跑或改变代码、数据、设备时，换一个空的 --out 目录**，例如 `outputs/my-eight-v2`。无需删除已有数据。完成日志应包含 `Completed 72 runs`。

## 3. 多折重训 240 次

```bash
run=outputs/my-eight
mkdir -p "$run"
python -m experiment.weak_formal.retrain --all-folds --check
python -u -m experiment.weak_formal.retrain --all-folds --device cuda --out "$run" 2>&1 | tee -a "$run/all-folds.log"
```

输出目录为 `$run/decay_eight`，与固定版独立。包含第 0 号划分，会再次训练该划分。若只复现固定划分，不需要此步骤。

## 4. 直接复算原论文归档，无 GPU 训练

执行第 1 节的环境设置，跳过 GPU 检查和冒烟测试。以下命令回放已保存的训练曲线和计时记录，不读取第 2、3 节的新训练结果。新训练结束时自动生成自己的图表。

```bash
python -m experiment.weak_formal.decay_eight --fixed --out outputs/my-replay
python -m experiment.weak_formal.decay_eight --out outputs/my-replay
for file in outputs/my-replay/*_eight_*.csv outputs/my-replay/*_eight.tex; do
    cmp "$file" "experiment/weak_formal/results/${file##*/}" || break
done
```

使用未变动的原始归档时，cmp 无输出表示相应文件逐字节一致。PDF 生成时间等元数据可不同。省略上述复算命令的 --out 会写回仓库 results 目录。复算另依赖 outputs/weak-updates 下的原始 decay 记录和各数据集 calibration 文件。

## 5. 实验口径和输出

- [固定划分](FIXED_EIGHT.md) 使用第 0 号划分。PAMAP2 沿用原划分，DSADS 留出受试者 1、2，CREMA-D 留出固定的 19 名演员。[多折版](DECAY_EIGHT.md) 分别用 1、4、5 个划分。每划分都用 101、202、303，批量 64，200 轮，含初始模型共 21 个评估点。
- 八种方法为 RandomSL、UpdateCluster-SL、StatCluster-SL、FedAvg-LF、COOL-inspired、MU-SplitFed、CSFL-G 和 [MSL](DECAY.md)。内部 cycle 表示 MSL。前 20 轮每轮五次服务器更新，之后每轮一次，服务器学习率余弦衰减至 10%。CSFL-G 使用原轮询分类器。与原分组完全等价的聚类基线也用此分类器，每种方法独立启动训练。
- 重训重新计算各轮准确率和 Macro-F1，使用论文冻结的各方法模拟时间轴、设备场景、D2D 开销和逐次截止时间。这里不重新标定硬件，不以本机训练耗时替换模拟秒数。新结果与归档可能有浮点或硬件差异。
- 每次运行保存在 `<输出目录>/<fixed_eight 或 decay_eight>/<数据集>/<划分>/<方法>/<种子>/`。curve.csv 为 0 至 1 的指标，complete.json 记录摘要，MSL 另存 events.csv。
- 同级汇总文件以 fixed_eight 或 decay_eight 开头。PDF、PNG 为时间曲线，tex 为论文主表，_summary.csv 为均值和样本标准差，_runs.csv 为逐次结果，_paired.csv 为双方都达标时的配对节时。汇总精度单位为百分数。主目标依次为 80%、80%、70%，另报上下 5 个百分点。首次达标均值只含达标记录，需同时报告命中数。

## 6. 本地依赖与迁移

以上重训从已准备好的数据、预训练编码器、分组和调度名单开始。**只克隆 Git 无法完成训练**。本机保留了这些输入。迁移机器时应保留以下相对路径及其依赖文件，权重和数据应来自可信来源。

|路径|用途|
|---|---|
|outputs/pilot-m1-09z8l21q/preparation/pamap2/|PAMAP2 数据、分区、编码器和分组|
|outputs/har-v1/dsads/fold_*/preparation/dsads/|DSADS 同上|
|outputs/crema-v1/cremad/fold_*/preparation/cremad/|CREMA-D 同上，含提取后的音视频特征|
|outputs/weak-fast/数据集/划分/discovery.csv|MSL 分组|
|outputs/order-cycle-v1/数据集/fold_*/seed_*/cycle/|plan.json 与 rounds.csv，固定全周期名单|
|experiment/weak_formal/results/|Git 中的表征、输入摘要、模拟时间与预算|

重训固定版只需第 0 号划分的本地输入。多折版需要全部划分。预检会检查训练分区和预训练权重摘要、名单与模拟时间。若重新制作原始数据或上游模型，需同步重建对应的摘要、分组、名单和时间轴，不能混用旧归档。上游独立流程参见 [PAMAP2](../submission/README.md)、[DSADS](../har/README.md)、[CREMA-D](../crema/README.md)、[全周期调度](../order/CYCLE.md)、[聚类基线](CLUSTER_SL.md)及[共享初始化](FAST.md)。
