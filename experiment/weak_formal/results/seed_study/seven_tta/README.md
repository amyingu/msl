# 七种子首次达标时间

[全部精度曲线 PDF](accuracy_curves.pdf) · [全部达标时延表 PDF](target_latency.pdf)

[按数据集和计时方式查看时延（种子按行，方法按列）](by_dataset/README.md)

[逐目标时延总表](latency.md) · [总表 CSV](latency.csv) · [仅 MSL](latency_msl.md) · [MSL CSV](latency_msl.csv)
[分种子与合并统计总表](combined.md) · [CSV](combined.csv)
[按种子分别统计](by_seed/README.md) · [逐目标对照明细](by_seed/details.csv)
[协同训练表](training.md) · [端到端表](end-to-end.md) · [每个种子及汇总 CSV](summary.csv) · [与最快基线比较](comparison.csv)

固定划分下按 1、42、7、3407、101、202、303 的顺序，逐条扫描 0 至 200 轮首次实测准确率达到或超过目标的检查点。以模拟秒计，未按各自预算截断。一次命中不保证持续达标。均值、中位数和样本标准差仅含命中种子，缺失留空。原始时间取自对应种子的 checkpoints.csv，复算时逐项核对 targets.csv。

只在 MSL 和至少一种基线均达到 7/7 时，比较 MSL 与全部 7/7 基线中的最小平均时间。节时百分比以最快基线的平均时间为分母。36 个目标中 32 个可比，协同训练 24 个最快，端到端 19 个最快。PAMAP2 85%、90%，DSADS 85% 和 UCI-HAR 92% 的 MSL 命中数依次为 5、1、0、5。各阈值共享同一批轨迹，不能视为独立实验。变化来自训练和设备场景，不能推断跨划分显著性。

从仓库根目录在 dev 环境运行 `python -m experiment.weak_formal.seven_tta` 重建两张 Markdown 表和两个 CSV 文件。
