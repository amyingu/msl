# 综合受限场景的重新调度和训练

[平均与逐种子精度曲线](results/constrained/accuracy_curves.pdf) · [首次达标时延与种子明细](results/constrained/target_latency.pdf) · [逐目标比较](results/constrained/comparison.csv) · [逐方法统计](results/constrained/summary.csv)

## PDF 页码

两份文件均先列协同训练，再列端到端时间，附 PDF 书签。曲线文件第 1–2 页为七种子均值，第 3–16 页为逐种子完整 200 轮，第 17–30 页为共同预算阶梯图，第 31–44 页为阶梯图纵轴放大，第 45–58 页为折线图，第 59–72 页为折线图纵轴放大。每个区段依次展示 1、42、7、3407、101、202、303，每个种子两页。共同预算取同一数据集、种子和计时方式下八种方法最早完成 200 轮的时间，尚未初始化的方法留空。连线只辅助查看趋势。

时延文件第 1–2 页为七种子汇总，第 3–26 页依次展示 PAMAP2、DSADS、CREMA-D、UCI-HAR、KU-HAR、MHEALTH，每数据集四页。每个目标以种子为行、方法为列。首次达标取完整 200 轮内的实际评估记录，不按预算截断，也不从连线插值。

## 问题与设置

上一版[固定轨迹回放](RESOURCE_REPLAY.md)回答了同一批任务在受限环境下会花多长时间。本实验允许 MSL 根据新环境重新选择客户端，并允许 MSL 和 CSFL-G 重新选择卸载方案。六个数据集均使用 fold 0，种子为 1、42、7、3407、101、202、303。保留已冻结的数据、预训练编码器、设备位置、发射功率、信道衰落和分组。200 轮逐轮评估，原来每 10 轮同步的方法继续每 10 轮同步。测试精度不决定停止时刻。

本场景分别将每台设备的可用计算吞吐量、上下行总带宽、D2D 带宽设为原值的 20%。模型中的有效计算频率为 60–400 MHz，上下行各 80 MHz，D2D 为 432 MHz。无线传输按新带宽重算噪声和链路速率，保留服务端标定。客户端时延、通信和端到端启动代价沿用原有物理模型，未用统一常数放大时间。

**解释范围。** 20% 是在上轮试验中已经考察过的压力测试条件。该条件并非独立留出的验证环境，也不能将其直接解释为某款真实硬件。建议同时报告原配置以及算力、带宽分别下降时的结果，避免只呈现对 MSL 有利的场景。

- 用户提供的 [Client Scheduling and Resource Management for Efficient Training in Heterogeneous IoT-Edge Federated Learning](https://doi.org/10.1109/TCAD.2021.3110743) 使用 0.3–2.0 GHz 客户端范围，与本项目原配置相同。该文采用的资源块带宽和工作负载不同，不能用来证明当前网络参数。
- [ST 的 STM32H743/753 技术资料](https://www.st.com/en/microcontrollers-microprocessors/stm32h743-753.html)给出的最高频率为 480 MHz，片上 SRAM 为 1 MB。时钟频率量级接近，仍不足以证明当前模型、批次和优化器可在该微控制器上训练。这里假设计算架构不变而可用份额降低。
- [MathWorks 的 802.11ad 频谱示例](https://www.mathworks.com/help/releases/r2023b/pdf_doc/wlan/wlan_ug.pdf#page=712)描述了 60 GHz 信道安排。受限模型中的 432 MHz 是仿真可用带宽，未声称为标准的完整 802.11ad 信道。

## 训练、复用和时钟核查

1. 为每个数据集和种子重新计算完整的 10 轮客户端组合，使用名义衰落确定顺序，再按各轮信道状态决定卸载。原实验和新实验都把全周期规划的 CPU 时间计入第 1 轮。回放时用归档中的决策耗时，本次重新测量 MSL 规划、选择与搜索耗时，因主机负载可有波动。
2. 对照原逐轮客户端列表，16 组发生变化，在 GPU 上从原初始化重新训练。另 26 组保持原序列，逐轮核对训练事件。其余 7 种方法的参与者选择不依赖本场景的参数，沿用 294 条原训练轨迹。当前弱配对协议中，D2D 只改变物理时延，未在 GPU 上执行跨设备传输或改变梯度计算。检查点数量不能视作相互独立的实验次数。
3. CSFL-G 的 743 轮卸载发生变化。以综合受限回放为起点加入新旧计划的设备和网络耗时差，更新搜索耗时。KU-HAR 原 101、202、303 的平衡对照只有选人和搜索合计开销，保留合计值。对其他基线使用同一受限场景的逐轮回放。模拟秒均不包含测试、离线数据准备和实际 GPU 运行耗时。
4. 协同时间从初始化完成起算，端到端时间另计发现、必要预训练和初始化传输。曲线按物理时间取每个种子的最近一次测试值，仅在该方法七个种子都有观测的区间求均值。横轴用平移后的对数刻度，刻度数字保留实际模拟秒。
5. 先在各自 0–200 轮的轨迹上取第一次达标时间，再对达标种子求均值和样本标准差。排名只考虑 7/7 达标的方法，并要求 MSL 与至少一个基线同时具备资格。多个目标共享轨迹，胜出次数仅作描述。

## 证据与复现

[训练来源与校验值](results/constrained/sources.csv)中 retrained=1 表示本次重训，其他行来自原七种子档案。[逐轮调度与开销](results/constrained/schedules.csv)包含选人、卸载、服务器、同步及 CSFL-G 代价修正。[全部检查点](results/constrained/checkpoints.csv)中的 accuracy 为百分数，两列 F1 为 0 到 1 之间的值。

在仓库根目录使用 dev 环境。需要[上轮回放](RESOURCE_REPLAY.md)的本地物理档案和 outputs/resource-replay-v1，并保留 outputs/dense-clocks 和 outputs/seed-study-v1。绘图使用 Matplotlib、Ghostscript 及系统 Python 的 ReportLab。以下命令按顺序执行。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m experiment.weak_formal.constrained prepare
python -m experiment.weak_formal.constrained train
python -m experiment.weak_formal.constrained_report
```

prepare 会重测规划与搜索时间。train 逐组检查可用显存，单进程上限 8000 MiB。已有完成标记时检查曲线摘要及实际选人序列。若只需恢复中断训练，直接从 train 继续。若要彻底重跑，先另存 outputs/constrained-v1。重新生成时不能把新测 CPU 开销理解成位级可复现的常数。

## 本次结果

[原配置、固定回放和重新调度对照表](results/constrained/README.md)中的 32 个共同目标上，MSL 协同训练领先次数依次为 24、30、29，端到端为 19、28、27。协同训练中，PAMAP2、DSADS、UCI-HAR 仍在全部可比较目标上领先。CREMA-D 在 75% 处慢于 MU-SplitFed 约 1.71%。总胜场的净增主要来自 MHEALTH，其协同胜场从 0/6 升至 5/6。不能将跨环境的变化全部归因于重新选人，固定回放已经显示出资源设定的影响。

|数据集|重训种子|原第 200 轮平均准确率|受限场景第 200 轮平均准确率|
|---|---|---:|---:|
|PAMAP2|1、42、202、303|87.468%|87.394%|
|DSADS|101、3407|82.406%|82.462%|
|CREMA-D|101|74.968%|74.958%|
|UCI-HAR|1、3407|91.008%|90.848%|
|KU-HAR|42、303|47.684%|48.125%|
|MHEALTH|7、42、101、202、3407|93.248%|93.266%|

准确率按全部七个种子等权平均。MHEALTH 的七个种子都曾达到 95%，第 200 轮均值为 93.266%，首次达到目标不代表后续能保持。以上为单次配置实验，CPU 规划时间有波动，尚未检验优势在不同设备实测条件下的统计显著性。
