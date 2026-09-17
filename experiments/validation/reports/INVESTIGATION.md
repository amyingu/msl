# 神经SL框架排查记录

## 目标与边界

验证当前神经编码器→服务器调度/融合→反向传播→切分梯度下发→客户端更新的架构，在四数据集上是否同时改善分类与收敛效率。不能将未验证的研究假设当作既定事实。真实模态簇是机制对照，实际方法仍须使用预测簇；测试集不用于挑选分组、checkpoint或调参。

代码统一在 `experiments/validation/`，审计测试在 `tests/validation/`，所有新结果在 `results-validation/`。不修改HDC、D2D或覆盖原方法结果。

## 已获得证据

1. 调度独立探针：`scheduling-only-v1/CONCLUSION.md`。PAMAP2 fold_08/B3/seed101，正确簇提高覆盖率，但最终Acc低于随机；不存在预设50%目标的达标记录。
2. 完整框架首轮：`full-framework-v2/`。16个冻结配置：四数据集各一个划分、四条件、200轮、10个共同测试面板。PAMAP2四条件已完成，correct=0.3929、wrong=0.4294、random=0.4369、isodata=0.4122。随机条件与v1得到完全相同的Acc/F1；恢复原型融合并未在这个fold恢复正确簇优势。其他数据集仍运行，实时状态以日志和完成文件为准。
3. SL数学链路：独立测试在相同batch、初态、优化器与梯度裁剪下比较显式切分反传和不切分端到端反传，客户端与服务器更新一致。PAMAP2正确簇200步的所有切分梯度有限且非零，范数范围约0.00340～0.02312，每次更新名单与调度客户端一致。
4. 评估面板差异：PAMAP2正确簇最终10个面板的Acc范围0.2589～0.5618，说明单面板结果不足以稳定代表整个客户端群体。面板间变动不能当作独立训练种子的统计不确定性。
5. 小预算机制：每簇只有一个token时，组内softmax恒为1，组内注意力评分参数梯度为0；独立测试验证了这一点。此时实际比较的是覆盖、原型条件化与跨组汇聚，不是组内融合学习。
6. 评估状态初查：PAMAP2真实神经结构的合成训练batch，在独立CPU进程中插入第5/10步评估与不插入评估，15步loss及最终参数完全一致。原GPU实验与新实验前5步loss完全相同，第5步原评估后出现差异；CUDA原因尚未确定，需要进一步隔离，不能先归因于聚类。

## 待完成

- 等待完整四数据集16配置矩阵完成；核对初始化、面板、梯度、客户端更新和时间到共同精度目标。
- GPU空闲后运行 `evaluation_state_probe.py --device cuda`，分别不带/带 `--interleave`，比较两次独立进程的loss和状态；不要与计时训练并行。
- 检查客户端独立预训练产生的表示坐标是否一致，以及共享服务器投影是否足以适配不同客户端；这是待检验假设，不是已证实原因。
- 根据机制证据再选择下一步训练/内部验证实验；若要改变算法设计，明确说明变化而不把它伪装成修bug。
- 冻结方案后扩展所有fold/repeat及多个种子，报告Acc/F1、共同目标达标轮数与计算时间；未达标保留为空，不按测试结果降低门槛。

## 时间解释

当前是单GPU顺序模拟的训练计算时间，不含真实网络/梯度传输等待，不是D2D实测。CPU诊断曾在GPU矩阵期间运行，微小计时差异不能作为显著加速证据；正式性能验证需独占资源、多次重复。固定B和神经结构不自动减少每轮计算量，快必须体现为可靠的达标步数/时间改善。

当前目标未完成，未证实四数据集均“又快又好”。

## 后续训练数据诊断

PAMAP2 fold_08的固定前三客户端/模态：acc本地ridge平均0.875、同模态池化0.872、跨客户端直接迁移0.083；gyro分别0.719/0.712/0.081；mag分别0.811/0.799/0.134。说明不同客户端读出映射不通用，但小规模池化训练可以恢复，不能据此将表示未对齐定为唯一瓶颈。完整结果在 `representation-v1/pamap2/fold_08.json`。注意这个内部留出只针对ridge分类头，Stage2编码器早已使用这些外层训练样本预训练，不能把该数值作为编码器泛化成绩。

完整框架PAMAP2四条件最后20步平均训练loss：correct=1.674、wrong=1.869、random=2.002、isodata=1.611。存在优化不足的可能，需要所有对照统一更长训练预算的诊断，不能只延长某一方法。是否最终能改善跨受试者泛化仍待验证。

UCI repeat_01已完成：correct/isodata=0.8732，random=0.8756，wrong=0.8239。MHEALTH fold_01已完成：correct/isodata=0.8445，random=0.7839，wrong=0.5964。IEMOCAP仍在运行。上述只是各一划分，不外推全矩阵。

当前完整矩阵进程为 `run_full_framework_pilot.py`；后置检查 `run_post_pilot_checks.py` 只等待该特定进程结束并核对16个完成文件，然后依次执行CUDA无评估、无评估重复、插入评估三次独立进程。任一步失败都报错，不自动重启不完整训练。具体进程是否仍活跃须通过系统状态核实，不能仅依赖这段记录。

## 完整首轮结束与修正后复验

原完整框架首轮16/16已完成，IEMOCAP correct/isodata=0.5424、random=0.5208、wrong=0.4974。CUDA评估审计确认了原保护块无条件恢复通用CUDA RNG引发RNN dropout缓存复位的问题；空保护块亦能触发，条件恢复后不再扰动。具体上游源码和实测证据见 `evaluation-state-v1/ROOT_CAUSE.md`。

修正后的真实PAMAP2每5/10轮评估对照通过：10步训练loss、30个客户端和服务器参数全部一致。接下来在 `full-framework-rngfixed-v3/` 复验同一16配置、200轮矩阵，不覆盖v2；只在审计入口接入修正，不修改生产代码。服务器已有其他项目CUDA任务，复验累计墙钟时间仅作开发记录，不能作为正式独占资源的加速证据。

## 修正复验进展与调度分配审计

v3 PAMAP2四条件已完成：correct=0.389981、wrong=0.423174、random=0.448719、isodata=0.407839。评估隔离修正没有消除反例。ISODATA的acc/gyro/mag更新次数为201/300/99，覆盖率16.5%；correct为200/200/200、覆盖率100%，但精度仍低于random。详见 `full-framework-rngfixed-v3/PAMAP2_DIAGNOSIS.md`。

v3 UCI四条件已完成：correct/isodata=0.873363、wrong=0.824771、random=0.872820。正确簇与随机接近，不能把单seed微小差异称为可靠优势。

只读检查现有23划分：PAMAP2所有8fold均是纯簇过分裂；UCI和MHEALTH各5划分均为正确分区；IEMOCAP fold_03/04不完全正确（ARI约0.8982），其他3fold正确。`cluster_schedule_audit.py` 不改分组、不训练，仅模拟原调度器并用真值离线评分，结果独立保存在 `cluster-schedule-v1/`。

本轮编译检查通过；新增结果汇总测试后审计测试12通过，全库CPU回归158通过、1个CUDA用例因主动隐藏GPU跳过，另有2条既有warning。后续新增调度审计测试另行记录结果。生产training/models/hdc/d2d目录无本轮修改。

新增调度审计后的最终检查：`python -m compileall -q experiments/validation tests/validation` 与 `git diff --check` 通过；msl环境中 `pytest -q tests/validation` 为14通过，`CUDA_VISIBLE_DEVICES='' conda run --no-capture-output -n msl pytest -q` 为160通过、1跳过、2条既有warning。新增结果汇总与调度审计不改变训练协议；本轮无删除文件。

23划分调度审计完成：PAMAP2 fold_02和fold_07在现有B3连续轮转策略下200轮完整模态覆盖率为0。MHEALTH v3 correct=0.831439、wrong=0.602936已完成；其余结果仍在顺序运行，当前10/16完成。进程和最终文件才是最新状态依据。

## 复验矩阵完成与清洗对照

v3 16/16 已完成。MHEALTH/IEMOCAP 上 correct=isodata 且优于 random；UCI 三者接近；PAMAP2 correct=0.390、isodata=0.408、random=0.449、wrong=0.423。评估隔离修正未消除 PAMAP2 反例。

清洗对照 `pamap2-cleaning-v1` 已完成：测试窗 2615→2587。共同测试 ID 上原模型 correct/wrong/random/isodata Acc 为 0.392/0.426/0.452/0.411，清洗重训为 0.409/0.424/0.454/0.385。排序不变，过渡/短缺口不是主因。训练仍固定 200 轮。

下一步已批准：弱绑定保持为正式方法；同窗口配对仅作 oracle，结果写入 `pamap2-pairing-v1/`，不修改 `src/MSL/training/binding.py`。

## 配对对照结论

`pamap2-pairing-v1` 已完成。weak 复现 v3：correct 0.390 / random 0.449。aligned（同窗口 oracle）correct 0.346（200 次更新，共同窗口均值 18.1）；random/wrong/isodata 因无交集分别只更新 60/40/33 次。同窗口并未让正确簇超过随机，弱绑定不能解释当前 PAMAP2 反例。aligned 同时缩小了可用窗口多样性。证据见 `pamap2-pairing-v1/DIAGNOSIS.md`。目标仍未达到四数据集又快又好。

## 文献窗口对照（512 / 100）

独立实验 `pamap2-standard-windows-v1`：100Hz、5.12 秒窗、1 秒步长、线性内插、按活动段切分、12 类 LOSO、200 轮。生产 200 点缓存未改。fold_08 上 correct=0.4619、random=0.4669、isodata=0.4394、wrong=0.3944。正确簇不再明显差于随机，但仍未超过；ISODATA 仍过分裂。详见该目录 `DIAGNOSIS.md`。
