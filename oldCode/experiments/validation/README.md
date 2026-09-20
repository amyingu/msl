# 调度贡献验证（独立机制探针）

目标：检验正确模态分组的 SL 调度是否比随机调度、错误分组调度具有更好的最终分类性能和收敛效率。不预设结果成立。

本目录不修改原训练器，不改变 HDC 或 D2D profile，不覆盖 `results/training/original-results/`。

## 冻结协议

- 首个探针：PAMAP2 fold_08，B=3，seed=101，200 round，每20轮评估；选择该 fold 是因为此前发现聚类过分裂和神经结果异常，不代表随机选取的泛化样本。
- 四条件：真实模态簇（correct）、固定打乱客户端所属簇并保持簇大小（wrong）、随机客户端（random）、现有 ISODATA 预测簇（isodata）。错误分组种子固定为20260917，不根据精度选择错误划分。
- 各条件重新加载相同 Stage2 客户端 checkpoint，并使用相同服务端初始化、优化器、学习率、batch、轮数和弱绑定代码。记录初始化 SHA256 供配对核对。
- 只改变调度。全部条件使用原 GroupAttention 模块，但融合分组统一为 singleton、原型统一置零，排除聚类同时改变融合的混杂。此协议不是原完整框架的直接复现。
- 10个共同评估面板，固定seed=90210，每面板包含三个模态各一个客户端，所有客户端恰好出现一次。测试数据路由可使用真实模态，但服务器融合不接收真实模态分组。
- 报告200轮最终Acc、macro-F1，不挑最佳测试轮。固定0.5/0.6/0.7/0.8 Acc阈值，记录首次以及连续两个评估点达标的训练时间。未达标为null，不当作0秒。阈值仅用于事后读取曲线，不用于早停或调参。
- 单GPU按客户端顺序执行真实SL前反传；训练耗时包括调度、弱绑定、编码器/服务端前反传，排除评估、载入、网络。不能称为真实分布式同步或D2D时延。
- 正确簇属于机制对照，真值不用于实际ISODATA算法；真实客户端可知道自身模态，服务器不能直接获取真值分组。

## 运行

```bash
conda run --no-capture-output -n msl python experiments/validation/scheduling_probe.py --condition correct
conda run --no-capture-output -n msl python experiments/validation/scheduling_probe.py --condition wrong
conda run --no-capture-output -n msl python experiments/validation/scheduling_probe.py --condition random
conda run --no-capture-output -n msl python experiments/validation/scheduling_probe.py --condition isodata
conda run --no-capture-output -n msl python experiments/validation/summarize_probe.py
```

结果写入 `results-validation/scheduling-only-v1/`，非空运行目录拒绝覆盖。更换seed会创建独立目录。探针结果不能直接外推所有数据集；若需证明完整论文主张，还需多fold、多seed及完整融合下的分因素验证。

Auto-KMeans已从正式注册及运行/绘图默认列表中移除。其历史混合汇总图表可能仍含旧曲线；保留这些文件以免删除其他方法结果，不能将它们视为新生成的实验报告。

## 完整框架排查（v2）

新增 `--fusion-groups matched`：correct使用真实分组原型作为诊断对照；wrong使用固定错误分组原型；isodata只使用预测分组原型；random保持原框架singleton/零原型。神经编码器、SL切分反传及优化器保持原实现。训练日志记录切分点梯度范数和实际更新客户端，结果与v1分目录。

```bash
conda run --no-capture-output -n msl python experiments/validation/run_full_framework_pilot.py
```

冻结首轮范围：PAMAP2 fold_08/B3、UCI repeat_01/B2、MHEALTH fold_01/B4、IEMOCAP fold_01/B3，各四条件、seed101、200轮、10个共同面板。本入口顺序执行自己的GPU任务，但不保证服务器GPU独占，完整日志/结果存 `results-validation/full-framework-v2/`。PAMAP2沿用已排查fold，其他数据集采用首个划分；不将此诊断选择称为无偏全数据集评估。

后续验证顺序：先核对梯度与客户端更新链路、完整融合及调度的交互；用训练/内部验证信息诊断而非按测试结果筛选方案；然后冻结候选，在所有原fold/repeat及多个随机种子下比较精度、macro-F1和共同目标的时间到精度。只有四数据集上的配对证据都支持时才可宣称该范围内“又快又好”；保留未达标和反例。不能保证预设研究假设一定成立。

## 表示与评估状态审计

`representation_probe.py` 只使用原外层训练样本，固定每模态前三个客户端；每类至多16个ridge训练样本及16个ridge验证样本，λ=0.1。比较本客户端、同模态池化以及其他客户端分类器。这里仅ridge分类头有内部留出，Stage2编码器已经预训练过这些样本，不是无偏编码器验证，更不能作为跨受试者最终精度。所有诊断数据在 `results-validation/representation-v1/`。

`evaluation_state_probe.py` 用真实PAMAP2神经结构和合成batch，在独立进程中比较插入/不插入评估的15步训练轨迹。CPU/GPU各自结果在 `results-validation/evaluation-state-v1/`。GPU审计应在计时训练空闲后运行。

独立审计测试：`conda run --no-capture-output -n msl pytest -q tests/validation`。

审计结论快照（不含大体积 checkpoint）在 `experiments/validation/reports/`。已同意但未落地的主表划分见 `NEXT_PROTOCOL.md`。

## 评估隔离修正复验（v3）

CUDA审计发现：当前PyTorch 2.4.1环境中，即使随机状态未改变，无条件调用CUDA RNG恢复也会重置cuDNN RNN dropout内部缓存，改变后续训练轨迹。空保护块可复现；只在状态实际变化时恢复后，当前确定性评估不再改变训练。实测与上游源码分析见 `results-validation/evaluation-state-v1/ROOT_CAUSE.md`。

`evaluation_rng.py` 仅由审计入口局部接入，不修改正式训练器。它不是通用cuDNN内部状态序列化：若未来评估本身消耗CUDA随机数，仍须重新审计，不能直接宣称完全隔离。

```bash
conda run --no-capture-output -n msl python experiments/validation/run_full_framework_pilot.py --eval-rng conditional --output-root results-validation/full-framework-rngfixed-v3
conda run --no-capture-output -n msl python experiments/validation/summarize_probe.py --output-root results-validation/full-framework-rngfixed-v3
```

仍为相同16配置、200轮，只改变评估隔离；结果不覆盖v2。汇总会标明已完成配置和已创建划分中的缺失条件。当前GPU存在其他项目任务，训练秒数不能用于正式速度结论；先比较固定预算精度和预设共同精度目标的达标轮数。扩大训练预算须所有对照统一执行并另存，不能只延长某一方法或按测试集选择最优轮次。

## 已有分组的只读调度审计

`conda run --no-capture-output -n msl python experiments/validation/cluster_schedule_audit.py` 读取23个已有ISODATA划分，用现有调度器模拟200轮，输出各簇模态组成、覆盖率、客户端/模态选择次数到 `results-validation/cluster-schedule-v1/`。真值只用于离线评分，预测簇调度器不接收真值；不修改分组，不运行训练。此处的选择次数不能直接当作实际训练更新次数。非空输出目录拒绝覆盖。

## PAMAP2清洗对照（固定200轮）

用户批准后冻结的首轮范围：fold_08/B3/seed101，四个调度条件。`pamap2_cleaning.py`只做离线清洗：保留100Hz、200点/100步长原始网格，只保留单一有效标签窗口，在同一活动片段内对两端有观测值的≤20点缺口线性插值，剩余非有限值所在窗口丢弃；不跨过活动边界或拼接删除后的信号。

`run_pamap2_cleaning.py`先生成独立缓存，过滤原客户端索引以保持样本归属；训练统计量重新拟合，30个客户端按原5epoch Stage2协议重训、重新生成指纹并运行原ISODATA。随后四个独立进程复用同一新Stage2产物，均200轮、每轮1步、每20轮评估。没有可增加轮数的CLI选项。

```bash
conda run --no-capture-output -n msl python experiments/validation/run_pamap2_cleaning.py
```

结果仅在 `results-validation/pamap2-cleaning-v1/`。非空总目录拒绝覆盖；阶段失败不会自动重试或覆盖半成品。原始 `results/`、数据集缓存和HDC/D2D保持只读。数据重建函数仅在本审计进程局部替换，原始manifest被拒绝，退出上下文后恢复。

`original_on_common_test.json`用修正评估隔离后的原200轮模型，在与清洗组完全相同的原始测试窗口ID上复评，但保留原预处理数值。不能直接把清洗后测试子集的精度与原完整测试集精度相减并当作训练收益。清洗是插值和窗口过滤的组合对照，不能仅凭这个实验拆分二者的单独贡献。该pilot无新内部验证调参、无测试选轮，不代表多fold/seed确认性证据。

## PAMAP2 弱绑定 vs 同窗口 oracle（固定200轮）

正式方法仍是共同标签弱绑定。`aligned` 只是诊断：被调度客户端必须抽同一训练窗口 ID。服务器调度仍不知道真模态；该对照不进入正式训练器。同模态客户端窗口不相交，因此随机/错误分组会大量跳过更新，解释时不能与正确簇的更新次数直接相比。共同窗口池很小（fold_08 正确型三元组约十余个窗口），batch=64 用有放回抽样保持原 batch，这会降低样本多样性，不能把涨分只归因于“真配套”。

```bash
conda run --no-capture-output -n msl python experiments/validation/run_pamap2_pairing.py
```

结果在 `results-validation/pamap2-pairing-v1/{weak,aligned}/`。非空总目录拒绝覆盖。使用原始 Stage1/Stage2，不混用清洗缓存。

## PAMAP2 文献窗口对照（512 点 / 1 秒步长，固定200轮）

对照文献常用协议，不覆盖正式 `window=200` 缓存：100Hz、窗口 512（5.12 秒）、步长 100、列线性内插、按单一协议活动切段（不把标签 0 删掉后拼接）、保留 12 类 LOSO。未采用 mcfly 的 10 秒边界裁剪，以免短活动被删光。随后重做划分、Stage2 与四条件 200 轮。

```bash
conda run --no-capture-output -n msl python experiments/validation/run_pamap2_standard_windows.py
```

结果在 `results-validation/pamap2-standard-windows-v1/`。非空目录拒绝覆盖。编码器仍为现有 `temporal_conv_gru`，输入时间维改为 512。

## 主表 hold-out（新分支实验）

```bash
conda run --no-capture-output -n msl python experiments/validation/run_main_table.py
```

协议见 `NEXT_PROTOCOL.md`。结果在 `results-validation/main-table-v1/`，快照 `reports/main-table-v1-REPORT.md`。
