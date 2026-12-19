# 模态互补性预实验

2026 年 12 月 19 日。以 `paper/isodata-msl-submission` 的 `41e5390` 为基础，所有输出位于 `outputs/cn-pilot/`。本次实验独立于论文的 200 轮正式对比。论文和原训练配置保持不变。

## 结论

**建议优先对 DSADS 跑完整模型和五个基线。** 四折分别留出两名受试者，三路融合均比该折表现最好的单路高，四个差值为 3.80、16.39、6.77、8.41 个百分点。加速度和磁力计两路已经达到 91.50%，再加陀螺仪为 91.35%，尚不能断言第三路提供稳定增量。KU-HAR 有一折发生分组错误，也有一折在真实分组下融合仍不及单路，这两次发生在不同折。

| 评估条件 | 最高单路均值 | 全部输入 | 差值（百分点） | 最高均值的组合 | ISODATA 正确折数 |
|---|---:|---:|---:|---|---:|
| DSADS | 磁力计 79.83% | 91.35% | +11.52 | 加速度和磁力计 91.50% | 4/4 |
| KU-HAR | 陀螺仪 50.58% | 55.59% | +5.02 | 两路 55.59% | 4/5 |
| PAMAP2 按传感器，18 通道 | 加速度 76.54% | 85.49% | +8.95 | 两路 85.49% | 1/1 |
| PAMAP2 按位置，18 通道 | 胸 65.47% | 82.59% | +17.12 | 手和胸 83.25% | 1/1 |
| PAMAP2 按传感器，27 通道 | 加速度 77.88% | 86.13% | +8.26 | 三路 86.13% | 1/1 |
| PAMAP2 按位置，27 通道 | 胸 75.01% | 81.35% | +6.34 | 手和胸 84.88% | 1/1 |
| UCI-HAR | 加速度 82.20% | 85.59% | +3.39 | 两路 85.59% | 1/1 |
| MHEALTH | 加速度 95.69% | 96.20% | +0.52 | 加速度、陀螺仪和磁力计 97.23% | 1/1 |
| IEMOCAP S5 | 文本 60.19% | 62.42% | +2.23 | 音频和文本 63.36% | 0/1 |

表中报告第 200 轮测试准确率。先按每个输入组合求三个种子和各折的等权均值，再取其中最高单路均值作参照。分折比较另在每折分别选最高单路。差值用未舍入数值计算。最高均值组合是事后描述，不能作为用测试集选模态后的无偏性能估计。

PAMAP2 使用相同窗口和通道，按传感器分组的全输入准确率比按位置分组高 2.90 个百分点（18 通道）和 4.78 个百分点（27 通道）。18 通道实验同时改变了分支数和客户端数。27 通道实验在两种分法下均为三路、每路九个通道，能更直接地检验模态定义对结果的影响。两组都只留出同一对受试者，仍需在其他划分上验证。

### 额外模态是否只带来噪声

固定分支数和预训练参数，把指定模态的输入在每个训练客户端内随机置换，测试集另行置换。标签、选人、目标顺序和其余模态不变，每种条件重新训练。这里破坏的是输入与标签及其他模态的对应关系，不等同于向真实设备注入物理噪声。

| 条件 | 置换哪些路 | 置换后 | 原始全部输入减置换（百分点） |
|---|---|---:|---:|
| DSADS | 陀螺仪和磁力计 | 79.45% | +11.90 |
| KU-HAR | 陀螺仪 | 48.83% | +6.76 |
| PAMAP2 两种传感器 | 陀螺仪 | 77.46% | +8.03 |
| UCI-HAR | 陀螺仪 | 81.83% | +3.76 |
| MHEALTH | 陀螺仪、磁力计和心电 | 92.12% | +4.08 |
| MHEALTH | 心电 | 97.19% | −0.99 |
| IEMOCAP S5 | 音频和视频 | 59.28% | +3.14 |
| IEMOCAP S5 | 视频 | 62.23% | +0.19 |

某些双路组合确实低于对应的单路。MHEALTH 从加速度的 95.69% 降至加速度加心电的 93.86%，IEMOCAP 从文本的 60.19% 降至文本加视频的 59.68%。加入其他模态后，两组全输入均值又高于最强单路。

MHEALTH 在已有三路运动传感器时增加心电，准确率平均下降 1.03 个百分点，三个种子分别为 −3.41、+0.39、−0.06。IEMOCAP 在音频和文本之外加视频，差值分别为 −2.10、+1.69、−2.42。二者都存在方向不一致，不能把心电或视频直接判为无效信号。在 IEMOCAP 上，正式模型的推理期视频遮挡和这里重新训练不同输入组合的口径也不同。

## 参考稿与数据

用户提供的 `paper_cn.pdf` 第 5–7 页采用 FedCMPR，10 个客户端、样本级随机模态缺失、每轮全参与、100 轮。表 I 里的单路和全路是同一已训练模型在不同输入条件下的测试，最后的 Average 跨非空输入组合。根据表中 FedCMPR 列，全路与最强单路输入之差在 KU-HAR、PAMAP2、DSADS、CREMA-D 上分别为 3.15、4.20、3.22、11.02 个百分点。参考稿按片段随机划分。本实验测量跨人表现，无法和该表直接排位。

- [DSADS](https://archive.ics.uci.edu/dataset/256/daily) 由 Barshan 和 Altun 发布，DOI 10.24432/C5C59F。UCI 原包 `outputs/cn-pilot/raw/dsads.zip`。读取全部 9,120 个 125×45 片段，19 类，每类每人 60 段。按五个位置的传感器类型重组，每路 15 通道。四折测试受试者依次为 1–2、3–4、5–6、7–8。
- [KU-HAR v5](https://data.mendeley.com/datasets/45f952y38r/5) 由 Al Nahid、Sikder 和 Rafi 发布，DOI 10.17632/45f952y38r.5。使用 `outputs/cn-pilot/raw/kuhar/2.Trimmed_interpolated_data.zip`。参照 [FedMultimodal 类别定义](https://github.com/usc-sail/fed-multimodal/blob/main/fed_multimodal/features/data_partitioning/partition_manager.py) 和[划分代码](https://github.com/usc-sail/fed-multimodal/blob/main/fed_multimodal/features/data_partitioning/ku-har/data_partition.py)，选 0、1、11、5、8、14、15、16 八类，排除编号 1101。每份记录隔点取样至 50 Hz 后按 128 点无重叠切窗。79 个受试者编号，8,979 窗。用 StratifiedGroupKFold，5 折、随机种子 42。
- PAMAP2 沿用本项目 101–106 训练、107–108 测试、排除 109。按参考稿选 12 类、100 Hz、256 点无重叠窗。在每个连续活动段内插值，去掉仍不完整的窗，5,597 个训练窗、1,918 个测试窗。18 通道包含加速度和角速度，27 通道再加磁场。`pam_type_ag` 对应参考稿的两路输入。`pam_place` 沿用项目的三路位置定义，但窗口与正式稿不同。
- UCI-HAR、MHEALTH 沿用本项目的固定受试者划分。IEMOCAP 用已授权 S5 缓存，按有效序列长度提取均值与标准差，音频、视频、文本分别得到 80、768、1,536 维特征。汇总特征仅保存在本地受限文件中。复核包不含数据集、特征、音视频或转写。
- [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) 本轮未训练。本机没有可复用的 WavLM-Base+ 和 EmotiEffNet-B0 特征。参考稿中音视频为 84.81%，视频 73.79%，音频 61.02%。建议下一阶段以演员分组，避免相同演员同时出现在训练和测试中。

## 实现和限制

- 各传感器通道提取均值、标准差、最小值、最大值、绝对一阶差分均值、一阶差分标准差及四段等宽频带对数能量。仅在训练集拟合标准化参数。编码器采用两层 128 维全连接网络，中间使用 LayerNorm 和 GELU。此操作会丢失部分时间结构。
- 每个模态按类别分层划分给 10 个模拟客户端，各自用 Adam 预训练 5 轮。调用原项目类别中心距离和 ISODATA 阈值搜索评估分组。**为单独测量输入贡献，所有分类对照均使用已知真实分组**，包括 KU-HAR 第 2 折和 IEMOCAP S5 分组错误的情形。轻量编码器的分组表现不代表正式编码器。
- 每组取最小编号客户端的预训练编码器做共同初始化。用项目原有轮转、同类弱配对、Stage3Server、切分梯度回传及每十轮组内平均。每轮每个参与模态一名客户端，批量 64，AdamW 学习率 0.001，权重衰减 0.0001，梯度范数上限 5，服务器 dropout 0.2。只用 CPU。单模态和其他子集均重新训练，未使用的服务器位置填零。每折每种子复用相同的各路训练批次，测试使用真实对应关系。
- 所有模型固定 200 轮、种子 101、202、303，三个种子共享预训练和分区。共 276 次输入组合训练和 45 次置换训练。只比较同一设置下的输入差值。加入输入会增加客户端计算，未对齐总算力。当前结果没有重跑五个基线，不能用来证明正式 MSL 排名或直接替换论文主表。

## 复核

实验记录目录下，`verified/` 含 16 份按折 CSV 和 16 份划分与聚类 JSON，`shuffled/` 含 13 份置换对照 CSV。`summary.csv` 为总表，`all_inputs.csv` 为全部输入组合，`folds.csv` 按折报告，`controls.csv` 是置换汇总。原始 CSV 准确率用 0–1，汇总 CSV 用百分数。

在解压的材料目录下，用 `python3 experiment/complementarity/report.py` 重算，再用 `sha256sum --check --quiet manifest.sha256` 核对。仅重算表格需要 Python 标准库。完整重训需要 MSL 项目、源数据和授权缓存，已验证的环境为 Python 3.11、PyTorch 2.4.1、NumPy 2.3.0、scikit-learn 1.8.0。

在另一个空输出目录的仓库副本中准备好 `data/raw/`、上述两个 ZIP 和 IEMOCAP S5 缓存后，从仓库根目录运行。训练程序以独占创建模式保存，避免覆盖旧结果。

```bash
set -e
umask 077
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for ds in dsads kuhar pamap2 uci_har mhealth iemocap; do
    python -m experiment.complementarity.data "$ds"
done
for view in dsads kuhar pam_type_ag pam_place_ag pam_type pam_place uci_har mhealth iemocap; do
    count=1
    if [ "$view" = dsads ]; then count=4; fi
    if [ "$view" = kuhar ]; then count=5; fi
    for ((i=0; i<count; i++)); do
        python -m experiment.complementarity.pilot "$view" "$i"
        case "$view" in
            dsads|kuhar|pam_type_ag|uci_har|mhealth|iemocap)
                python -m experiment.complementarity.shuffle "$view" "$i" ;;
        esac
    done
done
python -m experiment.complementarity.report
```
