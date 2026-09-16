# 开源来源与模态适配边界

检索与核对日期：2026-09-16。只依据作者仓库，不依据第三方宣称的准确率。

| 来源 | 核对内容 | 本项目采用内容 |
|---|---|---|
| [MultimodalHD](https://github.com/QuanlingZhao/DATE-24-MultimodalHD) | `MultimodalHD/src/encoder.py`：level/ID、逐时间置换和 XOR；源码明确列举 HAR、MHEALTH、OPP | 保留“静态客户端 HD＋可学习服务端”的总体思想；v1/v2 保留时间 XOR 参考实现 |
| [TorchHD v5.8.4](https://github.com/hyperdimensional-computing/torchhd/tree/9d73e1bd1f169d718340dfd40aa1aa976faa3851) | MIT；`torchhd/embeddings.py` 的 Projection/Sinusoid；`torchhd/functional.py` 的 MAP level；`examples/voicehd.py` 的 ID–Level 绑定、汇总、硬量化 | `modality.py` 中的静态构件，见下文；不安装完整包、不引入其示例依赖 |
| [HDC-MiniROCKET](https://github.com/TUC-ProAut/HDC_MiniROCKET) | 作者将固定时序特征与显式 HD 时间表示结合；GPL-3.0 | 用于核对“时序特征提取＋HD”的设计方向；未复制其代码，也未把它作为本项目实现或声称复现其性能 |

## 实际移植与来源

TorchHD 固定到 tag `v5.8.4`，`git ls-remote` 确认 commit
`9d73e1bd1f169d718340dfd40aa1aa976faa3851`。

- [Projection / Sinusoid 原实现](https://github.com/hyperdimensional-computing/torchhd/blob/9d73e1bd1f169d718340dfd40aa1aa976faa3851/torchhd/embeddings.py)：随机高斯矩阵按行归一化，线性投影；Sinusoid 为 `cos(z+b)*sin(z)`，bias 均匀分布于 `[0,2π)`。
- [MAP level 原实现](https://github.com/hyperdimensional-computing/torchhd/blob/9d73e1bd1f169d718340dfd40aa1aa976faa3851/torchhd/functional.py)：采用 `randomness=0` 的两个随机端点及固定 threshold 插值。
- [VoiceHD 示例](https://github.com/hyperdimensional-computing/torchhd/blob/9d73e1bd1f169d718340dfd40aa1aa976faa3851/examples/voicehd.py)：特征 ID 和数值 level 绑定后汇总、硬量化。它使用 ISOLET，不是 IEMOCAP，不能引用其结果作为当前任务证据。

移植差异：去掉 VSATensor 子类依赖；随机码本/投影使用本地 Generator；原 `Parameter(requires_grad=False)`
改为 buffer，保证客户端参数列表为空；增加训练集统计校准、模态描述与 little-endian bit packing；
硬量化的零值明确映射到 +1。MIT 完整许可证保存在 `TORCHHD_LICENSE.txt`，代码头保留版权与来源。

## 为什么不再对所有模态做相同时间 XOR

仓库的 IEMOCAP 输入不是三路原始传感器：audio 是 40 维 MFCC，video 是 384 维 MobileViT
帧特征，text 是 768 维 DistilBERT token 特征。依据本地
`src/MSL/preprocessing/iemocap.py` 和 `src/MSL/partition/datasets/iemocap.py` 核对，未修改它们。

原方案把嵌入坐标当成独立传感器并沿全序列做 parity，缺少对连续嵌入相似性的专门设计。
这是一项可检验的机制假设，而非仅凭低分认定的唯一根因。v3 针对输入类型先做固定描述：
传感器使用时域统计、粗时间段均值和频带能量；MFCC 使用带 mask 的时序统计；
video/text 使用带 mask 的均值和标准差保留向量坐标。然后接入上述静态 HD 映射。

**这些 descriptor 是本项目适配，不是从 TorchHD 或 MultimodalHD 原样复制的算法。**
v3 不再遵循原全时间 XOR，也不使用原随机 level walk；它属于思想对齐 baseline，不是论文完整复现。
输入预提取网络、Stage2 神经 fingerprints、MSL 分组/弱绑定/融合保持原协议，不能称为端到端无神经网络。

## 固定验证规则

各外层 fold/repeat 独立只用其训练数据，留出最大编号受试者/session；每模态前 3 个客户端，
三个固定候选；每类最多 64 内部训练样本和 32 验证样本；D=1000、Level=64、ridge λ=.1。
按三个客户端平均内部 macro-F1 选择，固定顺序处理并列。正式测试标签不用于候选选择或 early stopping。
所有 B 预算使用本单位同一选择。正式客户端重新在全部本地训练描述上校准均值/标准差，然后冻结。

共享 IEMOCAP 标准化函数会丢弃 session 元数据；HDC 内部从已有 manifest 恢复训练行顺序并核对
训练标签，不改共享 loader。基础输入的外层训练标准化仍沿用，因此内部 proxy 分数不是无偏泛化成绩。

离线选择使用训练标签和 ridge 拟合，必须计入一次性成本；不能因为客户端零梯度就宣称完整流程没有训练。
正式比较必须同时报告 Acc/F1、客户端完整 forward、server compute、初始化/选择成本、buffer 存储和实际 payload。
