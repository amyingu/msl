# 模态适配 Static-HDC baseline

唯一保留协议：`static_hdc_modality_aware_v3`。正式结果位于 `results-hdc/modality-aware-v3/`，保留四数据集 69 个配置及其 checkpoint。旧编码器、旧结果和独立审计工具已移除。

## 实现

- `modality.py`：传感器时频统计、MFCC 时间统计、视频/文本 embedding 池化；固定 Level/Projection/Sinusoid 映射，输出 1000-bit（125 bytes）表示。
- `selection.py`：每个外层 fold/repeat 仅在训练组内选择映射。描述统计校准和候选规则保持既定 v3 协议；`selection/` 是复现必要配置，不是废弃诊断结果。
- `data.py`：只读 Stage1 划分及 Stage2 指纹、预测簇；客户端本地训练统计校准。
- `models.py`：服务端解包、1000→128 投影、Tanh、LayerNorm，之后调用未修改的 MSL 服务端核心。
- `trainer.py`、`evaluation.py`：客户端无参数、无优化器、无反传；服务端训练，冻结编码缓存仅用于评估。
- `analysis.py`：只汇总当前协议与原神经方法的最终轮结果。
- `config.py`、`paths.py`：共享常量、布局判定和独立输出路径。

客户端知道自身模态以配置编码器；服务器调度及融合只使用预测簇。真实模态用于原评估数据路由及事后覆盖统计，不作为 ours 调度的分组输入。

## 协议边界

这是 MultimodalHD 思想与 TorchHD 静态映射的适配，不是原论文逐操作复现。出处及 MIT 许可见 [SOURCES.md](SOURCES.md) 和 [TORCHHD_LICENSE.txt](TORCHHD_LICENSE.txt)。

客户端无可学习参数不代表全流程零训练或纯位运算：统计/FFT、浮点映射、离线选择、校准和服务端训练均有成本。原 Stage2 神经指纹和 IEMOCAP 预提取特征仍被使用。不能由零参数推断前向更快。

表示为每客户端每样本 125 bytes，相比原 128-float32 表示减少 75.59%；通信计数不含协议头、标签和控制消息。`system.csv` 不是真实 D2D 网络测量。当前结果为 seed=101、200 round、原单面板评估，部分 fold 仍较弱。

运行说明见 `experiments/hdc/README.md`。仅移除旧协议分支，不改变保留版本的算法、checkpoint 格式和训练结果。
