# 已复现的CUDA评估隔离问题

环境为现有conda `msl`，PyTorch 2.4.1+cu121。神经结构未改。

## 实测证据

- 两次独立CUDA进程，不插入评估：15步loss和最终模型哈希完全一致。
- 第5/10步插入原评估保护块：后续loss最大偏差0.0603976，最终参数不同。
- 在保护块中不执行任何前向，只保存并恢复随机状态：得到与上述插入评估完全相同的扰动。
- 改为仅在随机状态实际改变时才恢复：插入评估与不插入评估的15步loss、客户端和服务器最终参数完全一致。
- CPU原保护块：插入/不插入评估本来就完全一致。
- 真实PAMAP2/30客户端/SL训练、10步、共同10面板：修正后每5轮与每10轮评估，所有训练loss和所有模型参数完全一致，最终Acc同为0.088833652。

最后一项结果在 `../eval-frequency-v3/`。其余原始JSON在本目录；不覆盖旧实验。

## 上游源码对应

PyTorch 2.4.1 的 [`CUDAGeneratorImpl::set_state`](https://github.com/pytorch/pytorch/blob/v2.4.1/aten/src/ATen/cuda/CUDAGeneratorImpl.cpp) 调用 `set_current_seed`，后者清除RNN状态复位标志，即使传入相同seed也如此。CUDA通用随机状态只保存seed与Philox offset，不能代表完整的cuDNN RNN dropout缓存状态。

[`get_dropout_state`](https://github.com/pytorch/pytorch/blob/v2.4.1/aten/src/ATen/native/cudnn/RNN.cpp) 在下一次启用dropout的RNN训练调用中检查该复位标志，并重新初始化缓存。源码机制与空保护块的受控实验相符。

## 当前处理范围

只在 `experiments/validation/evaluation_rng.py` 实现条件恢复，通过审计训练入口的局部patch使用；共享生产模块 `src/MSL/training/evaluation.py` 未修改。此修正不改变网络、损失、优化器或SL梯度协议，但会改变原先被评估频率扰动的训练轨迹，因此新结果另存 `full-framework-rngfixed-v3/`。

条件恢复解决的是当前确定性eval不消耗CUDA随机数时的无谓复位。如果未来eval确实消耗CUDA随机数，它仍需恢复通用状态，不能宣称这个工具可完整序列化cuDNN内部状态；此类评估须进一步隔离。

这是明确实现问题，不等于证明它解释了全部分类性能差距，更不等于修正后必然优于随机调度。
