# Model-Lightweight：按模态适配的冻结 HDC 客户端

只替换客户端编码器，论文框架不动：同一划分、ISODATA、按簇调度、弱绑定、固定 8 槽 `Stage3Server`。

客户端按输入类型做固定描述，再做冻结 HD 映射（TorchHD level / projection / sinusoid），服务端 `Linear(1000→128)` 后走原来的 `Stage3Server.forward`。

- HAR（UCI/MHEALTH/PAMAP2）：sensor 描述（时域统计 + 粗分段均值 + 频带能量）
- IEMOCAP audio：MFCC 时序统计（带 mask）
- IEMOCAP video/text：带 mask 的均值/标准差，保留嵌入坐标，不当成独立传感器做全时间 XOR

编码 mode 只在 **训练 split 内部组** 上用 ridge 选，正式测试标签不参与。同一数据集所有 seed 共用 `hdc/selection.json`。

```bash
export PYTHONPATH=src
python scripts/run_hdc.py --dataset uci_har --condition isodata --budget 2 --device cuda
```

结果在 `outputs/<dataset>/<unit>/hdc/`。目录是否可引用见仓库根 `STATUS.md`。
