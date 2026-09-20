# MSL

单模态客户端、多模态分割学习。未知 \(Q\) 的 ISODATA 发现模态簇，再按簇调度并用固定 8 槽拼接融合。

数据只从 `local/datasets/` 读取。新实验写入 `outputs/`。历史结果在 `local/old-results/`，不参与复现。目录是否可引用见仓库根 `STATUS.md`。

## 环境

```bash
conda activate msl
python -m pip install -r requirements.txt
export PYTHONPATH=src
```

## 协议（创新点 1 与 2）

| 数据集 | 模态 | Q | 划分 | 主表 B | 补充 B |
|---|---|---:|---|---:|---|
| UCI-HAR | acc, gyro | 2 | 官方 train/test subjects | 2 | 3, 4 |
| MHEALTH | acc, gyro, mag, ecg | 4 | train 1–7 / test 8–10 | 4 | 5, 8 |
| PAMAP2 | hand, chest, ankle | 3 | 丢 109；train 101–106 / test 107+108；512 窗 | 3 | 4, 6 |
| IEMOCAP | audio, video, text | 3 | Session 1–4 / Session 5 | 3 | 4, 6 |

方法：`random`、`kmeans_2`–`kmeans_5`、`gmm_bic`、`isodata`。种子 101/202/303。200 轮，每轮 1 step。融合 `group_slot_concat`，`num_slots=8`。训练跑 \(B\in\{Q,Q+1,2Q\}\)，**论文主表只用 \(B=Q\)**。

ISODATA 选参用轮廓系数，不用 ARI。UCI 使用已冻结的五 repeat 搜索阈值；MHEALTH/IEMOCAP 在当前 hold-out 上抽 50% 客户端；PAMAP2 用全部 30 个训练客户端。

```bash
python scripts/run_experiment.py --dataset uci_har --phase all
python scripts/run_experiment.py --dataset all --phase all
python scripts/run_experiment.py --dataset uci_har --phase train --budget 2
python scripts/run_experiment.py --phase summarize
```

指纹 PCA 图（聚类前真模态着色 / 聚类后簇着色）不参与训练。在已有 `outputs/` 上离线生成：

```bash
python scripts/plot_discovery_pca.py --dataset all
```

已完成训练的 Macro-F1 收敛曲线（旧论文风格，不启动训练）：

```bash
python scripts/plot_convergence.py --dataset all
```

写出 `outputs/<dataset>/<unit>/summary/B<b>/figures/convergence_macro_f1.png`（及 pdf/csv），并刷新 `REPORT.md` 中的图片链接。HDC 跑着时也可以画神经结果。

写出 `outputs/<dataset>/<unit>/fingerprints/before_clustering.pdf` 与 `discovery/<method>/after_clustering.pdf`。同一套 PCA 坐标，不重跑预训练。

训练结束后直接读：

- 主表：`outputs/REPORT.md`（各数据集 B=Q 的 Discovery / Performance / Scheduling）
- 分预算五类结果：`outputs/<dataset>/<unit>/summary/B<b>/REPORT.md`（含 Target 与收敛表）
- 原始 run：`outputs/<dataset>/<unit>/training/B<b>/seed_<s>/<method>/{metrics_final,convergence,rounds}.json`

IEMOCAP 冻结特征：`local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1/`。重新抽特征：

```bash
python scripts/prepare_iemocap.py
```

## Static-HDC 与 Load-Balancing

同一 hold-out 划分、聚类、调度、8 槽融合。HDC 说明见 `src/msl/hdc/README.md`。LB 为能力比例 \(n_k\) + 交织标签（仅 LB）。

```bash
python scripts/run_hdc.py --dataset uci_har --condition isodata --budget 2 --device cuda
python scripts/run_lb.py --device cuda
```

正式数字：`outputs/HDC_REPORT.md`、`outputs/LB_REPORT.md`。D2D 时钟只用 `d2d-frozen-1.0` 与 `outputs/d2d/time_plots/frozen/`。

旧树 `oldCode/` 不要跑。

## D2D encoder profiling

对当前协议的神经编码器逐层测 \(\varphi\)（cycles/sample）与 \(s\)（output bytes/sample）。细节见 `src/msl/d2d/profiling/README.md`。

```bash
python -m msl.d2d.profiling.profile_encoders --all --cpu-id 0 --monitor-cpu-id 1
```

## 测试

```bash
PYTHONPATH=src python -c "import msl; print(msl.__version__)"
conda run --no-capture-output -n msl python -m pytest tests -q
```
