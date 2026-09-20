# Static-HDC v3 运行入口

仅保留模态适配版 `static_hdc_modality_aware_v3`，默认输出 `results-hdc/modality-aware-v3/`。原 Stage1/Stage2 读取自 `results/`，不覆盖其他方法。

使用服务器现有 conda `msl` 环境，无新增依赖。

## 四数据集完整矩阵

```bash
bash experiments/hdc/run_four_datasets.sh
```

依次进行训练组内部映射选择、69 个正式配置训练、最终轮结果汇总。已完成且协议/选择记录匹配的运行会跳过；不兼容的非空结果目录会报错而不是覆盖。

矩阵：UCI 5 repeats × B=2/3/4；MHEALTH 5 folds × B=4/5/8；PAMAP2 8 folds × B=3/4/6；IEMOCAP 5 folds × B=3/4/6。每配置 seed=101、200 round。

## 分步命令

```bash
conda run --no-capture-output -n msl python experiments/hdc/select_modality.py
conda run --no-capture-output -n msl python experiments/hdc/run_matrix.py
conda run --no-capture-output -n msl env PYTHONPATH=src python -m MSL.hdc.analysis
```

`train.py` 可运行单配置，要求已有相应 `selection/{dataset}/{unit}.json`。兼容保留 `--representation modality`；旧版 representation 不再支持。`--output-root` 可指定新结果目录。

## 保留产物

- 每配置的 checkpoint、配置、协议、校准及映射选择记录。
- 最终指标、收敛曲线、训练日志、计算耗时、表示字节计数和事后覆盖统计。
- `selection/` 中 23 个单位的训练集内部映射选择。
- `ANALYSIS.md`、`comparison.csv`、`comparison_summary.json` 为当前版本结果汇总。

独立审计、诊断工具及旧版消融结果已清理。当前统计不能用作真实 D2D 时延；算法与评估边界见 `src/MSL/hdc/README.md`。

## 测试

```bash
conda run --no-capture-output -n msl pytest -q tests/hdc tests/training
```
