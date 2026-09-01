# No-D2D Paper Result Post-Processing

本目录用于正式 No-D2D 论文结果后处理。脚本只读取 frozen artifacts，不运行 partition、discovery、training 或 evaluation。

## 输入与输出

- 输入根目录：`--results-root`，默认 `results`
- 输出根目录：`--output-root`，默认 `mytools/paper-related/paper_results`
- 所有生成文件只写入 `--output-root` 下的 `tables/`、`figures/`、`audit/`

## 常用命令

默认全部生成：

```bash
PYTHONPATH=src python mytools/paper-related/summarize_paper_results.py --overwrite
```

显式指定目录：

```bash
PYTHONPATH=src python mytools/paper-related/summarize_paper_results.py \
  --results-root results \
  --output-root mytools/paper-related/paper_results \
  --clients-per-round uci_har=4 mhealth=8 pamap2=6 iemocap=6 \
  --overwrite
```

`--clients-per-round` 用来选择 training artifact 中的 `B<B>` 目录；不传时使用默认论文 B。运行脚本若扫描多个 `for m in ...`，汇总时按需要选择其中一个 B。可以传一个全局值：

```bash
PYTHONPATH=src python mytools/paper-related/summarize_paper_results.py \
  --results-root results \
  --output-root mytools/paper-related/paper_results_B6 \
  --clients-per-round 6 \
  --overwrite
```

也可以传 dataset-specific 映射：

```bash
PYTHONPATH=src python mytools/paper-related/summarize_paper_results.py \
  --results-root results \
  --output-root mytools/paper-related/paper_results_custom_B \
  --clients-per-round uci_har=6 mhealth=8 pamap2=6 iemocap=6 \
  --overwrite
```

只做 validation：

```bash
PYTHONPATH=src python mytools/paper-related/summarize_paper_results.py \
  --results-root results \
  --output-root mytools/paper-related/paper_results \
  --validate-only
```

只处理一个 dataset/fusion：

```bash
PYTHONPATH=src python mytools/paper-related/summarize_paper_results.py \
  --results-root results \
  --output-root mytools/paper-related/paper_results_mhealth_attention \
  --datasets mhealth \
  --fusions attention
```

Fig.3 默认按每个 panel 自动缩放 y 轴，让曲线差异更容易看清。需要完整 0-1 坐标时：

```bash
PYTHONPATH=src python mytools/paper-related/summarize_paper_results.py \
  --results-root results \
  --output-root mytools/paper-related/paper_results_zero_one \
  --fig3-y-axis zero_one
```

需要同一个 fusion 图内四个 dataset panel 使用统一自动 y 轴范围时：

```bash
PYTHONPATH=src python mytools/paper-related/summarize_paper_results.py \
  --results-root results \
  --output-root mytools/paper-related/paper_results_global_y \
  --fig3-y-axis global_auto
```

默认 C2 主比较为 `RandomSL`、`Ours-ISODATA`、`Oracle-SL`。`--main-discovery-method` 只改变论文视图选择，不修改任何训练结果。
