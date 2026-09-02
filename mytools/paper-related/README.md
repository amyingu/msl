# No-D2D Paper Result Post-Processing

本目录用于正式 No-D2D 论文结果后处理。脚本只读取 frozen artifacts，不运行 partition、discovery、training 或 evaluation。

所有命令默认在项目根目录执行，实验环境使用 conda 环境 `msl`。

## 1. 共同说明

支持的数据集：

```text
uci_har
mhealth
pamap2
iemocap
```

训练类汇总脚本支持的对比方法：

```text
random
ours_isodata
kmeans_2
kmeans_3
kmeans_4
kmeans_5
auto_kmeans
gmm_bic
oracle
```

命令行中其他聚类方法不需要加 `ours_`，脚本内部会自动读取对应的 training artifact：

```text
kmeans_2    -> ours_kmeans_2
auto_kmeans -> ours_auto_kmeans
gmm_bic     -> ours_gmm_bic
```

输出表格中的方法名使用论文显示名，例如 `RandomSL`、`Ours-ISODATA`、`KMeans-2`、`Oracle-SL`。汇总值默认保留四位小数，并写成 `avg+-std`。

默认输出根目录格式：

```text
mytools/paper-related/paper_results/<dataset>/clients-per-modality-<N>/<script_name>/
```

训练类脚本 `convergence.py`、`target.py`、`summary.py` 会额外加入 `B<B>` 目录：

```text
mytools/paper-related/paper_results/uci_har/clients-per-modality-10/B4/convergence/
```

`discovery.py` 不包含 `B<B>` 目录，因为 discovery 阶段与每轮调度客户端数无关。

## 2. convergence.py

生成一个指定数据集、指定 `B`、指定 fusion、指定对比方法的收敛曲线表格和 PDF。

完整命令示例：

```bash
conda run -n msl python mytools/paper-related/convergence.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --clients-per-round 4 \
  --fusion mean \
  --methods random ours_isodata kmeans_2 oracle \
  --metric macro_f1 \
  --overwrite
```

| 参数名                   | 参数选值                                                                                             | 参数说明                         |
| ------------------------ | ---------------------------------------------------------------------------------------------------- | -------------------------------- |
| `--results-root`         | 默认 `results`                                                                                       | 输入 artifact 根目录。           |
| `--dataset`              | `uci_har`、`mhealth`、`pamap2`、`iemocap`                                                            | 每次只统计一个数据集。           |
| `--clients-per-modality` | 正整数，常用 `10`                                                                                    | 需匹配 artifact 目录。           |
| `--clients-per-round`    | 正整数                                                                                               | 选择 training artifact 的 `B<B>`。 |
| `--fusion`               | `mean`、`attention`、`deepsets`、`set_transformer`                                                    | fusion 方法。                    |
| `--methods`              | `random`、`ours_isodata`、`kmeans_2`、`kmeans_3`、`kmeans_4`、`kmeans_5`、`auto_kmeans`、`gmm_bic`、`oracle` | 对比方法。                       |
| `--metric`               | `macro_f1`、`weighted_f1`、`accuracy`                                                                | PDF 与 Excel 画图表使用的指标。  |
| `--no-std-band`          | 开关参数                                                                                             | PDF 只画均值线，不画 std 阴影。  |
| `--output-root`          | 路径，默认见共同说明                                                                                 | 输出目录。                       |
| `--overwrite`            | 开关参数                                                                                             | 允许覆盖已有输出文件。           |

输出文件：

```text
convergence_curve_<dataset>_<fusion>.csv
convergence_curve_<dataset>_<fusion>_figure.csv
convergence_curve_<dataset>_<fusion>.pdf
```

其中 `convergence_curve_<dataset>_<fusion>.csv` 每行包含：

```text
method,round,macro_f1,weighted_f1,accuracy
```

`convergence_curve_<dataset>_<fusion>_figure.csv` 用于 Excel 直接画图，列名为方法名，单元格为纯数字均值。

批量脚本：

```bash
bash mytools/paper-related/convergence.sh
```

脚本中 `i=B`、`j=fusion`、`k=methods`，可直接修改；该脚本默认带 `--no-std-band`。

## 3. discovery.py

生成一个指定数据集下所有聚类算法的聚类指标表格。

完整命令示例：

```bash
conda run -n msl python mytools/paper-related/discovery.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --overwrite
```

| 参数名                   | 参数选值                                          | 参数说明               |
| ------------------------ | ------------------------------------------------- | ---------------------- |
| `--results-root`         | 默认 `results`                                    | 输入 artifact 根目录。 |
| `--dataset`              | `uci_har`、`mhealth`、`pamap2`、`iemocap`         | 每次只统计一个数据集。 |
| `--clients-per-modality` | 正整数，常用 `10`                                 | 需匹配 discovery 目录。 |
| `--output-root`          | 路径，默认见共同说明                              | 输出目录。             |
| `--overwrite`            | 开关参数                                          | 允许覆盖已有输出文件。 |

输出文件：

```text
discovery_<dataset>_per_unit.csv
discovery_<dataset>_summary.csv
```

`discovery_<dataset>_summary.csv` 每行对应一个聚类算法，包含：

```text
dataset,method,true_q,q_hat,q_correct_rate,abs_q_error,ari,nmi,h_acc,exact_partition_rate
```

批量脚本：

```bash
bash mytools/paper-related/discovery.sh
```

## 4. target.py

生成一个指定数据集、指定 `B`、指定 fusion、指定对比方法达到目标性能的轮数和相对 RandomSL 的速度表。

完整命令示例：

```bash
conda run -n msl python mytools/paper-related/target.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --clients-per-round 4 \
  --fusion mean \
  --methods random ours_isodata kmeans_2 oracle \
  --metric macro_f1 \
  --target-ratios 0.6 0.8 \
  --overwrite
```

| 参数名                   | 参数选值                                                                                             | 参数说明                                      |
| ------------------------ | ---------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| `--results-root`         | 默认 `results`                                                                                       | 输入 artifact 根目录。                        |
| `--dataset`              | `uci_har`、`mhealth`、`pamap2`、`iemocap`                                                            | 每次只统计一个数据集。                        |
| `--clients-per-modality` | 正整数，常用 `10`                                                                                    | 需匹配 artifact 目录。                        |
| `--clients-per-round`    | 正整数                                                                                               | 选择 training artifact 的 `B<B>`。              |
| `--fusion`               | `mean`、`attention`、`deepsets`、`set_transformer`                                                    | fusion 方法。                                 |
| `--methods`              | `random`、`ours_isodata`、`kmeans_2`、`kmeans_3`、`kmeans_4`、`kmeans_5`、`auto_kmeans`、`gmm_bic`、`oracle` | 对比方法。                                    |
| `--metric`               | `macro_f1`、`weighted_f1`、`accuracy`                                                                | 用于判定 target 的指标。                      |
| `--target-ratios`        | 一个或多个浮点数，默认 `0.6 0.75 0.9`                                                               | 目标比例，基于 Oracle 最终指标计算阈值。      |
| `--output-root`          | 路径，默认见共同说明                                                                                 | 输出目录。                                    |
| `--overwrite`            | 开关参数                                                                                             | 允许覆盖已有输出文件。                        |

输出文件：

```text
target_<dataset>_<fusion>.csv
```

每行包含：

```text
method,target_ratio,round,speedup
```

`round` 是首次达到 `target_ratio * Oracle final metric` 的通信轮数，`speedup` 是 `RandomSL round / method round`。

批量脚本：

```bash
bash mytools/paper-related/target.sh
```

脚本中 `i=B`、`j=fusion`、`k=methods`，可直接修改。

## 5. summary.py

生成一个指定数据集、指定 `B`、指定 fusion、指定对比方法的最终性能与完整真实模态覆盖率。

完整命令示例：

```bash
conda run -n msl python mytools/paper-related/summary.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --clients-per-round 4 \
  --fusion mean \
  --methods random ours_isodata kmeans_2 oracle \
  --overwrite
```

| 参数名                   | 参数选值                                                                                             | 参数说明                         |
| ------------------------ | ---------------------------------------------------------------------------------------------------- | -------------------------------- |
| `--results-root`         | 默认 `results`                                                                                       | 输入 artifact 根目录。           |
| `--dataset`              | `uci_har`、`mhealth`、`pamap2`、`iemocap`                                                            | 每次只统计一个数据集。           |
| `--clients-per-modality` | 正整数，常用 `10`                                                                                    | 需匹配 artifact 目录。           |
| `--clients-per-round`    | 正整数                                                                                               | 选择 training artifact 的 `B<B>`。 |
| `--fusion`               | `mean`、`attention`、`deepsets`、`set_transformer`                                                    | fusion 方法。                    |
| `--methods`              | `random`、`ours_isodata`、`kmeans_2`、`kmeans_3`、`kmeans_4`、`kmeans_5`、`auto_kmeans`、`gmm_bic`、`oracle` | 对比方法。                       |
| `--output-root`          | 路径，默认见共同说明                                                                                 | 输出目录。                       |
| `--overwrite`            | 开关参数                                                                                             | 允许覆盖已有输出文件。           |

输出文件：

```text
summary_<dataset>_<fusion>.csv
```

每行包含：

```text
method,macro_f1,accuracy,weighted_f1,full_true_modality_coverage_rate
```

其中 `full_true_modality_coverage_rate` 表示训练 200 轮中完整真实模态参与调度的比率。

批量脚本：

```bash
bash mytools/paper-related/summary.sh
```

脚本中 `i=B`、`j=fusion`、`k=methods`，可直接修改。
