# No-D2D Paper-Ready Result Pipeline

本目录用于 `V3ex/formal-nod2d` 当前正式 Stage3 v2 结果的论文后处理。脚本只读取 frozen artifacts，不重新运行 Stage1 partition、Stage2 discovery 或 Stage3 training。

正式协议：

```text
protocol_version      = stage3_no_d2d_formal_v3
fusion                = group_attention
fusion architecture   = prototype conditioning
                        -> within-group attention
                        -> across-group attention
                        -> server backbone/classifier
global client branch  = disabled in formal results
training rounds       = 200
steps per round       = 1
seed                   = 101
eval every             = 5
convergence panels     = 1
final metric source    = last convergence evaluation
primary metric         = macro_f1
Stage3 loss            = unweighted CE
```

历史 `global_repr + group_repr` 训练结果不属于当前 formal paper pipeline；`--global-client-attention` 生成的 `group_attention_global` 也不会被本目录默认读取。

## 1. Formal budgets

```text
uci_har : B in {2,3,4}, main B=2
mhealth : B in {4,5,8}, main B=4
pamap2  : B in {3,4,6}, main B=3
iemocap : B in {3,4,6}, main B=3
```

每个 B 包含 9 个 Stage3 conditions：

```text
random
ours_isodata
ours_kmeans_2
ours_kmeans_3
ours_kmeans_4
ours_kmeans_5
ours_auto_kmeans
ours_gmm_bic
oracle
```

paper CLI 中可使用简写 `kmeans_2`、`auto_kmeans` 等，工具会自动映射到 `ours_<method>` artifact directory。

## 2. Formal statistics

每个 `metrics_final.json` 中：

```text
macro_f1
accuracy
weighted_f1
```

直接复用该 fold/repeat 的最后一次 convergence evaluation；formal run 中即 round 200 的 fixed single-panel metric。

论文 mean±std 在独立 folds/repeats 的 run-level metrics 上统计：

```text
UCI-HAR : 5 repeats
MHEALTH : 5 folds
PAMAP2  : 8 folds
IEMOCAP : 5 folds
```

论文 mean±std 仅在独立 folds/repeats 的 run-level final metrics 上统计；不再进行额外 panel-level final averaging。

## 3. Input paths

Stage3 formal-v3：

```text
results/training/<dataset>/clients_per_modality_10/B<B>/<unit>/<condition>/group_attention/seed_101/
```

主要读取：

```text
metrics_final.json
convergence.csv
posthoc_coverage.csv
```

Stage2 discovery：

```text
results/discovery/<dataset>/clients_per_modality_10/<unit>/methods/<method>/discovery.json
```

本目录不会修改 `results/`。

## 4. Shell entry point

`generate_package.sh` 已改成与 `mytools/runs/*.sh` 相同的固定 shell-runner 风格：

- `set -euo pipefail`
- 顶部环境变量配置
- `run_one()`
- dataset/B 显式 loops
- 不再解析一长串 command-line options

直接生成全部 12 个 formal dataset/B packages：

```bash
bash mytools/paper-related/generate_package.sh
```

默认：

```text
RESULTS_ROOT=results
CLIENTS_PER_MODALITY=10
METRIC=macro_f1
STD_BAND=0
OVERWRITE=0
TARGET_RATIOS="0.60 0.75 0.90"
METHODS="random ours_isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic oracle"
```

覆盖已有 paper outputs：

```bash
OVERWRITE=1 bash mytools/paper-related/generate_package.sh
```

绘制 convergence std band：

```bash
STD_BAND=1 OVERWRITE=1 bash mytools/paper-related/generate_package.sh
```

只处理指定 methods 时可通过环境变量限制：

```bash
METHODS="random ours_isodata oracle" \
OVERWRITE=1 \
bash mytools/paper-related/generate_package.sh
```

修改 metric：

```bash
METRIC=accuracy OVERWRITE=1 bash mytools/paper-related/generate_package.sh
```

## 5. Package output

每个 dataset/B：

```text
mytools/paper-related/paper_results/
└── <dataset>/
    └── clients-per-modality-10/
        └── B<B>/
            ├── tables/
            │   ├── performance.csv
            │   ├── performance.tex
            │   ├── scheduling_mechanism.csv
            │   ├── scheduling_mechanism.tex
            │   ├── target.csv
            │   ├── target.tex
            │   ├── discovery.csv
            │   └── discovery.tex
            └── figures/
                ├── convergence_macro_f1.pdf
                ├── convergence_macro_f1.png
                └── convergence_macro_f1_source.csv
```

## 6. Generated tables

### Performance

```text
Method
Macro-F1 ↑
Accuracy ↑
Weighted-F1 ↑
```

### Scheduling mechanism

```text
Method
Train Full-Coverage Rate ↑
Final Macro-F1 ↑
```

`Train Full-Coverage Rate` 来自 `posthoc_coverage.csv`，用于观察更高真实 modality coverage 是否伴随更高分类性能。

### Target / speed

默认 target ratios：

```text
0.60 0.75 0.90
```

每个 formal unit：

```text
target = ratio × Oracle final metric
```

`Rounds` 是 convergence curve 首次达到 target 的 communication round；`Speedup vs Random` 是 Random reaching round / method reaching round。

### Discovery

来自 Stage2 `discovery.json`：

```text
Estimated q
ARI
NMI
Hungarian accuracy
```

## 7. Figure

`generate_figures.py` 默认画：

```text
x-axis = Communication Round
y-axis = Macro-F1
```

可通过 `METRIC` 改成 `accuracy` 或 `weighted_f1`。

## 8. Direct Python entry points

若只需要单个 dataset/B，可直接运行 Python script：

```bash
python mytools/paper-related/generate_tables.py \
  --results-root results \
  --dataset uci_har \
  --clients-per-modality 10 \
  --clients-per-round 2 \
  --fusion group_attention \
  --overwrite
```

```bash
python mytools/paper-related/generate_figures.py \
  --results-root results \
  --dataset uci_har \
  --clients-per-modality 10 \
  --clients-per-round 2 \
  --fusion group_attention \
  --metric macro_f1 \
  --overwrite
```

## 9. Expected run counts

完整 Stage3 formal-v3 sweep：

```text
uci_har  = 5 units × 3 B × 9 conditions = 135
mhealth  = 5 × 3 × 9 = 135
pamap2   = 8 × 3 × 9 = 216
iemocap  = 5 × 3 × 9 = 135
TOTAL    = 621
```

检查时建议限定当前 formal fusion：

```bash
find results/training -path '*/group_attention/seed_101/metrics_final.json' | wc -l
```

## 10. Files

```text
README.md
paper_result_utils.py
generate_tables.py
generate_figures.py
generate_package.sh
```
