# No-D2D Paper Result Post-Processing

本目录用于 `V3ex/formal-nod2d` 正式 No-D2D 结果后处理。脚本只读取 frozen artifacts，不运行 partition、discovery 或 training。

完整 Stage3 协议见项目根目录 `FORMAL_STAGE3_PROTOCOL.md`。

## 1. Frozen Stage3 settings

```text
fusion              = group_attention
training rounds     = 200
steps per round     = 1
optimizer updates   = 200
seed                 = 101
eval every           = 5 rounds
convergence panels   = 1
final panels         = 5
primary metric       = macro_f1
Stage3 loss          = unweighted CE
```

正式 B：

```text
uci_har : 2 3 4   (main B=2)
mhealth : 4 5 8   (main B=4)
pamap2  : 3 4 6   (main B=3)
iemocap : 3 4 6   (main B=3)
```

训练类汇总脚本支持：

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

其中聚类方法自动映射到 `ours_<method>` artifact。论文显示名使用 `RandomSL`、`Ours-ISODATA`、`Oracle-Modality` 等。

论文表格中的跨 fold/repeat 汇总统一显示为 `mean±std`（真正的 `±` 字符）。`metrics_final.json` 内部的 `*_std` 是 5 个 final panels 之间的诊断性波动；paper-related 脚本重新从各独立 fold/repeat 的 run-level mean 计算论文层面的 mean±std。

## 2. Artifact path

```text
results/training/<dataset>/clients_per_modality_<N>/B<B>/<unit>/<condition>/group_attention/seed_101/
```

训练类后处理默认输出：

```text
mytools/paper-related/paper_results/<dataset>/clients-per-modality-<N>/B<B>/<script_name>/
```

## 3. convergence.py

```bash
python mytools/paper-related/convergence.py \
  --dataset mhealth \
  --clients-per-modality 10 \
  --clients-per-round 4 \
  --methods random ours_isodata oracle \
  --metric macro_f1 \
  --no-std-band \
  --overwrite
```

`--fusion` 可省略，正式值固定为 `group_attention`。批量脚本默认只画主比较 `RandomSL / Ours-ISODATA / Oracle-Modality`，避免 9 条曲线过度拥挤。

批量：

```bash
bash mytools/paper-related/convergence.sh
```

## 4. discovery.py

Discovery 与 B/fusion 无关，自动汇总全部 7 个 discovery methods：

```bash
python mytools/paper-related/discovery.py \
  --dataset mhealth \
  --clients-per-modality 10 \
  --overwrite
```

批量：

```bash
bash mytools/paper-related/discovery.sh
```

## 5. target.py

```bash
python mytools/paper-related/target.py \
  --dataset mhealth \
  --clients-per-modality 10 \
  --clients-per-round 4 \
  --methods random ours_isodata oracle \
  --metric macro_f1 \
  --target-ratios 0.6 0.75 0.9 \
  --overwrite
```

批量脚本默认只输出主比较 `RandomSL / Ours-ISODATA / Oracle-Modality`。

批量：

```bash
bash mytools/paper-related/target.sh
```

## 6. summary.py

```bash
python mytools/paper-related/summary.py \
  --dataset mhealth \
  --clients-per-modality 10 \
  --clients-per-round 4 \
  --methods random ours_isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic oracle \
  --overwrite
```

汇总 `metrics_final.json` 与 `posthoc_coverage.csv`。Macro-F1 为主指标。批量 `summary.sh` 默认汇总全部正式方法，而不是只汇总三个主比较方法。

批量：

```bash
bash mytools/paper-related/summary.sh
```
