# MSL: unknown-modality multimodal split learning

[六数据集实验操作手册](experiment/weak_formal/RUNBOOK.md)覆盖完整重训、时间预算、评估间隔、换种子、读取 CSV、绘图和制表。

This branch contains the [ISODATA manuscript](paper/core/multimodal.pdf) and [experiment records](paper/core/README.md) in `paper/core/`. Run `make -C paper/core verify` to check all eight tables offline. The earlier manuscript remains in `paper/multimodal.tex`.

This repository implements three paper contributions: unknown-modality discovery from client fingerprints, predicted-cluster multimodal Split Learning, and event-clock D2D suffix offloading among clients selected in the same round. D2D is a numerical edge-environment simulation, not remote PyTorch deployment.

Frozen paper settings have one source of truth: `msl/config.py`. Formal runs use seeds 101/202/303, 200 rounds, evaluation at R0/R10/.../R200, AdamW, ten-client-per-real-modality partitions, and one client per predicted group in each main-protocol round.

The [optimization guide in Chinese](docs/优化版本说明.md) covers opt-in sensor grouping, IEMOCAP training and calibration, communication budgets, reproduction steps and the reference commit. These experiments leave the default training matrix unchanged.

The [sample alignment study](experiment/alignment/README.md) compares rotation and cycle matching on PAMAP2, DSADS and CREMA-D. It separates the effects of data partitioning, common-ID scheduling and cross-modal feature pairing.

## Install and raw data

Use Python 3.10 or newer. Install a PyTorch build compatible with the host (including CUDA when wanted), then install the dependencies:

```bash
pip install -r requirements.txt
```

Place licensed raw data at these locations:

```text
data/raw/UCI-HAR/
data/raw/MHEALTH/
data/raw/PAMAP2/
data/raw/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release/
```

IEMOCAP feature extraction runs during preparation and caches external feature models below `data/raw/IEMOCAP/model_cache/`. Raw data and generated results are ignored by Git.

Use an unused output directory for a new reproduction. Formal training and timing CSVs refuse to overwrite existing files. The examples use `outputs/formal`; replace it with a run-specific root when it already exists.

## Reproduce the main paper matrix

The default experiment uses three scripts. Run all four datasets in this order by omitting dataset, method and seed selections.

```bash
python experiment/prepare.py --data-root data/raw --output-root outputs/formal --device auto
python experiment/train.py --output-root outputs/formal --device auto
python experiment/simulate.py --stage profile --output-root outputs/formal
python experiment/simulate.py --stage timing --output-root outputs/formal
```

Later commands never invoke an earlier entry point or fabricate missing inputs.

The main protocol (`M1`) writes 96 training files at `outputs/formal/training/M1/<dataset>/<method>/seed_<seed>.csv`. `<dataset>` is `uci_har`, `mhealth`, `pamap2`, or `iemocap`; `<seed>` is 101, 202, or 303; and `<method>` is `isodata`, `kmeans_2`, `kmeans_3`, `kmeans_4`, `gmm_bic`, `random`, `load_balance`, or `hdc`. Each has `round,accuracy,macro_f1,weighted_f1` for 21 evaluation points.

Timing writes 48 strategy curves and 12 D2D event logs:

```text
outputs/formal/d2d/M1/<dataset>/seed_<seed>/ours_no_d2d.csv
outputs/formal/d2d/M1/<dataset>/seed_<seed>/ours_d2d.csv
outputs/formal/d2d/M1/<dataset>/seed_<seed>/load_balance.csv
outputs/formal/d2d/M1/<dataset>/seed_<seed>/hdc.csv
outputs/formal/d2d/M1/<dataset>/seed_<seed>/ours_d2d_pairings.csv
```

Strategy curves add `round_time_s,cumulative_time_s`. The two Ours files use the same ISODATA training CSV, so their classification values are identical. HDC charges offline packed encoding at R0.

## The three commands

### 1. `experiment/prepare.py`

```bash
python experiment/prepare.py --dataset uci_har --stage all --data-root data/raw --output-root outputs/formal --device auto
```

`--stage data` creates frozen holdouts and client assignments. `--stage discovery` requires that output and runs independent client pretraining, standardized fingerprints, ISODATA selection, KMeans-2/3/4, and GMM+BIC. `--stage all` is the default.

It writes `preparation/<dataset>/dataset.pt`, `partition.json`, `formal_modality.csv`, encoder checkpoints, `fingerprint.csv`, and `discovery/{assignments.csv,metrics.csv,isodata.json}`. In unknown-modality MSL, true modality is used for data construction, fixed complete-pair test representatives, and the independent clustering audit. Known-modality baselines and explicit video exclusion controls use modality labels. To append robust assignments to a prepared dataset, run the discovery stage with `--robust-discovery`. A fresh robust-only run creates just the robust assignments.

### 2. `experiment/train.py`

```bash
python experiment/train.py --dataset uci_har --method isodata --seed 101 --device auto --output-root outputs/formal
```

Clustered conditions use predicted-cluster slots, the lowest-ID structurally compatible encoder as R0 reference, and compatible floating-state averaging every ten rounds. A clustered server seed is invariant to method name when dataset, seed, partition, and slot count agree. `random` uses only the ISODATA-discovered count as its uniform sample budget; it has no cluster map, no aggregation, and slot-free mean fusion.

`load_balance` keeps ISODATA organization and the neural model but assigns a non-zero ragged prefix length proportional to simulated client CPU frequency. `hdc` uses the same ISODATA schedule with a static packed HDC encoder and trainable server; it does not imitate neural initialization or aggregation.

The optional scheduling-scale ablation writes separate `M2` and `M3` trees; it is not part of the 96-file main matrix:

```bash
python experiment/train.py --dataset uci_har --clients-per-cluster 1 --clients-per-cluster 2 --clients-per-cluster 3 --device auto --output-root outputs/formal
```

Each `M*` directory has `schedule_budget.csv` recording discovery source, predicted group count, clients per group, round budget, scheduler, and fusion.

#### Opt-in comparisons

The default training matrix and original timing suite are unchanged. Use a fresh result directory after changing preparation or model settings. For a short check using an existing preparation, run

```bash
src=outputs/formal/preparation
out=outputs/comparisons
python experiment/train.py --source-root "$src" --output-root "$out" --dataset uci_har \
  --method fedavg_lf --method cool_inspired --method mu_splitfed --method isodata \
  --seed 101 --rounds 10 --device auto
python experiment/simulate.py --stage profile --source-root "$src" --output-root "$out" --dataset uci_har
python experiment/simulate.py --compare-csfl-g --source-root "$src" --output-root "$out" \
  --dataset uci_har --seed 101 --rounds 10
```

Both federated methods use known modalities and the ISODATA count for the client budget in this comparison. The five-fold IEMOCAP trials use the robust group count for the FedAvg-LF budget. Both federated methods start from the lowest-ID encoder per modality and the same seeded local heads. Each local update uses a fresh AdamW optimizer. FedAvg-LF weights updates by training-set size within a modality and averages class probabilities at inference. COOL-inspired uses discrete capacity-constrained MOCS, equal within-group averaging and attention trained on four detached resamples per shared class. Missing modalities or disjoint labels skip fusion. MU-SplitFed reuses ISODATA scheduling and performs five server updates per upload with a single gradient return. JSON files beside the CSVs record round diagnostics.

The CSFL-G adaptation lets early finishers greedily maximize isolated pair savings over reachable partners and legal cuts. All pairs then share the event clock. After checking single-step CPU equivalence on prepared inputs for every modality and cut, the three execution policies share one ISODATA learning curve. Supply `--results-root` pointing to the training directory containing `M1` or reuse calibration with `--profile-root`. Each run in `d2d_csfl_g/M*/<dataset>/seed_<seed>/` includes three timed curves, `comparison.json` and `rounds.csv`. Use `round_s` in this last file for per-round statistics. Simulated times cover forward, server and backward work, excluding startup, scheduling overhead and periodic aggregation. Short runs use the development subtree. Omit both `--rounds` and `--seed` for the full protocol.

#### Paired encoder and scheduling ablation

Run the four M1 conditions on an existing preparation and summarize the final round.

```bash
python experiment/train.py --encoder-ablation --dataset uci_har --dataset mhealth --dataset pamap2 --device cuda --output-root outputs/formal
python -m msl.evaluation.encoder_ablation --results-root outputs/formal/ablations/encoder/M1
```

All four conditions share ISODATA groups, reference initialization, slot fusion and a budget equal to the number of predicted groups. `grouped` rotates one participant per group. `uniform` samples that budget across all clients without replacement, pooling repeated slots and zero-filling absent slots. The main `random` baseline uses a different fusion rule.

Within each schedule, `trainable` uses standard split learning and periodic aggregation. `frozen` trains only the server, fixing client weights and BatchNorm statistics with client Dropout and aggregation disabled. It uses features from the same batches and replays the server Dropout RNG state. The contrast measures the full fine-tuning protocol against fixed features.

Each pair writes two curves and a JSON audit under `ablations/encoder/M1/<dataset>/<grouped|uniform>/`. The summary reports percentages in `seed_results.csv` and `summary.csv`, and within-seed differences, means and sample standard deviations in percentage points in `paired_effects.csv`. When selecting a subset of seeds, pass the same `--seed` flags to the summary command. Use a fresh root after changing the preparation.

### 3. `experiment/simulate.py`

```bash
python experiment/simulate.py --stage profile --dataset uci_har --output-root outputs/formal
python experiment/simulate.py --stage timing --dataset uci_har --seed 101 --output-root outputs/formal
```

Profile calibration is explicit and reusable for fixed architectures and input shapes. It writes `profiles/manifest.json`, immutable measurements under `profiles/measurements/`, and anonymous client mappings under `profiles/simulation/`. Timing rejects missing, changed, or incompatible Profiles. Re-profile after a model, input, protocol, or calibration change, not after a seed or a simulated radio/CPU-frequency change.

Frozen timing uses 0.3–2.0 GHz simulated client CPUs, a 4 m D2D radius, 60 GHz/2.16 GHz D2D links, 400 MHz FDMA server uplink/downlink, and Rayleigh fading. It charges activation, suffix state/buffers, gradients, parameter-gradients, buffers, and protocol bytes. An Owner executes a legal non-empty prefix; a Helper completes its own forward/upload before helping. Greedy Owner–Helper/Cut choices are retained only when the recomputed complete round strictly improves. Owner AdamW state stays local and is updated once.

For a sensitivity study, explicitly isolate the output root:

```bash
python experiment/simulate.py --stage timing --dataset uci_har --seed 101 \
  --cpu-min-ghz 0.5 --cpu-max-ghz 1.8 --d2d-bandwidth-ghz 0.8 \
  --output-root outputs/sensitivity-cpu-radio
```

That root needs matching preparation, training, and Profile artifacts copied from a completed run; it is not a formal paper result. To time `M1`, `M2`, and `M3`, after generating matching training files, pass `--clients-per-cluster 1 --clients-per-cluster 2 --clients-per-cluster 3`.

## Validation and interpretation

```bash
python -m msl.d2d.validation
```

This numerical regression checks legal cuts, D2D suffix tensor/update equivalence, byte accounting, opaque compute reports, and rejection of non-improving complete rounds. Inspect `discovery/metrics.csv` for ARI/NMI and predicted cluster counts; use training and timing CSVs for cross-seed tables and curves. No ranking is hard-coded: ISODATA and D2D advantages are measured outcomes of the frozen data, models, and physical simulation.

Code ownership follows the three contributions: `msl/discovery/`, `msl/split_learning/`, `msl/baselines/`, and `msl/d2d/`. `msl/evaluation/` only validates and summarizes CSVs; it is not a fourth experiment entry point.
