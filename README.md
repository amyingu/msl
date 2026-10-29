# MSL: unknown-modality multimodal split learning

This repository reproduces three paper contributions: client-modality discovery without a known modality count, predicted-cluster multimodal Split Learning, and event-level D2D compute offloading between already scheduled clients. D2D is a numerical edge-environment simulation, not remote PyTorch deployment.

## Setup and data

Use Python 3.10+ and install the PyTorch build appropriate for the host, then run `pip install -r requirements.txt`. Place licensed raw datasets under `data/raw/UCI-HAR`, `data/raw/MHEALTH`, `data/raw/PAMAP2`, and `data/raw/IEMOCAP`.

The repository has exactly three public commands:

```bash
python experiment/prepare.py
python experiment/train.py
python experiment/simulate.py
```

All paths are cross-platform. Normal training and timing simulation do not use CPU affinity, `taskset`, or `/proc`.

## 1. Prepare and discover modalities

```bash
python experiment/prepare.py --dataset uci_har --stage all --data-root data/raw --output-root outputs/formal
```

`prepare.py` creates fixed splits and clients, independently pretrains client encoders, extracts fingerprints, and produces ISODATA, KMeans-2/3/4, GMM+BIC, and Random audit artifacts under `outputs/formal/preparation/<dataset>/`. True modality is confined to dataset construction, paired-test representative selection, and clustering metrics. It is not used for discovery selection, server slots, scheduling, or D2D pairing.

Each prepared dataset contains only the artifacts consumed by later experiments: `dataset.pt`, `partition.json`, `formal_modality.csv`, `encoders/`, and the standardised pre-clustering `fingerprint.csv`.  `discovery/` contains the selected ISODATA parameters (`isodata.json`) and predicted assignments (`assignments.csv`).  PCA figures are generated later from the retained fingerprint and assignments.

## 2. Train real models

```bash
python experiment/train.py --dataset uci_har --method isodata --method random --method load_balance --method hdc --seed 101 --device auto --output-root outputs/formal
# Run the M=1,2,3 scheduling-scale ablation without overwriting M=1.
python experiment/train.py --dataset uci_har --clients-per-cluster 1 --clients-per-cluster 2 --clients-per-cluster 3 --device auto --output-root outputs/formal
```

Methods are `isodata`, `kmeans_2`, `kmeans_3`, `kmeans_4`, `gmm_bic`, `random`, `load_balance`, and `hdc`. Every neural method uses the same rotating, class-balanced weak-pair order. Clustered methods use stable predicted-cluster slots, lowest-client-ID compatible reference initialization, and within-cluster compatible encoder averaging every ten rounds. Random uses only the ISODATA-discovered count as its sampling budget and performs slot-free mean fusion. LB performs independent ragged-batch training with a non-zero integer workload proportional to each scheduled client's simulated CPU frequency; it has no class-count workload floor, while only its `n_k` prefix masks differ from the shared weak-pair construction. HDC performs independent training with static packed client encoders.

Formal CSVs are written to `outputs/formal/training/<dataset>/<method>/seed_<seed>.csv` with `round,accuracy,macro_f1,weighted_f1`. The matching `schedule_budget.csv` records each method's discovery source, Q-hat, clients-per-cluster, and clients-per-round. The main protocol schedules one client per predicted cluster. The scale ablation uses `--clients-per-cluster 1 --clients-per-cluster 2 --clients-per-cluster 3`; `M=2,3` results are isolated in `outputs/formal/scale/m{2,3}/training/`, while M=1 remains in `training/`. The reusable packed HDC encoding cache is preparation data at `outputs/formal/preparation/hdc/<dataset>/`; it is neither a baseline result nor a reported metric. Short runs are isolated below `outputs/formal/development/` and never treated as formal results.

## 3. Calibrate once, then simulate D2D

CPU Profile measurement is explicit and never runs during ordinary timing:

```bash
python experiment/simulate.py --stage profile --dataset uci_har --output-root outputs/formal
python experiment/simulate.py --stage timing --dataset uci_har --seed 101 --output-root outputs/formal
# Match all three completed training scales.
python experiment/simulate.py --dataset uci_har --seed 101 --clients-per-cluster 1 --clients-per-cluster 2 --clients-per-cluster 3 --output-root outputs/formal
```

The first command locally measures safe client stages, server work, and HDC encoding and freezes them under `outputs/<run>/profiles/`. It records CPU identity, single-thread settings, affinity, timing/frequency definitions, repetitions, model/data/checkpoint hashes, and per-file SHA256. It does not read historical training results or reconstruct costs from old summaries. Windows uses its processor registry frequency source; Linux uses `/proc/cpuinfo` only inside this explicit calibration path.

At timing startup the simulator rejects changed hashes, incompatible legal stages, input shapes, dtypes, parameter or buffer layouts, activation sizes, discovered slot count, or incomplete rows. A missing Profile is an error. Re-profile only after a material change to architecture, legal cuts, input shape/sequence handling, dtype/execution path, reference processor/threading, or measurement definition - not after a seed, radio, checkpoint with the same computation graph, or simulated-frequency change.

The simulation uses:

```text
T_compute = cycles_per_sample * actual_samples / simulated_frequency_hz
T_transmit = 8 * transferred_bytes / link_rate_bps
```

This is a modeling assumption: effective work is calibrated on one reference processor, while heterogeneous edge clients are represented mainly by frozen 0.3-2.0 GHz frequencies. It is not a claim that every physical terminal was measured.

Frozen defaults are a 4 m D2D radius, 60 GHz carrier, 2.16 GHz D2D bandwidth, 400 MHz uplink/downlink server FDMA, Rayleigh fading, and 0.3-2.0 GHz CPUs. 400 MHz is an allowed 5G NR FR2 channel bandwidth and 2.16 GHz is one IEEE 802.11ad 60-GHz channel; these high-throughput links intentionally make the heterogeneous client compute clock the primary source of synchronous delay rather than removing communication from the event clock. The simulator still charges every activation, state/buffer, gradient, and metadata transmission. See [3GPP TS 38.104](https://www.etsi.org/deliver/etsi_ts/138100_138199/138104/16.04.00_60/ts_138104v160400p.pdf) and [IEEE 802.11ad](https://standards.ieee.org/ieee/802.11ad/4527/). Sensitivity parameters can be overridden explicitly:

```bash
python experiment/simulate.py --dataset uci_har --seed 101 --cpu-min-ghz 0.5 --cpu-max-ghz 1.8 --d2d-bandwidth-ghz 0.8
```

Each accepted Owner/Helper/Cut must strictly reduce recomputed complete-round synchronization time. Timing includes Owner prefix, Helper's own task, cut activation, suffix parameters and buffers, suffix output upload, server gradient, Helper suffix backward, cut gradient, suffix parameter gradients, updated buffers, fixed protocol metadata, Owner prefix backward, and one Owner AdamW update. Optimizer state is never transferred. Legal cuts are only after Conv/GRU/Pool or GRU/Pool according to architecture.

Outputs under `outputs/formal/d2d/<dataset>/seed_<seed>/` contain four CSV curves: `ours_no_d2d.csv`, `ours_d2d.csv`, `load_balance.csv`, and `hdc.csv`, plus `ours_d2d_pairings.csv` with the accepted Owner/Helper/Cut records and byte accounting. `--clients-per-cluster 2` and `3` place the corresponding curves under `scale/m2/d2d/` and `scale/m3/d2d/`. Curves contain per-evaluation-window and cumulative time. Both Ours curves use the same ISODATA CSV and therefore have identical classification values. HDC records offline R0 encoding in its cumulative time.

## Windows development and Linux formal runs

```bash
python experiment/train.py --dataset uci_har --method isodata --method random --method load_balance --method hdc --seed 101 --rounds 2 --eval-every 1 --device cpu --output-root outputs/formal
python experiment/simulate.py --dataset uci_har --seed 101 --rounds 2 --eval-every 1 --output-root outputs/formal
python -m msl.d2d.validation
```

Windows short runs and previous artifacts are development evidence only. After tests pass and the Git revision is frozen, deploy that revision to Linux, prepare from raw data, run all 96 real training jobs, then generate 48 policy timing curves. Never feed historical JSON curves or old development CSVs into a new formal run.

Code ownership is direct: `msl/discovery/` implements discovery; `msl/split_learning/` implements predicted-cluster training; `msl/baselines/` contains LB/HDC; `msl/d2d/` contains Profile calibration, legal cuts, offload execution, radio physics, and event clocks; `msl/evaluation/` validates and summarizes CSV outputs.
