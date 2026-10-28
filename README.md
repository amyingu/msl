# MSL: unknown-modality multimodal split learning

This repository reproduces the paper's three contributions from raw data:
unsupervised client-modality discovery, predicted-cluster split learning, and
event-level D2D offloading simulation. It deliberately has three commands,
not an experiment platform.

## Install and reproduce

Use Python 3.10+ and install the dependencies (choose the PyTorch wheel that
matches the host first if CUDA is required).

```bash
pip install -r requirements.txt
python experiment/prepare.py
python experiment/train.py
python experiment/simulate.py
```

Place raw licensed data in `data/raw/UCI-HAR`, `data/raw/MHEALTH/`,
`data/raw/PAMAP2/`, and `data/raw/IEMOCAP/`. IEMOCAP needs the official
release. Defaults are the paper matrix: four datasets, seeds 101/202/303, 200
rounds, R0/R10/.../R200 evaluation. Outputs go to `outputs/formal/`.

`experiment/prepare.py` creates `outputs/formal/data/<dataset>/`: fixed data splits and
client allocation, pretrained encoders, fingerprints, ISODATA/KMeans/GMM
assignments, and ARI/NMI audit. It is the only command accessing raw data.

```bash
python experiment/prepare.py --dataset uci_har --stage all --data-root data/raw --output-root outputs/my_run
```

`experiment/train.py` consumes prepared artifacts and writes checked CSVs below
`outputs/formal/metrics/`. Methods are `isodata`, `kmeans_2`, `kmeans_3`,
`kmeans_4`, `gmm_bic`, `random`, `load_balance`, and `hdc`.

```bash
python experiment/train.py --dataset uci_har --method isodata --seed 101 --rounds 200 --device cuda --output-root outputs/my_run
```

Clustered methods schedule one client per predicted cluster, use stable
predicted-cluster fusion, copy the lowest-ID compatible encoder state at D,
and synchronize compatible floating encoder tensors every ten rounds. Random
uses only the ISODATA cluster count as its scheduling budget and uses slot-free
mean fusion. Real modality labels are never used for server grouping,
scheduling, or D2D decisions.

`experiment/simulate.py` builds traceable CPU stage/server/HDC profiles, then joins the
ISODATA, LB and HDC metric CSVs with the event clock. It writes four curves per
seed below `outputs/formal/timing/`: `ours_no_d2d`, `ours_d2d`,
`load_balance`, and `hdc`. Ours curves share exactly the same classification
rows; HDC R0 includes offline encoding time.

```bash
python experiment/simulate.py --stage profiles --output-root outputs/my_run
python experiment/simulate.py --stage timing --dataset uci_har --seed 101 --output-root outputs/my_run
```

CPU repetition parameters and non-default `--rounds`/`--eval-every` are stored
in command manifests. Non-default round settings use `nonformal/`, never the
formal results. Missing upstream artifacts cause a direct error; commands never
silently run one another.

Code follows the paper: `msl/discovery/` contains fingerprints and clustering;
`msl/split_learning/` contains predicted-cluster fusion, scheduling, D
initialization and aggregation; `msl/d2d/` contains profiles, radio world,
legal cuts, offload protocol, and event clock. `msl/baselines/` only contains
LB and static HDC; `msl/evaluation/` writes validated CSVs and paper figures.
