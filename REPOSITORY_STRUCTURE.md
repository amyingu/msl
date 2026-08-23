# Repository Structure

This repository separates active implementation, experiment orchestration,
artifacts, and historical provenance.

## Active Implementation

- `src/MSL/partition/`: dataset protocol, client partition, and registry compatibility namespace.
- `src/MSL/discovery/`: modality discovery algorithms, fingerprints, clustering helpers, and metrics namespace.
- `src/MSL/training/`: split-learning training, binding, scheduling, evaluation, model, and convergence namespace.
- `src/MSL/d2d/`: reserved device-to-device stage namespace.

## Active Experiment Entry Points

- `experiments/partition/`: partition orchestration entrypoints.
- `experiments/discovery/`: discovery fingerprint building, evaluation, ISODATA calibration, and artifact entrypoints.
- `experiments/MSL/`: formal MSL training, evaluation, convergence, and artifact entrypoints.
- `experiments/baselines/`: active baseline wrappers such as `random_sl.py` and `kmeans_sl.py`.

## Results

Formal result roots are dataset-scoped:

- `results/uci_har/{partition,discovery,training,d2d}`
- `results/mhealth/{partition,discovery,training,d2d}`
- `results/pamap2/{partition,discovery,training,d2d}`
- `results/iemocap/{partition,discovery,training,d2d}`
- `results/paper/`

## Archive

`archive/` contains historical, diagnostic, deprecated, and supplementary
provenance. Formal experiments must never import from `archive`, read
`archive/`, or glob `archive/`.
