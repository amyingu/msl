#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_root"

conda_env="${MSL_CONDA_ENV:-msl}"
workers="${MSL_WORKERS:-4}"
device="${MSL_DEVICE:-cuda}"
results_root="${MSL_RESULTS_ROOT:-local/results}"

echo "[1/3] Preparing datasets and frozen client partitions"
conda run --no-capture-output -n "$conda_env" \
  python scripts/prepare_data.py \
  --results-root "$results_root" \
  --device "$device"

echo "[2/3] Running discovery and scheduling experiments"
conda run --no-capture-output -n "$conda_env" \
  python scripts/run_scheduling.py \
  --results-root "$results_root" \
  --workers "$workers" \
  --device "$device"

echo "[3/3] Running D2D experiments"
conda run --no-capture-output -n "$conda_env" \
  python scripts/run_d2d.py \
  --results-root "$results_root" \
  --workers "$workers" \
  --device "$device"

echo "Formal reproduction completed: $results_root"
