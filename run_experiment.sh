#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_root"

conda_env="${MSL_CONDA_ENV:-msl}"
workers="${MSL_WORKERS:-1}"
device="${MSL_DEVICE:-cuda}"
run_root="${MSL_RUN_ROOT:-runs/$(date +%Y%m%d_%H%M%S)}"

exec conda run --no-capture-output -n "$conda_env" python scripts/run_reproduction.py \
  --run-root "$run_root" --stage all --device "$device" --workers "$workers"
