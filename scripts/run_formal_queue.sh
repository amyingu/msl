#!/usr/bin/env bash
# Neural + HDC on one GPU with 4 workers, then CPU D2D profiling.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ -n "${CONDA_PREFIX:-}" && "$(basename "$CONDA_PREFIX")" != "msl" ]]; then
  echo "activate conda env msl first" >&2
  exit 1
fi
export PYTHONPATH="$ROOT/src"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
WORKERS="${WORKERS:-4}"
mkdir -p "$ROOT/logs"
echo "QUEUE start $(date -Iseconds) device=${CUDA_VISIBLE_DEVICES} workers=${WORKERS}"

python scripts/run_experiment.py --dataset all --phase prepare --device cuda:0
python scripts/run_experiment.py --dataset all --phase search
python scripts/run_experiment.py --dataset all --phase discover
python scripts/run_parallel.py --kind neural --workers "$WORKERS" --device cuda:0
python scripts/run_experiment.py --phase summarize
echo "QUEUE neural done $(date -Iseconds)"

python scripts/run_hdc.py --dataset all --phase select --device cuda:0
python scripts/run_parallel.py --kind hdc --workers "$WORKERS" --device cuda:0
python scripts/run_hdc.py --dataset all --phase summarize
echo "QUEUE hdc done $(date -Iseconds)"

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m msl.d2d.profiling.profile_encoders --all --cpu-id 0 --monitor-cpu-id 1
echo "QUEUE d2d profiling done $(date -Iseconds)"
echo QUEUE_DONE
