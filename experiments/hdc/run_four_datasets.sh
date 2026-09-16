#!/usr/bin/env bash
set -euo pipefail

# Uses the server's existing msl environment; completed matching runs are skipped.
conda run --no-capture-output -n msl python experiments/hdc/select_modality.py \
  --device "${DEVICE:-cuda}" \
  --results-root "${RESULTS_ROOT:-results}" \
  --output-root "${OUTPUT_ROOT:-results-hdc/modality-aware-v3}"
conda run --no-capture-output -n msl python experiments/hdc/run_matrix.py \
  --device "${DEVICE:-cuda}" \
  --results-root "${RESULTS_ROOT:-results}" \
  --representation modality --output-root "${OUTPUT_ROOT:-results-hdc/modality-aware-v3}"
conda run --no-capture-output -n msl env PYTHONPATH=src python -m MSL.hdc.analysis \
  --modality-hd --output-root "${OUTPUT_ROOT:-results-hdc/modality-aware-v3}"
