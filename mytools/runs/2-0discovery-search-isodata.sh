#!/usr/bin/env bash
set -euo pipefail

# Development-only helper. Run after 2-1discovery-build-fingerprints.sh
# if ISODATA thresholds need to be recalibrated from current artifacts.

for dataset in uci_har mhealth pamap2 iemocap; do
  python tools/discovery/search_isodata.py \
    --dataset "$dataset" \
    --clients-per-modality 10 \
    --results-root results
done
