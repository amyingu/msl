#!/usr/bin/env bash
set -euo pipefail

# Stage3-only dataset runner. Stage1 partition and Stage2 discovery artifacts
# must already exist under RESULTS_ROOT.
mkdir -p mytools/runs/logs

RESULTS_ROOT="${RESULTS_ROOT:-results}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$RESULTS_ROOT}"
DEVICE="${DEVICE:-auto}"
export RESULTS_ROOT OUTPUT_ROOT DEVICE

nohup bash -lc '
set -euo pipefail
METHODS="isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic"
for i in {01..05}; do
  for m in 4 2 3; do
    python experiments/training/train.py --dataset uci_har --clients-per-modality 10 --unit repeat_$i --scheduler random --clients-per-round $m --seed 101 --eval-every 5 --device "$DEVICE" --results-root "$RESULTS_ROOT" --output-root "$OUTPUT_ROOT"
    for j in $METHODS; do python experiments/training/train.py --dataset uci_har --clients-per-modality 10 --unit repeat_$i --scheduler ours --discovery-method $j --clients-per-round $m --seed 101 --eval-every 5 --device "$DEVICE" --results-root "$RESULTS_ROOT" --output-root "$OUTPUT_ROOT"; done
    python experiments/training/train.py --dataset uci_har --clients-per-modality 10 --unit repeat_$i --scheduler oracle --clients-per-round $m --seed 101 --eval-every 5 --device "$DEVICE" --results-root "$RESULTS_ROOT" --output-root "$OUTPUT_ROOT"
  done
done
' > mytools/runs/logs/uci_har.nohup.log 2>&1 &

echo "uci_har Stage3 nohup started: pid=$! log=mytools/runs/logs/uci_har.nohup.log"
