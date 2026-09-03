#!/usr/bin/env bash
set -euo pipefail

mkdir -p mytools/runs/logs

nohup bash -lc '
set -euo pipefail
METHODS="isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic"
for i in {01..05}; do
  python experiments/partition/build.py --dataset uci_har --clients-per-modality 10 --unit repeat_$i --results-root results
  python experiments/discovery/build_fingerprints.py --dataset uci_har --clients-per-modality 10 --unit repeat_$i --results-root results
  for j in $METHODS; do python experiments/discovery/discover.py --dataset uci_har --clients-per-modality 10 --unit repeat_$i --method $j --results-root results; done
done
for i in {01..05}; do
  for m in 4 2 3; do
    python experiments/training/train.py --dataset uci_har --clients-per-modality 10 --unit repeat_$i --scheduler random --clients-per-round $m --seed 101 --eval-every 5 --device auto --results-root results
    for j in $METHODS; do python experiments/training/train.py --dataset uci_har --clients-per-modality 10 --unit repeat_$i --scheduler ours --discovery-method $j --clients-per-round $m --seed 101 --eval-every 5 --device auto --results-root results; done
    python experiments/training/train.py --dataset uci_har --clients-per-modality 10 --unit repeat_$i --scheduler oracle --clients-per-round $m --seed 101 --eval-every 5 --device auto --results-root results
  done
done
' > mytools/runs/logs/uci_har.nohup.log 2>&1 &
