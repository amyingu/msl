#!/usr/bin/env bash
set -euo pipefail

mkdir -p mytools/runs/logs

nohup bash -lc '
set -euo pipefail

for i in {01..05}; do
  python experiments/partition/build.py \
    --dataset uci_har \
    --clients-per-modality 10 \
    --unit repeat_$i \
    --results-root results
done

for i in {01..05}; do
  python experiments/discovery/build_fingerprints.py \
    --dataset uci_har \
    --clients-per-modality 10 \
    --unit repeat_$i \
    --results-root results
done

for i in {01..05}; do
  for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
    python experiments/discovery/discover.py \
      --dataset uci_har \
      --clients-per-modality 10 \
      --unit repeat_$i \
      --method $j \
      --results-root results
  done
done

for i in {01..05}; do
  for m in 4 2 3; do
    for k in mean attention deepsets set_transformer; do
      python experiments/training/train.py --dataset uci_har --clients-per-modality 10 --unit repeat_$i --scheduler oracle --fusion $k --clients-per-round $m --seed 101 --eval-every 5 --device auto --results-root results
      python experiments/training/train.py --dataset uci_har --clients-per-modality 10 --unit repeat_$i --scheduler random --fusion $k --clients-per-round $m --seed 101 --eval-every 5 --device auto --results-root results
    done
    for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
      for k in mean attention deepsets set_transformer; do
        python experiments/training/train.py --dataset uci_har --clients-per-modality 10 --unit repeat_$i --scheduler ours --discovery-method $j --fusion $k --clients-per-round $m --seed 101 --eval-every 5 --device auto --results-root results
      done
    done
  done
done
' > mytools/runs/logs/uci_har.nohup.log 2>&1 &
