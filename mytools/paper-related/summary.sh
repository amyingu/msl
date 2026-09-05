#!/usr/bin/env bash
set -euo pipefail

METHODS="random ours_isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic oracle"

run_dataset() {
  local dataset="$1" budgets="$2"
  for i in $budgets; do
    python mytools/paper-related/summary.py \
      --dataset "$dataset" \
      --clients-per-modality 10 \
      --clients-per-round "$i" \
      --fusion group_attention \
      --methods $METHODS \
      --overwrite
  done
}

run_dataset uci_har "2 3 4"
run_dataset mhealth "4 5 8"
run_dataset pamap2 "3 4 6"
run_dataset iemocap "3 4 6"
