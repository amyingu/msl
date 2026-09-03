#!/usr/bin/env bash
set -euo pipefail

run_dataset() {
  local dataset="$1" budgets="$2"
  for i in $budgets; do
    python mytools/paper-related/target.py \
      --dataset "$dataset" \
      --clients-per-modality 10 \
      --clients-per-round "$i" \
      --fusion group_attention \
      --methods random ours_isodata oracle \
      --metric macro_f1 \
      --target-ratios 0.60 0.75 0.90 \
      --overwrite
  done
}

run_dataset uci_har "2 3 4"
run_dataset mhealth "4 5 8"
run_dataset pamap2 "3 4 6"
run_dataset iemocap "3 4 6"
