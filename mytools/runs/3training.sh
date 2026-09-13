#!/usr/bin/env bash
set -euo pipefail

# Stage3 formal No-D2D v3 training.
# Writes results/training/original-results/. Rename that tree before a new formal batch.
# Fusion is group_attention = prototype conditioning -> within-group
# attention -> across-group attention.
# Frozen formal budget: global_rounds=200, steps_per_round=1, eval at pre-train round 0 and every 5, seed=101.
# B sensitivity sets: uci_har={2,3,4}, mhealth={4,5,8}, pamap2/iemocap={3,4,6}.

RESULTS_ROOT="${RESULTS_ROOT:-results}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$RESULTS_ROOT}"
DEVICE="${DEVICE:-auto}"
METHODS="isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic"

run_one() {
  local dataset="$1" unit="$2" scheduler="$3" m="$4" method="${5:-}"
  local args=(
    python experiments/training/train.py
    --dataset "$dataset"
    --clients-per-modality 10
    --unit "$unit"
    --scheduler "$scheduler"
    --clients-per-round $m
    --seed 101
    --eval-every 5
    --device "$DEVICE"
    --results-root "$RESULTS_ROOT"
    --output-root "$OUTPUT_ROOT"
  )
  if [[ "$scheduler" == "ours" ]]; then
    args+=(--discovery-method "$method")
  fi
  "${args[@]}"
}

# uci_har
for i in {01..05}; do
  for m in 4 2 3; do
    run_one uci_har "repeat_$i" random "$m"
    for j in $METHODS; do run_one uci_har "repeat_$i" ours "$m" "$j"; done
    run_one uci_har "repeat_$i" oracle "$m"
  done
done

# mhealth
for i in {01..05}; do
  for m in 8 4 5; do
    run_one mhealth "fold_$i" random "$m"
    for j in $METHODS; do run_one mhealth "fold_$i" ours "$m" "$j"; done
    run_one mhealth "fold_$i" oracle "$m"
  done
done

# pamap2
for i in {01..08}; do
  for m in 6 3 4; do
    run_one pamap2 "fold_$i" random "$m"
    for j in $METHODS; do run_one pamap2 "fold_$i" ours "$m" "$j"; done
    run_one pamap2 "fold_$i" oracle "$m"
  done
done

# iemocap
for i in {01..05}; do
  for m in 6 3 4; do
    run_one iemocap "fold_$i" random "$m"
    for j in $METHODS; do run_one iemocap "fold_$i" ours "$m" "$j"; done
    run_one iemocap "fold_$i" oracle "$m"
  done
done
