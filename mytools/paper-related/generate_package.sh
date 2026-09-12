#!/usr/bin/env bash
set -euo pipefail

# Generate paper tables/figures from frozen Stage3 group_attention results.
# Reads results/partition, results/discovery, results/training-server-fusion; writes results/paper-results.

RESULTS_ROOT="${RESULTS_ROOT:-results}"
CLIENTS_PER_MODALITY="${CLIENTS_PER_MODALITY:-10}"
METRIC="${METRIC:-macro_f1}"
STD_BAND="${STD_BAND:-0}"
OVERWRITE="${OVERWRITE:-0}"
TARGET_RATIOS="${TARGET_RATIOS:-0.60 0.75 0.90}"
# Target table uses budget earliness vs Oracle peak, not speedup vs Random.
METHODS="${METHODS:-random ours_isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic oracle}"

run_one() {
  local dataset="$1" b="$2"
  local common=(
    --results-root "$RESULTS_ROOT"
    --dataset "$dataset"
    --clients-per-modality "$CLIENTS_PER_MODALITY"
    --clients-per-round "$b"
    --fusion group_attention
    --methods $METHODS
  )

  if [[ "$OVERWRITE" == "1" ]]; then
    common+=(--overwrite)
  fi

  python mytools/paper-related/generate_tables.py \
    "${common[@]}" \
    --target-metric "$METRIC" \
    --target-ratios $TARGET_RATIOS

  local figure_args=(
    "${common[@]}"
    --metric "$METRIC"
  )
  if [[ "$STD_BAND" == "1" ]]; then
    figure_args+=(--std-band)
  fi

  python mytools/paper-related/generate_figures.py "${figure_args[@]}"
  echo "PAPER_PACKAGE = READY dataset=$dataset B=$b"
}

# Keep the same explicit shell-loop style as mytools/runs/3training.sh.
for b in 2 3 4; do
  run_one uci_har "$b"
done

for b in 4 5 8; do
  run_one mhealth "$b"
done

for b in 3 4 6; do
  run_one pamap2 "$b"
done

for b in 3 4 6; do
  run_one iemocap "$b"
done

echo "ALL_PAPER_PACKAGES = READY"
echo "results_root=$RESULTS_ROOT"
echo "paper_root=$RESULTS_ROOT/paper-results"
