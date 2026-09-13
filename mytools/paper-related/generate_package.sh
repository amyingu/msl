#!/usr/bin/env bash
set -euo pipefail

# Generate paper tables/figures from frozen Stage3 group_attention results.
# Reads results/partition, results/discovery, results/training/original-results;
# writes results/training/paper-results and results/training/实验结果.md.

RESULTS_ROOT="${RESULTS_ROOT:-results}"
CLIENTS_PER_MODALITY="${CLIENTS_PER_MODALITY:-10}"
METRIC="${METRIC:-macro_f1}"
STD_BAND="${STD_BAND:-0}"
OVERWRITE="${OVERWRITE:-0}"
TARGET_RATIOS="${TARGET_RATIOS:-0.60 0.75 0.90}"
# Target table uses budget earliness vs Oracle peak, not speedup vs Random.
METHODS="${METHODS:-random ours_isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic oracle}"

true_k_for() {
  case "$1" in
    uci_har) echo 2 ;;
    mhealth) echo 4 ;;
    pamap2) echo 3 ;;
    iemocap) echo 3 ;;
    *)
      echo "unknown dataset: $1" >&2
      exit 1
      ;;
  esac
}

exclude_true_k_methods() {
  local dataset="$1"
  local true_k
  true_k="$(true_k_for "$dataset")"
  local methods=()
  local method
  for method in $METHODS; do
    if [[ "$method" != "kmeans_${true_k}" ]]; then
      methods+=("$method")
    fi
  done
  echo "${methods[*]}"
}

run_figures() {
  local methods="$1"
  shift
  local figure_args=("$@")
  figure_args+=(--methods $methods --metric "$METRIC")
  if [[ "$STD_BAND" == "1" ]]; then
    figure_args+=(--std-band)
  fi
  python mytools/paper-related/generate_figures.py "${figure_args[@]}"
}

run_one() {
  local dataset="$1" b="$2"
  local common=(
    --results-root "$RESULTS_ROOT"
    --dataset "$dataset"
    --clients-per-modality "$CLIENTS_PER_MODALITY"
    --clients-per-round "$b"
    --fusion group_attention
  )

  if [[ "$OVERWRITE" == "1" ]]; then
    common+=(--overwrite)
  fi

  python mytools/paper-related/generate_tables.py \
    "${common[@]}" \
    --methods $METHODS \
    --target-metric "$METRIC" \
    --target-ratios $TARGET_RATIOS

  run_figures "$METHODS" "${common[@]}"

  local variant_common=(
    --results-root "$RESULTS_ROOT"
    --dataset "$dataset"
    --clients-per-modality "$CLIENTS_PER_MODALITY"
    --clients-per-round "$b"
    --fusion group_attention
  )
  if [[ "$OVERWRITE" == "1" ]]; then
    variant_common+=(--overwrite)
  fi

  local exclude_methods
  exclude_methods="$(exclude_true_k_methods "$dataset")"
  run_figures "$exclude_methods" "${variant_common[@]}" \
    --output-root "$RESULTS_ROOT/training/paper-results/exclude-true-k/$dataset/clients_per_modality_${CLIENTS_PER_MODALITY}/B${b}/figures"
  run_figures "random ours_isodata oracle" "${variant_common[@]}" \
    --output-root "$RESULTS_ROOT/training/paper-results/one-k/$dataset/clients_per_modality_${CLIENTS_PER_MODALITY}/B${b}/figures"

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

report_args=(--results-root "$RESULTS_ROOT" --clients-per-modality "$CLIENTS_PER_MODALITY")
if [[ "$OVERWRITE" == "1" ]]; then
  report_args+=(--overwrite)
fi
python mytools/paper-related/write_experiment_report.py "${report_args[@]}"

echo "ALL_PAPER_PACKAGES = READY"
echo "results_root=$RESULTS_ROOT"
echo "paper_root=$RESULTS_ROOT/training/paper-results"
