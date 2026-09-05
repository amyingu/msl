#!/usr/bin/env bash
set -euo pipefail

DATASET=""
CLIENTS_PER_MODALITY=10
B=""
METRIC="macro_f1"
STD_BAND=0
OVERWRITE=0
RESULTS_ROOT="results"
METHODS=()
TARGET_RATIOS=(0.60 0.75 0.90)

usage() {
  cat <<'EOF'
Usage:
  bash mytools/paper-related/generate_package.sh \
    --dataset <uci_har|mhealth|pamap2|iemocap> \
    --clients-per-round <B> \
    [--clients-per-modality 10] \
    [--methods random ours_isodata ... oracle] \
    [--metric macro_f1] \
    [--target-ratios 0.60 0.75 0.90] \
    [--std-band] \
    [--results-root results] \
    [--overwrite]

If --methods is omitted, all nine formal Stage3 methods are used.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset)
      DATASET="$2"; shift 2 ;;
    --clients-per-modality)
      CLIENTS_PER_MODALITY="$2"; shift 2 ;;
    --clients-per-round)
      B="$2"; shift 2 ;;
    --metric)
      METRIC="$2"; shift 2 ;;
    --results-root)
      RESULTS_ROOT="$2"; shift 2 ;;
    --std-band)
      STD_BAND=1; shift ;;
    --overwrite)
      OVERWRITE=1; shift ;;
    --methods)
      shift
      METHODS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do METHODS+=("$1"); shift; done ;;
    --target-ratios)
      shift
      TARGET_RATIOS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do TARGET_RATIOS+=("$1"); shift; done ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if [[ -z "$DATASET" || -z "$B" ]]; then
  usage >&2
  exit 2
fi

COMMON=(
  --results-root "$RESULTS_ROOT"
  --dataset "$DATASET"
  --clients-per-modality "$CLIENTS_PER_MODALITY"
  --clients-per-round "$B"
)

if (( OVERWRITE )); then
  COMMON+=(--overwrite)
fi

METHOD_ARGS=()
if (( ${#METHODS[@]} > 0 )); then
  METHOD_ARGS=(--methods "${METHODS[@]}")
fi

python mytools/paper-related/generate_tables.py \
  "${COMMON[@]}" \
  "${METHOD_ARGS[@]}" \
  --target-metric "$METRIC" \
  --target-ratios "${TARGET_RATIOS[@]}"

FIGURE_ARGS=(
  "${COMMON[@]}"
  "${METHOD_ARGS[@]}"
  --metric "$METRIC"
)
if (( STD_BAND )); then
  FIGURE_ARGS+=(--std-band)
fi

python mytools/paper-related/generate_figures.py "${FIGURE_ARGS[@]}"

echo "PAPER_PACKAGE = READY"
echo "dataset=$DATASET B=$B"
echo "root=mytools/paper-related/paper_results/$DATASET/clients-per-modality-$CLIENTS_PER_MODALITY/B$B"
