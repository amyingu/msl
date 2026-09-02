#!/usr/bin/env bash
set -euo pipefail

# Start dataset-level nohup scripts in order, with at most two datasets running.
# Dataset scripts keep their own internal serial order.

DATASETS=(uci_har pamap2 mhealth iemocap)
MAX_PARALLEL=2
POLL_SECONDS=60

script_for_dataset() {
  case "$1" in
    uci_har) printf '%s\n' "mytools/runs/nohup-datasets/uci_har.sh" ;;
    pamap2) printf '%s\n' "mytools/runs/nohup-datasets/pamap2.sh" ;;
    mhealth) printf '%s\n' "mytools/runs/nohup-datasets/mhealth.sh" ;;
    iemocap) printf '%s\n' "mytools/runs/nohup-datasets/iemocap.sh" ;;
    *) return 1 ;;
  esac
}

log_for_dataset() {
  printf 'mytools/runs/logs/%s.nohup.log\n' "$1"
}

matching_pids() {
  local dataset="$1"
  pgrep -u "$(id -u)" -f "bash -lc.*--dataset ${dataset}" || true
}

contains_pid() {
  local needle="$1"
  shift
  local pid
  for pid in "$@"; do
    [[ "$pid" == "$needle" ]] && return 0
  done
  return 1
}

launch_dataset() {
  local dataset="$1"
  local script
  script="$(script_for_dataset "$dataset")"
  if [[ ! -f "$script" ]]; then
    echo "missing dataset script: $script" >&2
    exit 1
  fi

  mapfile -t before < <(matching_pids "$dataset" | sort -n)
  echo "[$(date '+%F %T')] launch $dataset via $script" >&2
  bash "$script"
  sleep 2
  mapfile -t after < <(matching_pids "$dataset" | sort -n)

  local pid
  for pid in "${after[@]}"; do
    if ! contains_pid "$pid" "${before[@]}"; then
      printf '%s\n' "$pid"
      return 0
    fi
  done

  echo "failed to detect nohup pid for $dataset; check $(log_for_dataset "$dataset")" >&2
  exit 1
}

active_count() {
  local count=0
  local dataset
  for dataset in "${DATASETS[@]}"; do
    if [[ -n "${ACTIVE_PIDS[$dataset]:-}" ]]; then
      count=$((count + 1))
    fi
  done
  printf '%s\n' "$count"
}

declare -A ACTIVE_PIDS=()
next_index=0

while (( next_index < ${#DATASETS[@]} )) || (( $(active_count) > 0 )); do
  while (( next_index < ${#DATASETS[@]} )) && (( $(active_count) < MAX_PARALLEL )); do
    dataset="${DATASETS[$next_index]}"
    pid="$(launch_dataset "$dataset")"
    ACTIVE_PIDS["$dataset"]="$pid"
    echo "[$(date '+%F %T')] active $dataset pid=$pid log=$(log_for_dataset "$dataset")"
    next_index=$((next_index + 1))
  done

  sleep "$POLL_SECONDS"

  for dataset in "${DATASETS[@]}"; do
    pid="${ACTIVE_PIDS[$dataset]:-}"
    if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
      echo "[$(date '+%F %T')] complete $dataset pid=$pid"
      unset "ACTIVE_PIDS[$dataset]"
    fi
  done
done

echo "[$(date '+%F %T')] all dataset scripts complete"
