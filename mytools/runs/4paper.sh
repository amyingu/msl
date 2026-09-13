#!/usr/bin/env bash
set -euo pipefail

# 从已有 Stage2/Stage3 结果生成论文表格与曲线，输出到 results/training/paper-results。
RESULTS_ROOT="${RESULTS_ROOT:-results}"
export RESULTS_ROOT
export CLIENTS_PER_MODALITY="${CLIENTS_PER_MODALITY:-10}"
export METRIC="${METRIC:-macro_f1}"
export STD_BAND="${STD_BAND:-0}"
export OVERWRITE="${OVERWRITE:-0}"
export TARGET_RATIOS="${TARGET_RATIOS:-0.60 0.75 0.90}"
export METHODS="${METHODS:-random ours_isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic oracle}"

bash mytools/paper-related/generate_package.sh
