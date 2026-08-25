3752400

#!/usr/bin/env bash
set -euo pipefail

mkdir -p log

run_task() {
    name="$1"
    shift

    echo "=================================================="
    echo "START: ${name}"
    echo "TIME : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "CMD  : $*"
    echo "LOG  : log/${name}.log"
    echo "=================================================="

    "$@" > "log/${name}.log" 2>&1

    echo "DONE : ${name} at $(date '+%Y-%m-%d %H:%M:%S')"
}

echo "Pipeline started at $(date '+%Y-%m-%d %H:%M:%S')"

# ==================================================
# 1. Dataset preprocessing
# ==================================================

run_task preprocessing_pamap2 \
    python tools/preprocessing/prepare_pamap2.py \
    --dataset-root ./local/datasets/PAMAP2

run_task preprocessing_iemocap \
    python tools/preprocessing/prepare_iemocap.py \
    --raw-root ./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release \
    --processed-root ./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1 \
    --cache-dir ./local/datasets/IEMOCAP/model_cache \
    --device auto


# ==================================================
# 2. Stage 1 partition
# ==================================================

for i in {01..05}; do
    run_task "partition_uci_har_repeat_${i}" \
        python experiments/partition/build.py \
        --dataset uci_har \
        --clients-per-modality 10 \
        --unit "repeat_${i}" \
        --results-root results
done

for i in {01..05}; do
    run_task "partition_mhealth_fold_${i}" \
        python experiments/partition/build.py \
        --dataset mhealth \
        --clients-per-modality 10 \
        --unit "fold_${i}" \
        --results-root results
done

for i in {01..08}; do
    run_task "partition_pamap2_fold_${i}" \
        python experiments/partition/build.py \
        --dataset pamap2 \
        --clients-per-modality 10 \
        --unit "fold_${i}" \
        --results-root results
done

for i in {01..05}; do
    run_task "partition_iemocap_fold_${i}" \
        python experiments/partition/build.py \
        --dataset iemocap \
        --clients-per-modality 10 \
        --unit "fold_${i}" \
        --results-root results
done


# ==================================================
# 3. Stage 2 fingerprint generation
#    Neural work: auto => CUDA if available
# ==================================================

for i in {01..05}; do
    run_task "fingerprint_uci_har_repeat_${i}" \
        python experiments/discovery/build_fingerprints.py \
        --dataset uci_har \
        --clients-per-modality 10 \
        --unit "repeat_${i}" \
        --results-root results
done

for i in {01..05}; do
    run_task "fingerprint_mhealth_fold_${i}" \
        python experiments/discovery/build_fingerprints.py \
        --dataset mhealth \
        --clients-per-modality 10 \
        --unit "fold_${i}" \
        --results-root results
done

for i in {01..08}; do
    run_task "fingerprint_pamap2_fold_${i}" \
        python experiments/discovery/build_fingerprints.py \
        --dataset pamap2 \
        --clients-per-modality 10 \
        --unit "fold_${i}" \
        --results-root results
done

for i in {01..05}; do
    run_task "fingerprint_iemocap_fold_${i}" \
        python experiments/discovery/build_fingerprints.py \
        --dataset iemocap \
        --clients-per-modality 10 \
        --unit "fold_${i}" \
        --results-root results
done


# ==================================================
# 4. Development-only ISODATA threshold search
# ==================================================

run_task search_isodata_uci_har \
    python tools/discovery/search_isodata.py \
    --dataset uci_har \
    --clients-per-modality 10 \
    --results-root results

run_task search_isodata_mhealth \
    python tools/discovery/search_isodata.py \
    --dataset mhealth \
    --clients-per-modality 10 \
    --results-root results

run_task search_isodata_pamap2 \
    python tools/discovery/search_isodata.py \
    --dataset pamap2 \
    --clients-per-modality 10 \
    --results-root results

run_task search_isodata_iemocap \
    python tools/discovery/search_isodata.py \
    --dataset iemocap \
    --clients-per-modality 10 \
    --results-root results

echo "Pipeline completed successfully at $(date '+%Y-%m-%d %H:%M:%S')"
