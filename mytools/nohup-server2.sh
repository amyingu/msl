[1] 3637707

nohup bash -c '

echo "[$(date)] Waiting for current GPU jobs to finish..."

while ps -p 3519661,3521383,3521817,3522352 >/dev/null 2>&1; do
    sleep 10
done

echo "[$(date)] Previous PIDs finished."
echo "[$(date)] Waiting for GPU to become stably idle..."

idle_count=0

while true; do
    used=$(nvidia-smi -i 0 \
        --query-gpu=memory.used \
        --format=csv,noheader,nounits)

    util=$(nvidia-smi -i 0 \
        --query-gpu=utilization.gpu \
        --format=csv,noheader,nounits)

    echo "[$(date)] GPU memory=${used} MiB, utilization=${util}%"

    if [ "$used" -lt 1000 ] && [ "$util" -lt 10 ]; then
        idle_count=$((idle_count + 1))
        echo "[$(date)] Idle check ${idle_count}/3"
    else
        idle_count=0
    fi

    if [ "$idle_count" -ge 3 ]; then
        break
    fi

    sleep 10
done

echo "[$(date)] GPU is stably idle."
echo "[$(date)] Starting fingerprint jobs..."

# ============================================================
# Fingerprint: 4 个数据集并行
# 每个数据集内部顺序运行
# ============================================================

(
    for i in {01..05}; do
        echo "[$(date)] [fingerprint] uci_har repeat_$i"

        python experiments/discovery/build_fingerprints.py \
            --dataset uci_har \
            --clients-per-modality 10 \
            --unit repeat_$i \
            --results-root results || exit 1
    done
) &
pid_fp_uci=$!

(
    for i in {01..05}; do
        echo "[$(date)] [fingerprint] mhealth fold_$i"

        python experiments/discovery/build_fingerprints.py \
            --dataset mhealth \
            --clients-per-modality 10 \
            --unit fold_$i \
            --results-root results || exit 1
    done
) &
pid_fp_mhealth=$!

(
    for i in {01..08}; do
        echo "[$(date)] [fingerprint] pamap2 fold_$i"

        python experiments/discovery/build_fingerprints.py \
            --dataset pamap2 \
            --clients-per-modality 10 \
            --unit fold_$i \
            --results-root results || exit 1
    done
) &
pid_fp_pamap2=$!

(
    for i in {01..05}; do
        echo "[$(date)] [fingerprint] iemocap fold_$i"

        python experiments/discovery/build_fingerprints.py \
            --dataset iemocap \
            --clients-per-modality 10 \
            --unit fold_$i \
            --results-root results || exit 1
    done
) &
pid_fp_iemocap=$!

phase_failed=0

wait "$pid_fp_uci" || phase_failed=1
wait "$pid_fp_mhealth" || phase_failed=1
wait "$pid_fp_pamap2" || phase_failed=1
wait "$pid_fp_iemocap" || phase_failed=1

if [ "$phase_failed" -ne 0 ]; then
    echo "[$(date)] ERROR: One or more fingerprint jobs failed."
    echo "[$(date)] ISODATA search will NOT be started."
    exit 1
fi

echo "[$(date)] All fingerprint jobs finished successfully."
echo "[$(date)] Starting ISODATA searches..."

# ============================================================
# ISODATA: 4 个数据集并行
# ============================================================

python tools/discovery/search_isodata.py \
    --dataset uci_har \
    --clients-per-modality 10 \
    --results-root results &
pid_iso_uci=$!

python tools/discovery/search_isodata.py \
    --dataset mhealth \
    --clients-per-modality 10 \
    --results-root results &
pid_iso_mhealth=$!

python tools/discovery/search_isodata.py \
    --dataset pamap2 \
    --clients-per-modality 10 \
    --results-root results &
pid_iso_pamap2=$!

python tools/discovery/search_isodata.py \
    --dataset iemocap \
    --clients-per-modality 10 \
    --results-root results &
pid_iso_iemocap=$!

phase_failed=0

wait "$pid_iso_uci" || phase_failed=1
wait "$pid_iso_mhealth" || phase_failed=1
wait "$pid_iso_pamap2" || phase_failed=1
wait "$pid_iso_iemocap" || phase_failed=1

if [ "$phase_failed" -ne 0 ]; then
    echo "[$(date)] ERROR: One or more ISODATA jobs failed."
    exit 1
fi

echo "[$(date)] All jobs finished successfully."

' > discovery_all.log 2>&1 &
