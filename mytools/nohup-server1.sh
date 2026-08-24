nohup bash -c '
set -u

echo "=================================================="
echo "[$(date)] Pipeline launched."
echo "[$(date)] Waiting for existing GPU jobs..."
echo "=================================================="

# ============================================================
# 0. 等待当前别人的 3 个 GPU 任务全部结束
# ============================================================

while ps -p 2038866,2051349,2052273 >/dev/null 2>&1; do
    echo "[$(date)] Existing jobs are still running..."
    ps -p 2038866,2051349,2052273 -o pid,etime,cmd 2>/dev/null || true
    sleep 10
done

echo "[$(date)] Existing PIDs have all finished."
echo "[$(date)] Waiting for GPU 0 to become truly idle..."

# 要求 GPU 连续 3 次满足：
#   显存 < 1000 MiB
#   GPU 利用率 < 10%
# 避免任务切换瞬间误判为空闲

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
    else
        idle_count=0
    fi

    if [ "$idle_count" -ge 3 ]; then
        break
    fi

    sleep 10
done

echo "=================================================="
echo "[$(date)] GPU is idle."
echo "[$(date)] PHASE 1: dataset preprocessing"
echo "=================================================="

# ============================================================
# 1. 数据集预处理：两个任务并行
# ============================================================

python tools/preprocessing/prepare_pamap2.py \
    --dataset-root ./local/datasets/PAMAP2 &
pid_pre_pamap2=$!

python tools/preprocessing/prepare_iemocap.py \
    --raw-root ./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release \
    --processed-root ./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1 \
    --cache-dir ./local/datasets/IEMOCAP/model_cache \
    --device cuda &
pid_pre_iemocap=$!

phase_failed=0

wait "$pid_pre_pamap2" || phase_failed=1
wait "$pid_pre_iemocap" || phase_failed=1

if [ "$phase_failed" -ne 0 ]; then
    echo "[$(date)] ERROR: PHASE 1 failed. Pipeline stopped."
    exit 1
fi

echo "=================================================="
echo "[$(date)] PHASE 1 completed."
echo "[$(date)] PHASE 2: building dataset partitions"
echo "=================================================="

# ============================================================
# 2. 数据划分：4 个 dataset 并行
#    每个 dataset 内部的 fold/repeat 顺序执行
# ============================================================

(
    for i in {01..05}; do
        echo "[$(date)] [partition] uci_har repeat_$i"
        python experiments/partition/build.py \
            --dataset uci_har \
            --clients-per-modality 10 \
            --unit repeat_$i \
            --results-root results || exit 1
    done
) &
pid_part_uci=$!

(
    for i in {01..05}; do
        echo "[$(date)] [partition] mhealth fold_$i"
        python experiments/partition/build.py \
            --dataset mhealth \
            --clients-per-modality 10 \
            --unit fold_$i \
            --results-root results || exit 1
    done
) &
pid_part_mhealth=$!

(
    for i in {01..08}; do
        echo "[$(date)] [partition] pamap2 fold_$i"
        python experiments/partition/build.py \
            --dataset pamap2 \
            --clients-per-modality 10 \
            --unit fold_$i \
            --results-root results || exit 1
    done
) &
pid_part_pamap2=$!

(
    for i in {01..05}; do
        echo "[$(date)] [partition] iemocap fold_$i"
        python experiments/partition/build.py \
            --dataset iemocap \
            --clients-per-modality 10 \
            --unit fold_$i \
            --results-root results || exit 1
    done
) &
pid_part_iemocap=$!

phase_failed=0

wait "$pid_part_uci"     || phase_failed=1
wait "$pid_part_mhealth" || phase_failed=1
wait "$pid_part_pamap2"  || phase_failed=1
wait "$pid_part_iemocap" || phase_failed=1

if [ "$phase_failed" -ne 0 ]; then
    echo "[$(date)] ERROR: PHASE 2 failed. Pipeline stopped."
    exit 1
fi

echo "=================================================="
echo "[$(date)] PHASE 2 completed."
echo "[$(date)] PHASE 3: building fingerprints"
echo "=================================================="

# ============================================================
# 3. Fingerprint：4 个 dataset 并行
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

wait "$pid_fp_uci"     || phase_failed=1
wait "$pid_fp_mhealth" || phase_failed=1
wait "$pid_fp_pamap2"  || phase_failed=1
wait "$pid_fp_iemocap" || phase_failed=1

if [ "$phase_failed" -ne 0 ]; then
    echo "[$(date)] ERROR: PHASE 3 failed. Pipeline stopped."
    exit 1
fi

echo "=================================================="
echo "[$(date)] PHASE 3 completed."
echo "[$(date)] PHASE 4: ISODATA parameter search"
echo "=================================================="

# ============================================================
# 4. ISODATA 参数搜索：4 个 dataset 并行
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

wait "$pid_iso_uci"     || phase_failed=1
wait "$pid_iso_mhealth" || phase_failed=1
wait "$pid_iso_pamap2"  || phase_failed=1
wait "$pid_iso_iemocap" || phase_failed=1

if [ "$phase_failed" -ne 0 ]; then
    echo "[$(date)] ERROR: PHASE 4 failed."
    exit 1
fi

echo "=================================================="
echo "[$(date)] ALL JOBS FINISHED SUCCESSFULLY."
echo "=================================================="
' > preprocessing_partition_discovery.log 2>&1 &