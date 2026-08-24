nohup bash -c '
echo "[$(date)] Waiting for current GPU jobs to finish..."

while ps -p 3519661,3521383,3521817,3522352 >/dev/null 2>&1; do
    sleep 10
done

echo "[$(date)] Previous PIDs finished."
echo "[$(date)] Waiting for GPU memory to become free..."

while true; do
    used=$(nvidia-smi --query-gpu=memory.used \
        --format=csv,noheader,nounits -i 0)

    echo "[$(date)] GPU memory used: ${used} MiB"

    if [ "$used" -lt 1000 ]; then
        break
    fi

    sleep 10
done

echo "[$(date)] GPU is free. Starting fingerprint jobs..."

for i in {01..05}; do
    echo "[$(date)] uci_har repeat_$i"
    python experiments/discovery/build_fingerprints.py \
        --dataset uci_har \
        --clients-per-modality 10 \
        --unit repeat_$i \
        --results-root results
done &

for i in {01..05}; do
    echo "[$(date)] mhealth fold_$i"
    python experiments/discovery/build_fingerprints.py \
        --dataset mhealth \
        --clients-per-modality 10 \
        --unit fold_$i \
        --results-root results
done &

for i in {01..08}; do
    echo "[$(date)] pamap2 fold_$i"
    python experiments/discovery/build_fingerprints.py \
        --dataset pamap2 \
        --clients-per-modality 10 \
        --unit fold_$i \
        --results-root results
done &

for i in {01..05}; do
    echo "[$(date)] iemocap fold_$i"
    python experiments/discovery/build_fingerprints.py \
        --dataset iemocap \
        --clients-per-modality 10 \
        --unit fold_$i \
        --results-root results
done &

wait

echo "[$(date)] All fingerprint jobs finished."
echo "[$(date)] Starting ISODATA searches..."

python tools/discovery/search_isodata.py \
    --dataset uci_har \
    --clients-per-modality 10 \
    --results-root results &

python tools/discovery/search_isodata.py \
    --dataset mhealth \
    --clients-per-modality 10 \
    --results-root results &

python tools/discovery/search_isodata.py \
    --dataset pamap2 \
    --clients-per-modality 10 \
    --results-root results &

python tools/discovery/search_isodata.py \
    --dataset iemocap \
    --clients-per-modality 10 \
    --results-root results &

wait

echo "[$(date)] All jobs finished successfully."
' > discovery_all.log 2>&1 &