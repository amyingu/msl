mkdir -p log

nohup bash -lc '
set -o pipefail
cd /home/shuang/myWorkspace/msl
mkdir -p log

echo "[START] stage3 server2 serial training: $(date)"

echo "[START] uci_har oracle: $(date)"
{
for i in {01..05}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset uci_har \
            --clients-per-modality 10 \
            --unit repeat_$i \
            --scheduler oracle \
            --fusion $k \
            --clients-per-round 4 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
} 2>&1 | tee log/uci_har_stage3_oracle_B4.log
echo "[END] uci_har oracle: $(date)"

echo "[START] uci_har random: $(date)"
{
for i in {01..05}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset uci_har \
            --clients-per-modality 10 \
            --unit repeat_$i \
            --scheduler random \
            --fusion $k \
            --clients-per-round 4 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
} 2>&1 | tee log/uci_har_stage3_random_B4.log
echo "[END] uci_har random: $(date)"

echo "[START] uci_har ours: $(date)"
{
for i in {01..05}; do
    for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
        for k in mean attention deepsets set_transformer; do
            PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
                --dataset uci_har \
                --clients-per-modality 10 \
                --unit repeat_$i \
                --scheduler ours \
                --discovery-method $j \
                --fusion $k \
                --clients-per-round 4 \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done
} 2>&1 | tee log/uci_har_stage3_ours_B4.log
echo "[END] uci_har ours: $(date)"

echo "[START] mhealth oracle: $(date)"
{
for i in {01..05}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset mhealth \
            --clients-per-modality 10 \
            --unit fold_$i \
            --scheduler oracle \
            --fusion $k \
            --clients-per-round 8 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
} 2>&1 | tee log/mhealth_stage3_oracle_B8.log
echo "[END] mhealth oracle: $(date)"

echo "[START] mhealth random: $(date)"
{
for i in {01..05}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset mhealth \
            --clients-per-modality 10 \
            --unit fold_$i \
            --scheduler random \
            --fusion $k \
            --clients-per-round 8 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
} 2>&1 | tee log/mhealth_stage3_random_B8.log
echo "[END] mhealth random: $(date)"

echo "[START] mhealth ours: $(date)"
{
for i in {01..05}; do
    for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
        for k in mean attention deepsets set_transformer; do
            PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
                --dataset mhealth \
                --clients-per-modality 10 \
                --unit fold_$i \
                --scheduler ours \
                --discovery-method $j \
                --fusion $k \
                --clients-per-round 8 \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done
} 2>&1 | tee log/mhealth_stage3_ours_B8.log
echo "[END] mhealth ours: $(date)"

echo "[START] pamap2 oracle: $(date)"
{
for i in {01..08}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset pamap2 \
            --clients-per-modality 10 \
            --unit fold_$i \
            --scheduler oracle \
            --fusion $k \
            --clients-per-round 6 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
} 2>&1 | tee log/pamap2_stage3_oracle_B6.log
echo "[END] pamap2 oracle: $(date)"

echo "[START] pamap2 random: $(date)"
{
for i in {01..08}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset pamap2 \
            --clients-per-modality 10 \
            --unit fold_$i \
            --scheduler random \
            --fusion $k \
            --clients-per-round 6 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
} 2>&1 | tee log/pamap2_stage3_random_B6.log
echo "[END] pamap2 random: $(date)"

echo "[START] pamap2 ours: $(date)"
{
for i in {01..08}; do
    for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
        for k in mean attention deepsets set_transformer; do
            PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
                --dataset pamap2 \
                --clients-per-modality 10 \
                --unit fold_$i \
                --scheduler ours \
                --discovery-method $j \
                --fusion $k \
                --clients-per-round 6 \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done
} 2>&1 | tee log/pamap2_stage3_ours_B6.log
echo "[END] pamap2 ours: $(date)"

echo "[START] iemocap oracle: $(date)"
{
for i in {01..05}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset iemocap \
            --clients-per-modality 10 \
            --unit fold_$i \
            --scheduler oracle \
            --fusion $k \
            --clients-per-round 6 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
} 2>&1 | tee log/iemocap_stage3_oracle_B6.log
echo "[END] iemocap oracle: $(date)"

echo "[START] iemocap random: $(date)"
{
for i in {01..05}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset iemocap \
            --clients-per-modality 10 \
            --unit fold_$i \
            --scheduler random \
            --fusion $k \
            --clients-per-round 6 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
} 2>&1 | tee log/iemocap_stage3_random_B6.log
echo "[END] iemocap random: $(date)"

echo "[START] iemocap ours: $(date)"
{
for i in {01..05}; do
    for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
        for k in mean attention deepsets set_transformer; do
            PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
                --dataset iemocap \
                --clients-per-modality 10 \
                --unit fold_$i \
                --scheduler ours \
                --discovery-method $j \
                --fusion $k \
                --clients-per-round 6 \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done
} 2>&1 | tee log/iemocap_stage3_ours_B6.log
echo "[END] iemocap ours: $(date)"

echo "[END] stage3 server2 serial training: $(date)"
' > log/server2_stage3_all_serial.log 2>&1 &
