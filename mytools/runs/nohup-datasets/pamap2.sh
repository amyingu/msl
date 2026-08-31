mkdir -p logs/nohup-datasets/pamap2

nohup bash -lc '
set -o pipefail
mkdir -p logs/nohup-datasets/pamap2

echo "[START] pamap2 full serial: $(date)"

echo "[START] prepare pamap2: $(date)"
{
python tools/preprocessing/prepare_pamap2.py --dataset-root ./local/datasets/PAMAP2
} 2>&1 | tee logs/nohup-datasets/pamap2/00_prepare_pamap2.log
echo "[END] prepare pamap2: $(date)"

echo "[START] pamap2 partition: $(date)"
{
for i in {01..08}; do
  python experiments/partition/build.py \
    --dataset pamap2 \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done
} 2>&1 | tee logs/nohup-datasets/pamap2/01_partition.log
echo "[END] pamap2 partition: $(date)"

echo "[START] pamap2 build fingerprints: $(date)"
{
for i in {01..08}; do
  python experiments/discovery/build_fingerprints.py \
    --dataset pamap2 \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done
} 2>&1 | tee logs/nohup-datasets/pamap2/02_build_fingerprints.log
echo "[END] pamap2 build fingerprints: $(date)"

echo "[START] pamap2 discovery method: $(date)"
{
for i in {01..08}; do
  for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
    python experiments/discovery/discover.py \
      --dataset pamap2 \
      --clients-per-modality 10 \
      --unit fold_$i \
      --method $j \
      --results-root results
  done
done
} 2>&1 | tee logs/nohup-datasets/pamap2/03_discovery_method.log
echo "[END] pamap2 discovery method: $(date)"

echo "[START] pamap2 oracle: $(date)"
{
for i in {01..08}; do
  for k in mean attention deepsets set_transformer; do
    python experiments/training/train.py \
      --dataset pamap2 \
      --clients-per-modality 10 \
      --unit fold_$i \
      --scheduler oracle \
      --fusion $k \
      --clients-per-round 3 \
      --seed 101 \
      --eval-every 5 \
      --device auto \
      --results-root results
  done
done
} 2>&1 | tee logs/nohup-datasets/pamap2/04_train_oracle_B3.log
echo "[END] pamap2 oracle: $(date)"

echo "[START] pamap2 random: $(date)"
{
for i in {01..08}; do
  for k in mean attention deepsets set_transformer; do
    python experiments/training/train.py \
      --dataset pamap2 \
      --clients-per-modality 10 \
      --unit fold_$i \
      --scheduler random \
      --fusion $k \
      --clients-per-round 3 \
      --seed 101 \
      --eval-every 5 \
      --device auto \
      --results-root results
  done
done
} 2>&1 | tee logs/nohup-datasets/pamap2/05_train_random_B3.log
echo "[END] pamap2 random: $(date)"

echo "[START] pamap2 ours: $(date)"
{
for i in {01..08}; do
  for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
    for k in mean attention deepsets set_transformer; do
      python experiments/training/train.py \
        --dataset pamap2 \
        --clients-per-modality 10 \
        --unit fold_$i \
        --scheduler ours \
        --discovery-method $j \
        --fusion $k \
        --clients-per-round 3 \
        --seed 101 \
        --eval-every 5 \
        --device auto \
        --results-root results
    done
  done
done
} 2>&1 | tee logs/nohup-datasets/pamap2/06_train_ours_B3.log
echo "[END] pamap2 ours: $(date)"

echo "[END] pamap2 full serial: $(date)"
' > logs/nohup-datasets/pamap2/pamap2_all_serial.log 2>&1 &
