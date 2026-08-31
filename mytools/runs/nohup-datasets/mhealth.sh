mkdir -p logs/nohup-datasets/mhealth

nohup bash -lc '
set -o pipefail
mkdir -p logs/nohup-datasets/mhealth

echo "[START] mhealth full serial: $(date)"

echo "[START] mhealth partition: $(date)"
{
for i in {01..05}; do
  python experiments/partition/build.py \
    --dataset mhealth \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done
} 2>&1 | tee logs/nohup-datasets/mhealth/01_partition.log
echo "[END] mhealth partition: $(date)"

echo "[START] mhealth build fingerprints: $(date)"
{
for i in {01..05}; do
  python experiments/discovery/build_fingerprints.py \
    --dataset mhealth \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done
} 2>&1 | tee logs/nohup-datasets/mhealth/02_build_fingerprints.log
echo "[END] mhealth build fingerprints: $(date)"

echo "[START] mhealth discovery method: $(date)"
{
for i in {01..05}; do
  for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
    python experiments/discovery/discover.py \
      --dataset mhealth \
      --clients-per-modality 10 \
      --unit fold_$i \
      --method $j \
      --results-root results
  done
done
} 2>&1 | tee logs/nohup-datasets/mhealth/03_discovery_method.log
echo "[END] mhealth discovery method: $(date)"

echo "[START] mhealth oracle: $(date)"
{
for i in {01..05}; do
  for k in mean attention deepsets set_transformer; do
    python experiments/training/train.py \
      --dataset mhealth \
      --clients-per-modality 10 \
      --unit fold_$i \
      --scheduler oracle \
      --fusion $k \
      --clients-per-round 4 \
      --seed 101 \
      --eval-every 5 \
      --device auto \
      --results-root results
  done
done
} 2>&1 | tee logs/nohup-datasets/mhealth/04_train_oracle_B4.log
echo "[END] mhealth oracle: $(date)"

echo "[START] mhealth random: $(date)"
{
for i in {01..05}; do
  for k in mean attention deepsets set_transformer; do
    python experiments/training/train.py \
      --dataset mhealth \
      --clients-per-modality 10 \
      --unit fold_$i \
      --scheduler random \
      --fusion $k \
      --clients-per-round 4 \
      --seed 101 \
      --eval-every 5 \
      --device auto \
      --results-root results
  done
done
} 2>&1 | tee logs/nohup-datasets/mhealth/05_train_random_B4.log
echo "[END] mhealth random: $(date)"

echo "[START] mhealth ours: $(date)"
{
for i in {01..05}; do
  for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
    for k in mean attention deepsets set_transformer; do
      python experiments/training/train.py \
        --dataset mhealth \
        --clients-per-modality 10 \
        --unit fold_$i \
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
} 2>&1 | tee logs/nohup-datasets/mhealth/06_train_ours_B4.log
echo "[END] mhealth ours: $(date)"

echo "[END] mhealth full serial: $(date)"
' > logs/nohup-datasets/mhealth/mhealth_all_serial.log 2>&1 &
