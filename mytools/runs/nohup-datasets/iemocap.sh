mkdir -p logs/nohup-datasets/iemocap

nohup bash -lc '
set -o pipefail
mkdir -p logs/nohup-datasets/iemocap

echo "[START] iemocap full serial: $(date)"

echo "[START] prepare iemocap: $(date)"
{
python tools/preprocessing/prepare_iemocap.py \
  --raw-root ./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release \
  --processed-root ./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1 \
  --cache-dir ./local/datasets/IEMOCAP/model_cache \
  --device auto
} 2>&1 | tee logs/nohup-datasets/iemocap/00_prepare_iemocap.log
echo "[END] prepare iemocap: $(date)"

echo "[START] iemocap partition: $(date)"
{
for i in {01..05}; do
  python experiments/partition/build.py \
    --dataset iemocap \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done
} 2>&1 | tee logs/nohup-datasets/iemocap/01_partition.log
echo "[END] iemocap partition: $(date)"

echo "[START] iemocap build fingerprints: $(date)"
{
for i in {01..05}; do
  python experiments/discovery/build_fingerprints.py \
    --dataset iemocap \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done
} 2>&1 | tee logs/nohup-datasets/iemocap/02_build_fingerprints.log
echo "[END] iemocap build fingerprints: $(date)"

echo "[START] iemocap discovery method: $(date)"
{
for i in {01..05}; do
  for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
    python experiments/discovery/discover.py \
      --dataset iemocap \
      --clients-per-modality 10 \
      --unit fold_$i \
      --method $j \
      --results-root results
  done
done
} 2>&1 | tee logs/nohup-datasets/iemocap/03_discovery_method.log
echo "[END] iemocap discovery method: $(date)"

echo "[START] iemocap oracle: $(date)"
{
for i in {01..05}; do
  for k in mean attention deepsets set_transformer; do
    python experiments/training/train.py \
      --dataset iemocap \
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
} 2>&1 | tee logs/nohup-datasets/iemocap/04_train_oracle_B3.log
echo "[END] iemocap oracle: $(date)"

echo "[START] iemocap random: $(date)"
{
for i in {01..05}; do
  for k in mean attention deepsets set_transformer; do
    python experiments/training/train.py \
      --dataset iemocap \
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
} 2>&1 | tee logs/nohup-datasets/iemocap/05_train_random_B3.log
echo "[END] iemocap random: $(date)"

echo "[START] iemocap ours: $(date)"
{
for i in {01..05}; do
  for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
    for k in mean attention deepsets set_transformer; do
      python experiments/training/train.py \
        --dataset iemocap \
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
} 2>&1 | tee logs/nohup-datasets/iemocap/06_train_ours_B3.log
echo "[END] iemocap ours: $(date)"

echo "[END] iemocap full serial: $(date)"
' > logs/nohup-datasets/iemocap/iemocap_all_serial.log 2>&1 &
