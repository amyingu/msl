mkdir -p logs/nohup-datasets/uci_har

nohup bash -lc '
set -o pipefail
mkdir -p logs/nohup-datasets/uci_har

echo "[START] uci_har full serial: $(date)"

echo "[START] uci_har partition: $(date)"
{
for i in {01..05}; do
  python experiments/partition/build.py \
    --dataset uci_har \
    --clients-per-modality 10 \
    --unit repeat_$i \
    --results-root results
done
} 2>&1 | tee logs/nohup-datasets/uci_har/01_partition.log
echo "[END] uci_har partition: $(date)"

echo "[START] uci_har build fingerprints: $(date)"
{
for i in {01..05}; do
  python experiments/discovery/build_fingerprints.py \
    --dataset uci_har \
    --clients-per-modality 10 \
    --unit repeat_$i \
    --results-root results
done
} 2>&1 | tee logs/nohup-datasets/uci_har/02_build_fingerprints.log
echo "[END] uci_har build fingerprints: $(date)"

echo "[START] uci_har discovery method: $(date)"
{
for i in {01..05}; do
  for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
    python experiments/discovery/discover.py \
      --dataset uci_har \
      --clients-per-modality 10 \
      --unit repeat_$i \
      --method $j \
      --results-root results
  done
done
} 2>&1 | tee logs/nohup-datasets/uci_har/03_discovery_method.log
echo "[END] uci_har discovery method: $(date)"

echo "[START] uci_har oracle: $(date)"
{
for i in {01..05}; do
  for k in mean attention deepsets set_transformer; do
    python experiments/training/train.py \
      --dataset uci_har \
      --clients-per-modality 10 \
      --unit repeat_$i \
      --scheduler oracle \
      --fusion $k \
      --clients-per-round 2 \
      --seed 101 \
      --eval-every 5 \
      --device auto \
      --results-root results
  done
done
} 2>&1 | tee logs/nohup-datasets/uci_har/04_train_oracle_B2.log
echo "[END] uci_har oracle: $(date)"

echo "[START] uci_har random: $(date)"
{
for i in {01..05}; do
  for k in mean attention deepsets set_transformer; do
    python experiments/training/train.py \
      --dataset uci_har \
      --clients-per-modality 10 \
      --unit repeat_$i \
      --scheduler random \
      --fusion $k \
      --clients-per-round 2 \
      --seed 101 \
      --eval-every 5 \
      --device auto \
      --results-root results
  done
done
} 2>&1 | tee logs/nohup-datasets/uci_har/05_train_random_B2.log
echo "[END] uci_har random: $(date)"

echo "[START] uci_har ours: $(date)"
{
for i in {01..05}; do
  for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
    for k in mean attention deepsets set_transformer; do
      python experiments/training/train.py \
        --dataset uci_har \
        --clients-per-modality 10 \
        --unit repeat_$i \
        --scheduler ours \
        --discovery-method $j \
        --fusion $k \
        --clients-per-round 2 \
        --seed 101 \
        --eval-every 5 \
        --device auto \
        --results-root results
    done
  done
done
} 2>&1 | tee logs/nohup-datasets/uci_har/06_train_ours_B2.log
echo "[END] uci_har ours: $(date)"

echo "[END] uci_har full serial: $(date)"
' > logs/nohup-datasets/uci_har/uci_har_all_serial.log 2>&1 &
