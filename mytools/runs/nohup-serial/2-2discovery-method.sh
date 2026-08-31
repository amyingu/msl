mkdir -p logs/2-2discovery-method

nohup bash -lc '
set -o pipefail
mkdir -p logs/2-2discovery-method

echo "[START] stage2-2 discovery method serial: $(date)"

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
} 2>&1 | tee logs/2-2discovery-method/uci_har_discovery_method.log
echo "[END] uci_har discovery method: $(date)"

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
} 2>&1 | tee logs/2-2discovery-method/mhealth_discovery_method.log
echo "[END] mhealth discovery method: $(date)"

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
} 2>&1 | tee logs/2-2discovery-method/pamap2_discovery_method.log
echo "[END] pamap2 discovery method: $(date)"

# echo "[START] iemocap discovery method: $(date)"
# {
# for i in {01..05}; do
#   for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
#     python experiments/discovery/discover.py \
#       --dataset iemocap \
#       --clients-per-modality 10 \
#       --unit fold_$i \
#       --method $j \
#       --results-root results
#   done
# done
# } 2>&1 | tee logs/2-2discovery-method/iemocap_discovery_method.log
# echo "[END] iemocap discovery method: $(date)"

echo "[END] stage2-2 discovery method serial: $(date)"
' > logs/2-2discovery-method/2-2discovery-method_all_serial.log 2>&1 &
