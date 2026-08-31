mkdir -p logs/2-1discovery-build-fingerprints

nohup bash -lc '
set -o pipefail
mkdir -p logs/2-1discovery-build-fingerprints

echo "[START] stage2-1 build fingerprints serial: $(date)"

echo "[START] uci_har build fingerprints: $(date)"
{
for i in {01..05}; do
  python experiments/discovery/build_fingerprints.py \
    --dataset uci_har \
    --clients-per-modality 10 \
    --unit repeat_$i \
    --results-root results
done
} 2>&1 | tee logs/2-1discovery-build-fingerprints/uci_har_build_fingerprints.log
echo "[END] uci_har build fingerprints: $(date)"

echo "[START] mhealth build fingerprints: $(date)"
{
for i in {01..05}; do
  python experiments/discovery/build_fingerprints.py \
    --dataset mhealth \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done
} 2>&1 | tee logs/2-1discovery-build-fingerprints/mhealth_build_fingerprints.log
echo "[END] mhealth build fingerprints: $(date)"

echo "[START] pamap2 build fingerprints: $(date)"
{
for i in {01..08}; do
  python experiments/discovery/build_fingerprints.py \
    --dataset pamap2 \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done
} 2>&1 | tee logs/2-1discovery-build-fingerprints/pamap2_build_fingerprints.log
echo "[END] pamap2 build fingerprints: $(date)"

# echo "[START] iemocap build fingerprints: $(date)"
# {
# for i in {01..05}; do
#   python experiments/discovery/build_fingerprints.py \
#     --dataset iemocap \
#     --clients-per-modality 10 \
#     --unit fold_$i \
#     --results-root results
# done
# } 2>&1 | tee logs/2-1discovery-build-fingerprints/iemocap_build_fingerprints.log
# echo "[END] iemocap build fingerprints: $(date)"

echo "[END] stage2-1 build fingerprints serial: $(date)"
' > logs/2-1discovery-build-fingerprints/2-1discovery-build-fingerprints_all_serial.log 2>&1 &
