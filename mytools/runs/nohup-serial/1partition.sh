mkdir -p logs/1partition

nohup bash -lc '
set -o pipefail
mkdir -p logs/1partition

echo "[START] stage1 partition serial: $(date)"

echo "[START] prepare pamap2: $(date)"
{
python tools/preprocessing/prepare_pamap2.py --dataset-root ./local/datasets/PAMAP2
} 2>&1 | tee logs/1partition/prepare_pamap2.log
echo "[END] prepare pamap2: $(date)"

# echo "[START] prepare iemocap: $(date)"
# {
# python tools/preprocessing/prepare_iemocap.py \
#   --raw-root ./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release \
#   --processed-root ./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1 \
#   --cache-dir ./local/datasets/IEMOCAP/model_cache \
#   --device auto
# } 2>&1 | tee logs/1partition/prepare_iemocap.log
# echo "[END] prepare iemocap: $(date)"

echo "[START] uci_har partition: $(date)"
{
for i in {01..05}; do
  python experiments/partition/build.py \
    --dataset uci_har \
    --clients-per-modality 10 \
    --unit repeat_$i \
    --results-root results
done
} 2>&1 | tee logs/1partition/uci_har_partition.log
echo "[END] uci_har partition: $(date)"

echo "[START] mhealth partition: $(date)"
{
for i in {01..05}; do
  python experiments/partition/build.py \
    --dataset mhealth \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done
} 2>&1 | tee logs/1partition/mhealth_partition.log
echo "[END] mhealth partition: $(date)"

echo "[START] pamap2 partition: $(date)"
{
for i in {01..08}; do
  python experiments/partition/build.py \
    --dataset pamap2 \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done
} 2>&1 | tee logs/1partition/pamap2_partition.log
echo "[END] pamap2 partition: $(date)"

# echo "[START] iemocap partition: $(date)"
# {
# for i in {01..05}; do
#   python experiments/partition/build.py \
#     --dataset iemocap \
#     --clients-per-modality 10 \
#     --unit fold_$i \
#     --results-root results
# done
# } 2>&1 | tee logs/1partition/iemocap_partition.log
# echo "[END] iemocap partition: $(date)"

echo "[END] stage1 partition serial: $(date)"
' > logs/1partition/1partition_all_serial.log 2>&1 &
