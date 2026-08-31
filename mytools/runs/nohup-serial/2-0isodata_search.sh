mkdir -p logs/2-0isodata_search

nohup bash -lc '
set -o pipefail
mkdir -p logs/2-0isodata_search

echo "[START] stage2-0 isodata search serial: $(date)"

echo "[START] uci_har isodata search: $(date)"
{
python tools/discovery/search_isodata.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --results-root results
} 2>&1 | tee logs/2-0isodata_search/uci_har_isodata_search.log
echo "[END] uci_har isodata search: $(date)"

echo "[START] mhealth isodata search: $(date)"
{
python tools/discovery/search_isodata.py \
  --dataset mhealth \
  --clients-per-modality 10 \
  --results-root results
} 2>&1 | tee logs/2-0isodata_search/mhealth_isodata_search.log
echo "[END] mhealth isodata search: $(date)"

echo "[START] pamap2 isodata search: $(date)"
{
python tools/discovery/search_isodata.py \
  --dataset pamap2 \
  --clients-per-modality 10 \
  --results-root results
} 2>&1 | tee logs/2-0isodata_search/pamap2_isodata_search.log
echo "[END] pamap2 isodata search: $(date)"

# echo "[START] iemocap isodata search: $(date)"
# {
# python tools/discovery/search_isodata.py \
#   --dataset iemocap \
#   --clients-per-modality 10 \
#   --results-root results
# } 2>&1 | tee logs/2-0isodata_search/iemocap_isodata_search.log
# echo "[END] iemocap isodata search: $(date)"

echo "[END] stage2-0 isodata search serial: $(date)"
' > logs/2-0isodata_search/2-0isodata_search_all_serial.log 2>&1 &
