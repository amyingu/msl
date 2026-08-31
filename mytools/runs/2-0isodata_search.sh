# isodata算法参数搜索
python tools/discovery/search_isodata.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --results-root results

python tools/discovery/search_isodata.py \
  --dataset mhealth \
  --clients-per-modality 10 \
  --results-root results

python tools/discovery/search_isodata.py \
  --dataset pamap2 \
  --clients-per-modality 10 \
  --results-root results

# python tools/discovery/search_isodata.py \
#   --dataset iemocap \
#   --clients-per-modality 10 \
#   --results-root results

