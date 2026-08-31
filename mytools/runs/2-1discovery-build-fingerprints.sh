# 聚类算法发现模态簇

# 1.生成fingerprint
for i in {01..05}; do
    python experiments/discovery/build_fingerprints.py \
    --dataset uci_har \
    --clients-per-modality 10 \
    --unit repeat_$i \
    --results-root results
done

for i in {01..05}; do
    python experiments/discovery/build_fingerprints.py \
    --dataset mhealth \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done

for i in {01..08}; do
    python experiments/discovery/build_fingerprints.py \
    --dataset pamap2 \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done

# for i in {01..05}; do
#     python experiments/discovery/build_fingerprints.py \
#     --dataset iemocap \
#     --clients-per-modality 10 \
#     --unit fold_$i \
#     --results-root results
# done

