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

for i in {01..05}; do
    python experiments/discovery/build_fingerprints.py \
    --dataset iemocap \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done

# 2.聚类算法发现模态簇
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
