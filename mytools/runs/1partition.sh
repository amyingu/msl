#数据集预处理
python tools/preprocessing/prepare_pamap2.py --dataset-root ./local/datasets/PAMAP2

# python tools/preprocessing/prepare_iemocap.py \
#   --raw-root ./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release \
#   --processed-root ./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1 \
#   --cache-dir ./local/datasets/IEMOCAP/model_cache \
#   --device auto


# 数据集预处理后，生成每个数据集的数据划分
for i in {01..05}; do
  python experiments/partition/build.py \
    --dataset uci_har \
    --clients-per-modality 10 \
    --unit repeat_$i \
    --results-root results
done

for i in {01..05}; do
    python experiments/partition/build.py \
    --dataset mhealth \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done

for i in {01..08}; do
    python experiments/partition/build.py \
    --dataset pamap2 \
    --clients-per-modality 10 \
    --unit fold_$i \
    --results-root results
done

# for i in {01..05}; do
#     python experiments/partition/build.py \
#     --dataset iemocap \
#     --clients-per-modality 10 \
#     --unit fold_$i \
#     --results-root results
# done
