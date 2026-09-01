#!/usr/bin/env bash
set -euo pipefail

mkdir -p mytools/runs/logs

nohup bash -lc '
set -euo pipefail

python tools/preprocessing/prepare_iemocap.py \
  --raw-root ./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release \
  --processed-root ./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1 \
  --cache-dir ./local/datasets/IEMOCAP/model_cache \
  --device auto

for i in {01..05}; do
  python experiments/partition/build.py \
    --dataset iemocap \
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

for i in {01..05}; do
  for m in 6 3 4; do
    for k in mean attention deepsets set_transformer; do
      python experiments/training/train.py --dataset iemocap --clients-per-modality 10 --unit fold_$i --scheduler oracle --fusion $k --clients-per-round $m --seed 101 --eval-every 5 --device auto --results-root results
      python experiments/training/train.py --dataset iemocap --clients-per-modality 10 --unit fold_$i --scheduler random --fusion $k --clients-per-round $m --seed 101 --eval-every 5 --device auto --results-root results
    done
    for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
      for k in mean attention deepsets set_transformer; do
        python experiments/training/train.py --dataset iemocap --clients-per-modality 10 --unit fold_$i --scheduler ours --discovery-method $j --fusion $k --clients-per-round $m --seed 101 --eval-every 5 --device auto --results-root results
      done
    done
  done
done
' > mytools/runs/logs/iemocap.nohup.log 2>&1 &
