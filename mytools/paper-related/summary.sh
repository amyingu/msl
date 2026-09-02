#!/usr/bin/env bash
set -euo pipefail

# final performance summary
# i = B, j = fusion, k = methods

# uci_har
for i in 4 2 3; do
  for j in mean attention deepsets set_transformer; do
    for k in "random ours_isodata oracle"; do
      python mytools/paper-related/summary.py \
        --dataset uci_har \
        --clients-per-modality 10 \
        --clients-per-round $i \
        --fusion $j \
        --methods $k \
        --overwrite
    done
  done
done

# mhealth
for i in 8 4 5; do
  for j in mean attention deepsets set_transformer; do
    for k in "random ours_isodata oracle"; do
      python mytools/paper-related/summary.py \
        --dataset mhealth \
        --clients-per-modality 10 \
        --clients-per-round $i \
        --fusion $j \
        --methods $k \
        --overwrite
    done
  done
done

# pamap2
for i in 6 3 4; do
  for j in mean attention deepsets set_transformer; do
    for k in "random ours_isodata oracle"; do
      python mytools/paper-related/summary.py \
        --dataset pamap2 \
        --clients-per-modality 10 \
        --clients-per-round $i \
        --fusion $j \
        --methods $k \
        --overwrite
    done
  done
done

# iemocap
for i in 6 3 4; do
  for j in mean attention deepsets set_transformer; do
    for k in "random ours_isodata oracle"; do
      python mytools/paper-related/summary.py \
        --dataset iemocap \
        --clients-per-modality 10 \
        --clients-per-round $i \
        --fusion $j \
        --methods $k \
        --overwrite
    done
  done
done
