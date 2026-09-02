#!/usr/bin/env bash
set -euo pipefail

# convergence summary
# i = B, j = fusion, k = methods

# uci_har
for i in 4 2 3; do
  for j in mean attention deepsets set_transformer; do
    for k in "random ours_isodata oracle"; do
      python mytools/paper-related/convergence.py \
        --dataset uci_har \
        --clients-per-modality 10 \
        --clients-per-round $i \
        --fusion $j \
        --methods $k \
        --metric macro_f1 \
        --no-std-band \
        --overwrite
    done
  done
done

# mhealth
for i in 8 4 5; do
  for j in mean attention deepsets set_transformer; do
    for k in "random ours_isodata oracle"; do
      python mytools/paper-related/convergence.py \
        --dataset mhealth \
        --clients-per-modality 10 \
        --clients-per-round $i \
        --fusion $j \
        --methods $k \
        --metric macro_f1 \
        --no-std-band \
        --overwrite
    done
  done
done

# pamap2
for i in 6 3 4; do
  for j in mean attention deepsets set_transformer; do
    for k in "random ours_isodata oracle"; do
      python mytools/paper-related/convergence.py \
        --dataset pamap2 \
        --clients-per-modality 10 \
        --clients-per-round $i \
        --fusion $j \
        --methods $k \
        --metric macro_f1 \
        --no-std-band \
        --overwrite
    done
  done
done

# iemocap
for i in 6 3 4; do
  for j in mean attention deepsets set_transformer; do
    for k in "random ours_isodata oracle"; do
      python mytools/paper-related/convergence.py \
        --dataset iemocap \
        --clients-per-modality 10 \
        --clients-per-round $i \
        --fusion $j \
        --methods $k \
        --metric macro_f1 \
        --no-std-band \
        --overwrite
    done
  done
done
