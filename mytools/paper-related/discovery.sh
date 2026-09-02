#!/usr/bin/env bash
set -euo pipefail

# discovery summary

# uci_har
python mytools/paper-related/discovery.py \
  --dataset uci_har \
  --clients-per-modality 10 \
  --overwrite

# mhealth
python mytools/paper-related/discovery.py \
  --dataset mhealth \
  --clients-per-modality 10 \
  --overwrite

# pamap2
python mytools/paper-related/discovery.py \
  --dataset pamap2 \
  --clients-per-modality 10 \
  --overwrite

# iemocap
python mytools/paper-related/discovery.py \
  --dataset iemocap \
  --clients-per-modality 10 \
  --overwrite
