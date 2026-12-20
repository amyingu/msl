"""CREMA-D extension. Register one actor split in a training process at a time."""
from __future__ import annotations

import numpy as np

from msl.discovery.encoder_pretraining import PRETRAIN_CONFIGS
from msl.models.encoders import DATASET_ENCODERS, EncoderSpec

NAME = "cremad"
MODALITIES = ("audio", "video")
FOLDS = 5
SHUFFLE = 42


def actors(fold):
    if not 0 <= fold < FOLDS:
        raise ValueError(fold)
    people = np.arange(1001, 1092)
    shuffled = np.random.default_rng(SHUFFLE).permutation(people)
    held = sorted(np.array_split(shuffled, FOLDS)[fold].tolist())
    return sorted(set(people.tolist()).difference(held)), held


def register(fold):
    train, test = actors(fold)
    typ = "projected_gru"
    DATASET_ENCODERS[NAME] = {typ: EncoderSpec(typ, gru_hidden_dim=128, gru_layers=1,
                                             bidirectional=False, pooling="mean", dropout=0.)}
    PRETRAIN_CONFIGS[NAME] = PRETRAIN_CONFIGS["uci_har"]
    return dict(dataset=NAME, unit=f"actor_fold_{fold}", num_classes=6, modalities=list(MODALITIES),
                encoder_types=[typ]*2, train_ids=train, test_ids=test, q=2, true_modalities=2,
                dropout=.2, batch_size=64, client_lr=.0002, server_lr=.0002,
                clients_per_modality=10, partition_seed=42, actor_seed=SHUFFLE, host_inputs=True,
                client_assignments={m: [f"client_{10*i+j:03d}" for j in range(10)]
                                    for i, m in enumerate(MODALITIES)})
