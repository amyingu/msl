"""Opt-in extension of the ISODATA paper protocol for subject-held-out HAR."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from msl.datasets.har_extension import FOLDS, spec
from msl.discovery.encoder_pretraining import PRETRAIN_CONFIGS
from msl.models.encoders import DATASET_ENCODERS
from msl.protocol import COMPARISON_METHODS, DATASETS, EVAL_EVERY, NUM_CLASSES, ROUNDS, SEEDS

ROOT = Path("outputs/har-v1")
METHODS = ("isodata", "random", *COMPARISON_METHODS)


def activate(name: str, fold: int) -> dict:
    """Install one fold per dataset in this process only. No changes to default suites."""
    if name == "cremad":
        from experiment.crema.protocol import register
        config = register(fold)
    else:
        config = spec(name, fold)
        DATASET_ENCODERS[name] = dict(DATASET_ENCODERS["uci_har"])
        PRETRAIN_CONFIGS[name] = PRETRAIN_CONFIGS["uci_har"]
    DATASETS[name] = config
    NUM_CLASSES[name] = config["num_classes"]
    return config


def settings(name: str, fold: int) -> dict:
    config = activate(name, fold)
    return dict(**config, fold=fold, rounds=ROUNDS, eval_every=EVAL_EVERY,
                seeds=list(SEEDS), methods=list(METHODS), multiplier=1,
                pretraining=asdict(PRETRAIN_CONFIGS[name]),
                encoder=asdict(DATASET_ENCODERS[name][config["encoder_types"][0]]))


def panels():
    for i in range(max(FOLDS.values())):
        for name, n in FOLDS.items():
            if i < n:
                yield name, i
