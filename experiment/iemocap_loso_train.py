"""Fixed-budget training on independent inner/outer IEMOCAP partitions."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from experiment.iemocap_fusion import INNER_SEEDS
from experiment.iemocap_loso import ROOT, SESSIONS, SPLITS, validate_split
from experiment.iemocap_reliability import REPLAY, SEPARATE, CONTROL
from msl.baselines.federated import train_federated
from msl.protocol import ROUNDS, SEEDS
from msl.split_learning.runner import train_formal

FED = "fedavg_lf"
METHODS = (REPLAY, SEPARATE, FED)
OUTER = (*METHODS, CONTROL)


def jobs(folds, seeds):
    for fold in folds:
        for split in SPLITS:
            inner = split == "inner"
            for seed in seeds:
                if inner and seed not in INNER_SEEDS:
                    continue
                for method in METHODS if inner else OUTER:
                    yield fold, split, method, seed


def train(root, device, folds, seeds, wait_seconds):
    for fold, split, method, seed in jobs(folds, seeds):
        folder = root / f"fold_{fold}" / split
        deadline = time.monotonic() + wait_seconds
        while not (folder / "split.json").is_file() and time.monotonic() < deadline:
            time.sleep(5)
        validate_split(root, fold, split)
        dest = folder / "training/M1"
        start = time.monotonic()
        print(time.strftime("%F %T"), fold, split, method, seed, flush=True)
        # These MSL variants transfer group state every round and FedAvg aggregates
        # every round. Neither depends on the evaluation interval.
        func = train_federated if method == FED else train_formal
        extra = dict(budget_source="robust", capture_heads=True) if method == FED else {}
        csv = func("iemocap", method, seed, folder / "preparation", dest,
                   device=device, rounds=ROUNDS, eval_every=ROUNDS, **extra)
        if not csv.with_suffix(".heads.pt").is_file() or not csv.with_suffix(".json").is_file():
            raise ValueError(f"missing private scores or training audit for {csv}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"completed in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fold", type=int, choices=SESSIONS, action="append")
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--wait-seconds", type=int, default=0, help="wait for each preparation job")
    args = parser.parse_args()
    train(args.root, args.device, args.fold or SESSIONS, args.seed or SEEDS, args.wait_seconds)
