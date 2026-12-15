"""IEMOCAP encoder trials on the locked five-fold partitions."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from experiment.iemocap_fusion import INNER_SEEDS
from experiment.iemocap_loso import ROOT as BASE, SESSIONS, SPLITS, lock_json, validate_split
from experiment.submission.common import digest
from msl.protocol import ENCODER_TRIALS, ROUNDS, SEEDS
from msl.split_learning.runner import train_formal

ROOT = Path("outputs/iemocap-encoder-v1")
CYCLE, STYLE = ENCODER_TRIALS


def jobs():
    for split in SPLITS:
        for fold in SESSIONS:
            for seed in INNER_SEEDS if split == "inner" else SEEDS:
                for method in ENCODER_TRIALS:
                    yield fold, split, method, seed


def protocol(base, root):
    if root.resolve() == base.resolve():
        raise ValueError("use an independent output root")
    lock_json(root / "protocol.json", dict(
        base_cache=digest(base / "cache_hashes.json"), base_panel=digest(base / "outer_hashes.json"),
        methods=list(ENCODER_TRIALS), primary=[CYCLE, "temperature"], base_method="msl_replay",
        inner_seeds=list(INNER_SEEDS), outer_seeds=list(SEEDS), rounds=ROUNDS,
        split_hashes={f"{fold}/{split}": digest(base / f"fold_{fold}" / split / "split.json")
                      for split in SPLITS for fold in SESSIONS}))
    inputs = []
    for fold in SESSIONS:
        folder = base / f"fold_{fold}"
        inputs.append(folder / "calibration.json")
        for split in SPLITS:
            src = folder / split / "preparation/iemocap"
            inputs.extend(src / name for name in ("partition.json", "formal_modality.csv",
                                                  "discovery/assignments.csv"))
            encoders = sorted((src / "encoders").glob("client_*.pt"))
            if len(encoders) != 30:
                raise ValueError(f"incomplete pretraining at {src}")
            inputs.extend(encoders)
    lock_json(root / "inputs.json", {str(p.relative_to(base)): digest(p) for p in inputs})


def train(base, root, device, worker=0, workers=1):
    if not 0 <= worker < workers:
        raise ValueError("expected 0 <= worker < workers")
    protocol(base, root)
    for fold, split, method, seed in list(jobs())[worker::workers]:
        validate_split(base, fold, split)
        sub = Path(f"fold_{fold}") / split
        print(time.strftime("%F %T"), sub, method, seed, flush=True)
        path = train_formal("iemocap", method, seed, base / sub / "preparation",
                            root / sub / "training/M1", device=device, rounds=ROUNDS, eval_every=ROUNDS)
        if not path.with_suffix(".heads.pt").is_file() or not path.with_suffix(".json").is_file():
            raise ValueError(f"missing diagnostics for {path}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    args = parser.parse_args()
    train(args.base, args.root, args.device, args.worker, args.workers)
