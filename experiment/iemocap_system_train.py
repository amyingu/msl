"""Capture checkpoint-specific calibration and test logits on the locked IEMOCAP folds."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from experiment.iemocap_encoder import BASE, ROOT as ENCODER, CYCLE
from experiment.iemocap_fusion import INNER_SEEDS
from experiment.iemocap_loso import SESSIONS, SPLITS, lock_json, validate_split
from experiment.iemocap_loso_train import FED
from experiment.submission.common import digest
from msl.baselines.federated import train_federated
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import SEEDS, EVAL_EVERY, ROUNDS
from msl.split_learning.runner import train_formal

ROOT = Path("outputs/iemocap-system-v1")
CHECKPOINTS = tuple(range(0, ROUNDS + 1, EVAL_EVERY))
METHODS = (CYCLE, FED)
THRESHOLDS = (.60, .65, .70)


def jobs():
    for split in SPLITS:
        for f in SESSIONS:
            for seed in INNER_SEEDS if split == "inner" else SEEDS:
                for m in METHODS:
                    yield f, split, m, seed


def check_replay(path, ref):
    old, new = validate_formal_csv(ref, ROUNDS, ROUNDS), validate_formal_csv(path)
    if old != [new[0], new[-1]]:
        raise ValueError(f"endpoint mismatch: {path}")
    original, current = [torch.load(p.with_suffix(".heads.pt"), map_location="cpu",
                                    weights_only=True) for p in (ref, path)]
    if (tuple(current.get("history", {})) != CHECKPOINTS
            or any(not torch.equal(original[k], current[k]) for k in ("labels", "slot_ids", "logits"))
            or not torch.equal(current["history"][ROUNDS], original["logits"])):
        raise ValueError(f"history or reference prediction mismatch: {path}")


def train(root, worker, workers, device):
    if not 0 <= worker < workers or root.resolve() in (BASE.resolve(), ENCODER.resolve()):
        raise ValueError("invalid worker or output root")
    lock_json(root / "protocol.json", dict(methods=list(METHODS), checkpoints=list(CHECKPOINTS),
              thresholds=list(THRESHOLDS), primary="temperature", inputs=digest(ENCODER/"inputs.json"),
              outer=digest(ENCODER/"outer_hashes.json")))
    for f, split, method, seed in list(jobs())[worker::workers]:
        validate_split(BASE, f, split)
        rel = Path(f"fold_{f}") / split
        print(time.strftime("%F %T"), rel, method, seed, flush=True)
        run = train_federated if method == FED else train_formal
        extra = dict(capture_heads=True, budget_source="robust") if method == FED else {}
        path = run("iemocap", method, seed, BASE / rel / "preparation", root / rel / "training/M1",
                   device=device, capture_history=True, **extra)
        ref = (BASE if method == FED else ENCODER) / path.relative_to(root)
        check_replay(path, ref)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    train(args.root, args.worker, args.workers, args.device)
