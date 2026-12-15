"""Single-factor loss-weighting trial with the original cycling batches and optimizer schedule."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from experiment.iemocap_encoder import BASE, ROOT as ENCODER, CYCLE, protocol
from experiment.iemocap_fusion import INNER_SEEDS
from experiment.iemocap_loso import SESSIONS, SPLITS, lock_json, validate_split
from experiment.iemocap_loso_checks import check_budget
from experiment.submission.common import digest
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import SEEDS, ROUNDS
from msl.split_learning.common import _load_assignments
from msl.split_learning.runner import train_formal
from msl.split_learning.scheduling import canonicalize_groups

ROOT = Path("outputs/iemocap-accuracy-v1")
WEIGHTED = "msl_cycle_sqrt"


def path_for(root, fold, split, seed):
    return root / f"fold_{fold}/{split}/training/M1/iemocap/{CYCLE}/seed_{seed}.sqrt.csv"


def check_trial(root, f, split, seed):
    p = path_for(root, f, split, seed)
    rel = Path(f"fold_{f}") / split
    ref = ENCODER / rel / f"training/M1/iemocap/{CYCLE}/seed_{seed}.csv"
    if validate_formal_csv(p, ROUNDS, ROUNDS)[0] != validate_formal_csv(ref, ROUNDS, ROUNDS)[0]:
        raise ValueError("different initial state")
    audit, old = [json.loads(path.with_suffix(".json").read_text()) for path in (p, ref)]
    groups = canonicalize_groups(_load_assignments(BASE / rel / "preparation/iemocap/discovery/assignments.csv",
                                                  "robust"))
    check_budget(audit, CYCLE, seed, groups)
    if any(audit[k] != old[k] for k in old if k != "rounds"):
        raise ValueError("training protocol drift")
    for a, b in zip(audit["rounds"], old["rounds"], strict=True):
        if any(a[k] != b[k] for k in b if k != "server_compute_s"):
            raise ValueError("client schedule changed")
    counts = json.loads((BASE / rel / "split.json").read_text())["train"]["class_counts"]
    weights = torch.tensor(counts, dtype=torch.double).sqrt()
    if (audit["client_class_counts"] != [3 * c for c in counts] or audit["loss_weighting"] != "sqrt_frequency"
            or not torch.allclose(torch.tensor(audit["loss_weights"]).double(), weights / weights.mean(), rtol=1e-6)):
        raise ValueError("weights do not match the training-only counts")
    return p


def train(root, device, worker, workers):
    if not 0 <= worker < workers or root.resolve() in (BASE.resolve(), ENCODER.resolve()):
        raise ValueError("invalid worker or root")
    protocol(BASE, ENCODER)
    jobs = [(f, split, s) for split in SPLITS for f in SESSIONS
            for s in (INNER_SEEDS if split == "inner" else SEEDS)]
    lock_json(root / "training_protocol.json", dict(method=WEIGHTED, jobs=list(map(list, jobs)), source=digest(ENCODER/"inputs.json"),
              loss="sqrt_frequency", original=CYCLE, rounds=ROUNDS, evaluation=[0, ROUNDS]))
    for f, split, seed in jobs[worker::workers]:
        validate_split(BASE, f, split)
        rel = Path(f"fold_{f}") / split
        print(time.strftime("%T"), rel, seed, flush=True)
        path = train_formal("iemocap", CYCLE, seed, BASE / rel / "preparation", root / rel / "training/M1",
                            device=device, rounds=ROUNDS, eval_every=ROUNDS, sqrt_frequency=True)
        if path != check_trial(root, f, split, seed) or not path.with_suffix(".heads.pt").is_file():
            raise ValueError("incomplete trial")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("verified", worker, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--worker", type=int, default=0)
    args = p.parse_args()
    train(args.root, args.device, args.worker, args.workers)
