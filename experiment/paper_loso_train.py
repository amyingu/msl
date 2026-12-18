"""Native IEMOCAP baselines on the existing leave-one-session-out splits.

Run from repository root. No changes to the shared preparations. The original
ISODATA membership is reconstructed separately for MU-SplitFed and for the
scalar RandomSL participant budget. The original S5 curves are checked in
paper_loso_results before use.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from experiment.iemocap_loso import ROOT as BASE, SESSIONS, lock_json, validate_split
from experiment.submission.common import digest
from msl.baselines.federated import train_federated
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import EVAL_EVERY, ROUNDS, SEEDS
from msl.split_learning.runner import train_formal

ROOT = Path("outputs/paper-loso-v1")
FIXED = Path("outputs/iemocap-v1")
METHODS = ("msl_robust", "cool_inspired", "random", "mu_splitfed")


def jobs():
    return [(f, method, seed) for method in METHODS for f in SESSIONS[:-1] for seed in SEEDS]


def source(f):
    return BASE / f"fold_{f}/outer/preparation"


def split_hashes(f):
    validate_split(BASE, f, "outer")
    base = source(f) / "iemocap"
    names = ["partition.json", "formal_modality.csv", "discovery/assignments.csv"]
    encoders = sorted((base / "encoders").glob("client_*.pt"))
    if len(encoders) != 30:
        raise ValueError("missing encoders")
    return {str(p.relative_to(base)): digest(p) for p in [*(base / n for n in names), *encoders]}


def register(root):
    lock_json(root / "protocol.json", dict(
        methods=list(METHODS), jobs=[list(x) for x in jobs()], existing_s5=str(FIXED),
        seeds=list(SEEDS), rounds=ROUNDS, eval_every=EVAL_EVERY, batch=32, participants=3,
        mask="complete", inference="native", splits={str(f): split_hashes(f) for f in SESSIONS}))


def train(root, worker, workers, device, phase):
    if not 0 <= worker < workers or phase not in ("all", "robust", "isodata"):
        raise ValueError("invalid worker or phase")
    register(root)
    for f, method, seed in jobs()[worker::workers]:
        original = method in ("random", "mu_splitfed")
        if phase != "all" and phase != ("isodata" if original else "robust"):
            continue
        prep = source(f)
        if original:
            from experiment.paper_loso_discovery import checked_source
            prep = checked_source(root, f)
        start = time.monotonic()
        print(time.strftime("%T"), f, method, seed, flush=True)
        runner = train_federated if method == "cool_inspired" else train_formal
        extra = dict(budget_source="robust") if method == "cool_inspired" else {}
        path = runner("iemocap", method, seed, prep, root / f"fold_{f}/training/M1",
                      device=device, rounds=ROUNDS, eval_every=EVAL_EVERY, **extra)
        rows = validate_formal_csv(path)
        print(time.strftime("%T"), "run checked", f, method, seed, len(rows), rows[-1],
              "seconds", round(time.monotonic() - start, 1), flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--phase", choices=("all", "robust", "isodata"), default="all")
    a = p.parse_args()
    train(a.root, a.worker, a.workers, a.device, a.phase)
