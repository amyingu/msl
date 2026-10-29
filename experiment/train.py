#!/usr/bin/env python3
"""Train six discovery conditions plus independent LB and HDC baselines."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from msl.protocol import EVAL_EVERY, ROUNDS, SEEDS, TRAIN_CONDITIONS, dataset_names

METHODS = (*TRAIN_CONDITIONS, "load_balance", "hdc")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=dataset_names(), action="append")
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--seed", choices=SEEDS, type=int, action="append")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/formal"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    names = tuple(args.dataset or dataset_names())
    methods = tuple(args.method or METHODS)
    seeds = tuple(args.seed or SEEDS)
    source = args.output_root / "preparation"
    metrics = args.output_root / "training"
    if args.rounds != ROUNDS or args.eval_every != EVAL_EVERY:
        metrics = args.output_root / "development" / f"r{args.rounds}_e{args.eval_every}" / "training"
    if any(not (source / name / "discovery" / "assignments.csv").is_file() for name in names):
        raise FileNotFoundError("prepared discovery artifacts are absent; run `python experiment/prepare.py` first")
    from msl.baselines.hdc.train import train_hdc
    from msl.baselines.load_balance.train import train_lb
    from msl.evaluation.csv import validate_formal_csv
    from msl.split_learning.runner import train_formal

    for dataset in names:
        for method in methods:
            for seed in seeds:
                if method in TRAIN_CONDITIONS:
                    path = train_formal(dataset, method, seed, source, metrics, args.device, rounds=args.rounds, eval_every=args.eval_every)
                elif method == "load_balance":
                    result = train_lb(dataset, seed, source, device=args.device, results_root=metrics, rounds=args.rounds, eval_every=args.eval_every)
                    path = Path(result["csv"])
                else:
                    # HDC is prepared once from the fixed client split.  Its static
                    # encoded cache is preparation data, not a training result.
                    result = train_hdc(dataset, "isodata", seed, source, source, device=args.device, results_root=metrics, rounds=args.rounds, eval_every=args.eval_every)
                    path = Path(result["csv"])
                validate_formal_csv(path, args.rounds, args.eval_every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
