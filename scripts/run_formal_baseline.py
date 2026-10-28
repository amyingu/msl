#!/usr/bin/env python3
"""Run one real LB or static-HDC baseline and emit a formal metric CSV."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.baselines.load_balance.train import train_lb
from msl.baselines.hdc.train import train_hdc
from msl.protocol import dataset_names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", choices=("load_balance", "hdc"), required=True)
    parser.add_argument("--dataset", choices=dataset_names(), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True, help="separate HDC cache / run-local cache directory")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=10)
    args = parser.parse_args()
    train = train_lb if args.baseline == "load_balance" else train_hdc
    result = train(
        args.dataset, args.seed, args.source_root, args.run_root,
        device=args.device, multiplier=1, results_root=args.results_root,
        rounds=args.rounds, eval_every=args.eval_every,
    ) if args.baseline == "load_balance" else train(
        args.dataset, "isodata", args.seed, args.source_root, args.run_root,
        device=args.device, multiplier=1, results_root=args.results_root,
        rounds=args.rounds, eval_every=args.eval_every,
    )
    print(result.get("csv", result))


if __name__ == "__main__":
    main()
