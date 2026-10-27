#!/usr/bin/env python3
"""Validate formal CSVs without changing experiment artifacts."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from msl.protocol import TRAIN_CONDITIONS, dataset_names, SEEDS
from msl.train.formal_results import validate_formal_csv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--expected-runs", type=int, default=None)
    args = parser.parse_args()
    paths = [args.results_root / ds / method / f"seed_{seed}.csv" for ds in dataset_names() for method in TRAIN_CONDITIONS for seed in SEEDS]
    present = [path for path in paths if path.exists()]
    for path in present: validate_formal_csv(path, args.rounds, args.eval_every)
    if args.expected_runs is not None and len(present) != args.expected_runs:
        raise SystemExit(f"expected {args.expected_runs} CSVs, found {len(present)}")
    print(f"validated {len(present)} CSV files")
if __name__ == "__main__": main()
