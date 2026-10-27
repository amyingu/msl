#!/usr/bin/env python3
"""Run one formal dataset/method/seed combination; output one CSV."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from msl.protocol import dataset_names, TRAIN_CONDITIONS
from msl.train.formal_trainer import train_formal

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=dataset_names())
    parser.add_argument("--method", required=True, choices=TRAIN_CONDITIONS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--source-root", type=Path, required=True, help="read-only scheduling snapshot root")
    parser.add_argument("--results-root", type=Path, default=Path("local/results/formal"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--rounds", type=int, default=200, help="development override; formal runs use 200")
    parser.add_argument("--eval-every", type=int, default=10)
    args = parser.parse_args()
    print(train_formal(args.dataset, args.method, args.seed, args.source_root,
                       args.results_root, device=args.device, rounds=args.rounds, eval_every=args.eval_every))

if __name__ == "__main__":
    main()
