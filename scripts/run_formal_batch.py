#!/usr/bin/env python3
"""Sequential, restart-safe launcher for the frozen 72-run formal SL matrix."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from msl.protocol import TRAIN_CONDITIONS, dataset_names, SEEDS
from msl.train.formal_trainer import train_formal

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=Path("local/results/formal"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dataset", choices=dataset_names())
    parser.add_argument("--method", choices=TRAIN_CONDITIONS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    for dataset in ((args.dataset,) if args.dataset else dataset_names()):
        for method in ((args.method,) if args.method else TRAIN_CONDITIONS):
            for seed in ((args.seed,) if args.seed else SEEDS):
                print(train_formal(dataset, method, seed, args.source_root, args.results_root, args.device), flush=True)
if __name__ == "__main__": main()
