#!/usr/bin/env python3
"""Run formal four-policy D2D traces, summaries, and figures."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.d2d.formal import FORMAL_ROOT, RUN_ROOT, SOURCE_ROOT, simulate_dataset
from msl.results.d2d import export_d2d_results
from msl.protocol import budgets_for, dataset_names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", choices=["all", *dataset_names()])
    parser.add_argument("--budget", type=int)
    parser.add_argument("--phase", default="all", choices=("all", "trace", "report"))
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--trace-root", type=Path, default=FORMAL_ROOT)
    parser.add_argument("--output-root", type=Path, default=Path("output/d2d"))
    args = parser.parse_args()
    datasets = dataset_names() if args.dataset == "all" else (args.dataset,)
    if args.phase in ("all", "trace"):
        for dataset in datasets:
            budgets = budgets_for(dataset) if args.budget is None else (args.budget,)
            for budget in budgets:
                print(f"d2d trace {dataset} B={budget}", flush=True)
                simulate_dataset(dataset, budget, args.source_root, args.run_root, args.trace_root)
    if args.phase in ("all", "report"):
        export_d2d_results(args.trace_root, args.output_root, datasets)


if __name__ == "__main__":
    main()
