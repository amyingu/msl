#!/usr/bin/env python3
"""Single entry: prepare → search → discover → train → summarize."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.data.pipeline import build_holdout
from msl.discovery.stage import build_fingerprints, discover, search_thresholds
from msl.protocol import DATASETS, SEEDS, TRAIN_CONDITIONS, budgets_for, dataset_names
from msl.report import summarize
from msl.train.trainer import train_one


def _jobs(name: str | None) -> list[str]:
    return list(dataset_names()) if name in (None, "all") else [name]


def _ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _reset_incomplete(run_dir: Path) -> None:
    if run_dir.exists() and not _ready(run_dir / "metrics_final.json"):
        shutil.rmtree(run_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", choices=["all", *dataset_names()])
    parser.add_argument("--phase", default="all", choices=("all", "prepare", "search", "discover", "train", "summarize"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--condition", choices=TRAIN_CONDITIONS)
    parser.add_argument("--budget", type=int, help="One of Q, Q+1, 2Q. Default: all three.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    jobs = _jobs(args.dataset)
    root = args.output_root
    if args.phase in ("all", "prepare"):
        for dataset in jobs:
            dest = root / dataset / DATASETS[dataset]["unit"]
            if _ready(dest / "fingerprints" / "standardized.csv") and _ready(dest / "dataset.pt"):
                print(f"prepare skip {dataset}", flush=True)
                continue
            print(f"prepare {dataset}", flush=True)
            build_holdout(dataset, root)
            build_fingerprints(dataset, root)
    if args.phase in ("all", "search"):
        for dataset in jobs:
            selected = root / dataset / DATASETS[dataset]["unit"] / "isodata_search" / "selected_config.json"
            if _ready(selected):
                print(f"search skip {dataset}", flush=True)
                continue
            print(f"search {dataset}", flush=True)
            search_thresholds(dataset, root)
    if args.phase in ("all", "discover"):
        for dataset in jobs:
            dest = root / dataset / DATASETS[dataset]["unit"]
            if _ready(dest / "discovery" / "isodata" / "metrics.json"):
                print(f"discover skip {dataset}", flush=True)
                continue
            overlay = json.loads((dest / "isodata_search" / "selected_config.json").read_text())
            print(f"discover {dataset}", flush=True)
            discover(dataset, root, overlay)
    if args.phase in ("all", "train"):
        seeds = SEEDS if args.seed is None else (args.seed,)
        conditions = TRAIN_CONDITIONS if args.condition is None else (args.condition,)
        for dataset in jobs:
            unit = DATASETS[dataset]["unit"]
            budgets = budgets_for(dataset) if args.budget is None else (args.budget,)
            for budget in budgets:
                for seed in seeds:
                    for condition in conditions:
                        run_dir = root / dataset / unit / "training" / f"B{budget}" / f"seed_{seed}" / condition
                        if _ready(run_dir / "metrics_final.json"):
                            print(f"train skip {dataset} B{budget} seed={seed} {condition}", flush=True)
                            continue
                        _reset_incomplete(run_dir)
                        print(f"train {dataset} B{budget} seed={seed} {condition}", flush=True)
                        train_one(dataset, condition, seed, root, device=args.device, budget=budget)
    if args.phase in ("all", "summarize"):
        summarize(root)


if __name__ == "__main__":
    main()
