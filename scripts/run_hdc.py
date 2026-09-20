#!/usr/bin/env python3
"""Static-HDC baseline: same hold-out split, clustering, schedule, slot-concat, and budgets as the neural run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.device import resolve_device
from msl.hdc.config import RUN_DIRNAME
from msl.hdc.select import select_encodings, selection_path
from msl.hdc.train import train_hdc
from msl.protocol import DATASETS, SEEDS, TRAIN_CONDITIONS, budgets_for, dataset_names, main_budget


def _jobs(name: str | None) -> list[str]:
    return list(dataset_names()) if name in (None, "all") else [name]


def summarize(output_root: Path) -> None:
    rows = []
    for dataset in dataset_names():
        unit = DATASETS[dataset]["unit"]
        for budget in budgets_for(dataset):
            for seed in SEEDS:
                for condition in TRAIN_CONDITIONS:
                    path = output_root / dataset / unit / RUN_DIRNAME / f"B{budget}" / f"seed_{seed}" / condition / "metrics_final.json"
                    if not path.exists():
                        continue
                    final = json.loads(path.read_text())
                    neural = (
                        output_root / dataset / unit / "training" / f"B{budget}" / f"seed_{seed}" / condition / "metrics_final.json"
                    )
                    neural_acc = json.loads(neural.read_text())["accuracy"] if neural.exists() else None
                    rows.append(
                        {
                            "dataset": dataset,
                            "budget": budget,
                            "main_table": budget == main_budget(dataset),
                            "seed": seed,
                            "condition": condition,
                            "hdc_accuracy": final["accuracy"],
                            "hdc_macro_f1": final["macro_f1"],
                            "neural_accuracy": neural_acc,
                        }
                    )
    (output_root / "hdc_comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = [
        "# Static-HDC vs neural (hold-out slot-concat)",
        "",
        "| dataset | B | main | seed | method | HDC Acc | HDC macro-F1 | neural Acc |",
        "|---|---:|---|---:|---|---:|---:|---:|",
    ]
    for row in rows:
        neural = "N/A" if row["neural_accuracy"] is None else f"{row['neural_accuracy']:.4f}"
        lines.append(
            f"| {row['dataset']} | {row['budget']} | {int(row['main_table'])} | {row['seed']} | {row['condition']} | "
            f"{row['hdc_accuracy']:.4f} | {row['hdc_macro_f1']:.4f} | {neural} |"
        )
    (output_root / "HDC_REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", choices=["all", *dataset_names()])
    parser.add_argument("--phase", default="all", choices=("all", "select", "train", "summarize"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--condition", choices=TRAIN_CONDITIONS)
    parser.add_argument("--budget", type=int, help="One of Q, Q+1, 2Q. Default: all three.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    jobs = _jobs(args.dataset)
    root = args.output_root
    device = resolve_device(args.device)
    if args.phase in ("all", "select"):
        for dataset in jobs:
            path = selection_path(root, dataset)
            if path.exists():
                print(f"hdc select exists, skip {dataset}", flush=True)
                continue
            print(f"hdc select {dataset}", flush=True)
            select_encodings(dataset, root, device)
    if args.phase in ("all", "train"):
        seeds = SEEDS if args.seed is None else (args.seed,)
        conditions = TRAIN_CONDITIONS if args.condition is None else (args.condition,)
        for dataset in jobs:
            unit = DATASETS[dataset]["unit"]
            selected = budgets_for(dataset) if args.budget is None else (args.budget,)
            for budget in selected:
                for seed in seeds:
                    for condition in conditions:
                        run_dir = root / dataset / unit / RUN_DIRNAME / f"B{budget}" / f"seed_{seed}" / condition
                        if run_dir.is_dir() and (run_dir / "metrics_final.json").is_file():
                            print(f"hdc skip {dataset} B{budget} seed={seed} {condition}", flush=True)
                            continue
                        if run_dir.exists():
                            shutil.rmtree(run_dir)
                        print(f"hdc train {dataset} B{budget} seed={seed} {condition}", flush=True)
                        train_hdc(dataset, condition, seed, root, device=args.device, budget=budget)
    if args.phase in ("all", "summarize"):
        summarize(root)


if __name__ == "__main__":
    main()
