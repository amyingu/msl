#!/usr/bin/env python3
"""Load-balancing neural baseline: ISODATA, B=Q, interleaved labels, n_k prefix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.d2d.lb_train import RUN_DIRNAME, train_lb
from msl.device import resolve_device
from msl.protocol import DATASETS, SEEDS, dataset_names, main_budget


def _jobs(name: str | None) -> list[str]:
    return list(dataset_names()) if name in (None, "all") else [name]


def summarize(output_root: Path) -> None:
    rows = []
    for dataset in dataset_names():
        unit = DATASETS[dataset]["unit"]
        budget = main_budget(dataset)
        for seed in SEEDS:
            path = output_root / dataset / unit / RUN_DIRNAME / f"B{budget}" / f"seed_{seed}" / "isodata" / "metrics_final.json"
            if not path.exists():
                continue
            final = json.loads(path.read_text())
            neural = output_root / dataset / unit / "training" / f"B{budget}" / f"seed_{seed}" / "isodata" / "metrics_final.json"
            neural_acc = json.loads(neural.read_text())["accuracy"] if neural.exists() else None
            rows.append(
                {
                    "dataset": dataset,
                    "budget": budget,
                    "seed": seed,
                    "lb_accuracy": final["accuracy"],
                    "lb_macro_f1": final["macro_f1"],
                    "mean_token_coverage": final.get("mean_token_coverage"),
                    "neural_accuracy": neural_acc,
                }
            )
    (output_root / "lb_comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = [
        "# Load-balancing vs neural ISODATA (B=Q)",
        "",
        "| dataset | B | seed | LB Acc | LB macro-F1 | token cov. | neural Acc |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        neural = "N/A" if row["neural_accuracy"] is None else f"{row['neural_accuracy']:.4f}"
        cov = "N/A" if row["mean_token_coverage"] is None else f"{row['mean_token_coverage']:.3f}"
        lines.append(
            f"| {row['dataset']} | {row['budget']} | {row['seed']} | {row['lb_accuracy']:.4f} | "
            f"{row['lb_macro_f1']:.4f} | {cov} | {neural} |"
        )
    (output_root / "LB_REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", choices=["all", *dataset_names()])
    parser.add_argument("--phase", default="all", choices=("all", "train", "summarize"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    jobs = _jobs(args.dataset)
    root = args.output_root
    resolve_device(args.device)
    if args.phase in ("all", "train"):
        seeds = SEEDS if args.seed is None else (args.seed,)
        for dataset in jobs:
            unit = DATASETS[dataset]["unit"]
            budget = main_budget(dataset)
            for seed in seeds:
                run_dir = root / dataset / unit / RUN_DIRNAME / f"B{budget}" / f"seed_{seed}" / "isodata"
                if run_dir.is_dir() and (run_dir / "metrics_final.json").is_file():
                    print(f"lb skip {dataset} B{budget} seed={seed} isodata", flush=True)
                    continue
                if run_dir.exists():
                    shutil.rmtree(run_dir)
                print(f"lb train {dataset} B{budget} seed={seed} isodata", flush=True)
                train_lb(dataset, seed, root, device=args.device)
    if args.phase in ("all", "summarize"):
        summarize(root)


if __name__ == "__main__":
    main()
