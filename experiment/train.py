#!/usr/bin/env python3
"""Train six discovery conditions plus independent LB and HDC baselines."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from msl.protocol import EVAL_EVERY, ROUNDS, SEEDS, TRAIN_CONDITIONS, dataset_names, scheduling_multipliers

METHODS = (*TRAIN_CONDITIONS, "load_balance", "hdc")


def write_schedule_budget(source: Path, metrics: Path, datasets: tuple[str, ...], methods: tuple[str, ...], multiplier: int) -> Path:
    """Write the exact per-round scheduling budget beside the matching CSVs."""
    rows = []
    for dataset in datasets:
        assignments = source / dataset / "discovery" / "assignments.csv"
        with assignments.open(newline="", encoding="utf-8") as handle:
            discovered = {}
            for row in csv.DictReader(handle):
                discovered.setdefault(str(row["method"]), set()).add(int(row["pred_cluster"]))
        for method in methods:
            discovery_method = "isodata" if method in {"random", "load_balance", "hdc"} else method
            q_hat = len(discovered[discovery_method])
            if q_hat <= 0:
                raise ValueError(f"no discovered groups for {dataset}/{discovery_method}")
            rows.append({
                "dataset": dataset,
                "method": method,
                "discovery_method": discovery_method,
                "clients_per_cluster": multiplier,
                "q_hat": q_hat,
                "clients_per_round": multiplier * q_hat,
                "scheduling": "uniform_all_clients" if method == "random" else "per_predicted_cluster",
                "fusion": "uniform_mean" if method == "random" else "predicted_cluster_slots",
            })
    path = metrics / "schedule_budget.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=dataset_names(), action="append")
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--seed", choices=SEEDS, type=int, action="append")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--clients-per-cluster", type=int, choices=scheduling_multipliers(), action="append", help="repeat to run scale ablations")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/formal"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    names = tuple(args.dataset or dataset_names())
    methods = tuple(args.method or METHODS)
    seeds = tuple(args.seed or SEEDS)
    multipliers = tuple(args.clients_per_cluster or (1,))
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

    for multiplier in multipliers:
        # M=1 is the main protocol. Larger values are explicit scale ablations.
        multiplier_metrics = metrics if multiplier == 1 else metrics.parent / "scale" / f"m{multiplier}" / "training"
        write_schedule_budget(source, multiplier_metrics, names, methods, multiplier)
        for dataset in names:
            for method in methods:
                for seed in seeds:
                    if method in TRAIN_CONDITIONS:
                        path = train_formal(dataset, method, seed, source, multiplier_metrics, args.device, multiplier=multiplier, rounds=args.rounds, eval_every=args.eval_every)
                    elif method == "load_balance":
                        result = train_lb(dataset, seed, source, device=args.device, multiplier=multiplier, results_root=multiplier_metrics, rounds=args.rounds, eval_every=args.eval_every)
                        path = Path(result["csv"])
                    else:
                        result = train_hdc(dataset, "isodata", seed, source, source, device=args.device, multiplier=multiplier, results_root=multiplier_metrics, rounds=args.rounds, eval_every=args.eval_every)
                        path = Path(result["csv"])
                    validate_formal_csv(path, args.rounds, args.eval_every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
