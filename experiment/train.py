#!/usr/bin/env python3
"""Train formal discovery conditions and opt-in comparison baselines."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from msl.protocol import (COMPARISON_METHODS, DEFAULT_TRAIN_METHODS, EVAL_EVERY, FEDERATED_METHODS, OPTIMIZED_METHODS,
                          ENCODER_TRIALS, FUSION_TRIALS, PROTOTYPE_TRIALS, RELIABILITY_TRIALS, ROBUST_CONDITIONS, ROUNDS, SEEDS, TRAIN_CONDITIONS,
                          dataset_names, scheduling_multipliers)

HEAD_TRIALS = (*FUSION_TRIALS, *RELIABILITY_TRIALS, *ENCODER_TRIALS)
METHODS = (*DEFAULT_TRAIN_METHODS, *COMPARISON_METHODS, "isodata_mean", *OPTIMIZED_METHODS, *PROTOTYPE_TRIALS, *HEAD_TRIALS)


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
            discovery_method = method if method in TRAIN_CONDITIONS and method != "random" else "isodata"
            if method in ROBUST_CONDITIONS:
                discovery_method = "robust"
            if discovery_method not in discovered:
                raise ValueError(f"{dataset}/{method} requires {discovery_method} assignments in {assignments}")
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
                "scheduling": {"random": "uniform_all_clients", "fedavg_lf": "uniform_all_clients",
                               "cool_inspired": "known_modality_mocs"}.get(method, "per_predicted_cluster"),
                "fusion": {**dict.fromkeys((*RELIABILITY_TRIALS, *ENCODER_TRIALS), "group_heads"),
                           "random": "uniform_mean", "isodata_mean": "uniform_mean",
                           "fedavg_lf": "known_modality_mean_probability",
                           "cool_inspired": "class_resampled_attention",
                           "msl_heads": "group_heads", "msl_heads_sync": "group_heads"}.get(method, "predicted_cluster_slots"),
            })
    path = metrics / "schedule_budget.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    # A second invocation can add baselines to an existing training directory.
    if path.exists():
        updated = {(row["dataset"], row["method"]) for row in rows}
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(row for row in csv.DictReader(handle)
                        if (row["dataset"], row["method"]) not in updated)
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
    parser.add_argument("--source-root", type=Path, help="reuse an existing preparation/ directory read-only")
    parser.add_argument("--encoder-ablation", action="store_true",
                        help="Pair trainable and frozen ISODATA encoders under grouped and uniform sampling (M1)")
    args = parser.parse_args()
    if args.rounds < 0 or args.eval_every < 1 or args.rounds % args.eval_every:
        parser.error("rounds must be a non-negative multiple of a positive eval-every")
    if args.encoder_ablation and (args.method or args.clients_per_cluster not in (None, [1])):
        parser.error("--encoder-ablation runs its own four conditions at M1. Omit --method and --clients-per-cluster.")
    return args


def main() -> int:
    args = parse_args()
    names = tuple(args.dataset or dataset_names())
    methods = tuple(args.method or DEFAULT_TRAIN_METHODS)
    if set(methods).intersection(HEAD_TRIALS) and (names != ("iemocap",) or args.clients_per_cluster not in (None, [1])):
        raise ValueError("fusion trials require --dataset iemocap and one client per cluster")
    seeds = tuple(args.seed or SEEDS)
    multipliers = tuple(args.clients_per_cluster or (1,))
    source = args.source_root or args.output_root / "preparation"
    metrics = args.output_root / "training"
    if args.rounds != ROUNDS or args.eval_every != EVAL_EVERY:
        metrics = args.output_root / "development" / f"r{args.rounds}_e{args.eval_every}" / "training"
    if any(not (source / name / "discovery" / "assignments.csv").is_file() for name in names):
        raise FileNotFoundError("prepared discovery artifacts are absent; run `python experiment/prepare.py` first")
    if args.encoder_ablation:
        from msl.split_learning.ablation import train_encoder_pair

        destination = metrics.parent / "ablations" / "encoder" / "M1"
        for name in names:
            for seed in seeds:
                for sampling in ("grouped", "uniform"):
                    train_encoder_pair(name, seed, sampling, source, destination, args.device,
                                       args.rounds, args.eval_every)
        return 0
    from msl.baselines.hdc.train import train_hdc
    from msl.baselines.federated import train_federated
    from msl.baselines.load_balance.train import train_lb
    from msl.evaluation.csv import validate_formal_csv
    from msl.split_learning.runner import train_formal

    for multiplier in multipliers:
        # M is the first result index for all scheduling-scale experiments.
        multiplier_metrics = metrics / f"M{multiplier}"
        write_schedule_budget(source, multiplier_metrics, names, methods, multiplier)
        for dataset in names:
            for method in methods:
                for seed in seeds:
                    if method in FEDERATED_METHODS:
                        path = train_federated(dataset, method, seed, source, multiplier_metrics, args.device,
                                               multiplier=multiplier, rounds=args.rounds, eval_every=args.eval_every)
                    elif method in TRAIN_CONDITIONS or method in ("mu_splitfed", "isodata_mean", *OPTIMIZED_METHODS, *PROTOTYPE_TRIALS, *HEAD_TRIALS):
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
