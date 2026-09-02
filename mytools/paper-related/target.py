#!/usr/bin/env python3
"""Generate target-reaching round and speedup table for one dataset."""

from __future__ import annotations

import argparse
from typing import Any

from paper_result_utils import (
    FORMAL_UNITS,
    TARGET_RATIOS,
    add_common_dataset_args,
    add_training_args,
    default_output_root,
    display_method,
    fmt_avg_std,
    read_csv,
    read_json,
    safe_float,
    training_run_dir,
    write_csv,
)


def first_round_at_target(curve: list[dict[str, str]], target: float, metric: str) -> int | None:
    hit = next((row for row in curve if safe_float(row[metric]) >= target), None)
    return None if hit is None else int(hit["round"])


def build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = []
    for method in args.methods:
        for ratio in args.target_ratios:
            rounds = []
            speedups = []
            for unit in FORMAL_UNITS[args.dataset]:
                oracle_dir = training_run_dir(args.results_root, args.dataset, args.clients_per_modality, args.clients_per_round, unit, "oracle", args.fusion)
                oracle_final = safe_float(read_json(oracle_dir / "metrics_final.json")[args.metric])
                target_value = float(ratio) * oracle_final
                random_dir = training_run_dir(args.results_root, args.dataset, args.clients_per_modality, args.clients_per_round, unit, "random", args.fusion)
                random_round = first_round_at_target(read_csv(random_dir / "convergence.csv"), target_value, args.metric)
                run_dir = training_run_dir(args.results_root, args.dataset, args.clients_per_modality, args.clients_per_round, unit, method, args.fusion)
                method_round = first_round_at_target(read_csv(run_dir / "convergence.csv"), target_value, args.metric)
                if method_round is not None:
                    rounds.append(float(method_round))
                if random_round is not None and method_round is not None:
                    speedups.append(float(random_round) / float(method_round))
            rows.append(
                {
                    "method": display_method(method),
                    "target_ratio": f"{float(ratio):.4f}",
                    "round": fmt_avg_std(rounds),
                    "speedup": fmt_avg_std(speedups),
                }
            )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate target-reaching table for one dataset.")
    add_common_dataset_args(parser)
    add_training_args(parser)
    parser.add_argument("--metric", choices=("macro_f1", "weighted_f1", "accuracy"), default="macro_f1")
    parser.add_argument("--target-ratios", nargs="+", type=float, default=list(TARGET_RATIOS))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = args.output_root or default_output_root(args.dataset, args.clients_per_modality, "target", args.clients_per_round)
    rows = build_rows(args)
    write_csv(output_root / f"target_{args.dataset}_{args.fusion}.csv", rows, ["method", "target_ratio", "round", "speedup"], args.overwrite)
    print("TARGET_RESULTS = READY")
    print(f"output_root = {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
