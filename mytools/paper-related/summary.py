#!/usr/bin/env python3
"""Generate final performance and modality coverage summary for one dataset."""

from __future__ import annotations

import argparse
from typing import Any

from paper_result_utils import (
    FORMAL_UNITS,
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


def full_coverage_rate(run_dir) -> float:
    posthoc = read_csv(run_dir / "posthoc_coverage.csv")
    return sum(int(row["full_true_modality_coverage"]) for row in posthoc) / len(posthoc)


def build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = []
    for method in args.methods:
        values = {"macro_f1": [], "accuracy": [], "weighted_f1": [], "full_true_modality_coverage_rate": []}
        for unit in FORMAL_UNITS[args.dataset]:
            run_dir = training_run_dir(args.results_root, args.dataset, args.clients_per_modality, args.clients_per_round, unit, method, args.fusion)
            final = read_json(run_dir / "metrics_final.json")
            values["macro_f1"].append(safe_float(final["macro_f1"]))
            values["accuracy"].append(safe_float(final["accuracy"]))
            values["weighted_f1"].append(safe_float(final["weighted_f1"]))
            values["full_true_modality_coverage_rate"].append(full_coverage_rate(run_dir))
        rows.append(
            {
                "method": display_method(method),
                "macro_f1": fmt_avg_std(values["macro_f1"]),
                "accuracy": fmt_avg_std(values["accuracy"]),
                "weighted_f1": fmt_avg_std(values["weighted_f1"]),
                "full_true_modality_coverage_rate": fmt_avg_std(values["full_true_modality_coverage_rate"]),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final performance summary for one dataset.")
    add_common_dataset_args(parser)
    add_training_args(parser)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = args.output_root or default_output_root(args.dataset, args.clients_per_modality, "summary", args.clients_per_round)
    rows = build_rows(args)
    write_csv(output_root / f"summary_{args.dataset}_{args.fusion}.csv", rows, ["method", "macro_f1", "accuracy", "weighted_f1", "full_true_modality_coverage_rate"], args.overwrite)
    print("SUMMARY_RESULTS = READY")
    print(f"output_root = {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
