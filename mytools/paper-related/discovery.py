#!/usr/bin/env python3
"""Generate discovery metric tables for one dataset."""

from __future__ import annotations

import argparse
from typing import Any

from paper_result_utils import (
    DISCOVERY_METHODS,
    FORMAL_UNITS,
    add_common_dataset_args,
    default_output_root,
    display_method,
    discovery_method_dir,
    fmt_avg_std,
    fmt_number,
    read_json,
    safe_float,
    write_csv,
)


def build_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_unit = []
    summary = []
    for unit in FORMAL_UNITS[args.dataset]:
        for method in DISCOVERY_METHODS:
            payload = read_json(discovery_method_dir(args.results_root, args.dataset, args.clients_per_modality, unit, method) / "discovery.json")
            true_q = int(payload["true_q"])
            q_hat = int(payload["q_hat"])
            per_unit.append(
                {
                    "dataset": args.dataset,
                    "unit": unit,
                    "method": display_method(method),
                    "true_q": true_q,
                    "q_hat": q_hat,
                    "q_correct": int(bool(payload["q_correct"])),
                    "abs_q_error": abs(q_hat - true_q),
                    "ari": f"{safe_float(payload['ari']):.4f}",
                    "nmi": f"{safe_float(payload['nmi']):.4f}",
                    "h_acc": f"{safe_float(payload['hungarian_acc']):.4f}",
                    "exact_partition": int(bool(payload["exact_partition"])),
                }
            )
    for method in DISCOVERY_METHODS:
        label = display_method(method)
        group = [row for row in per_unit if row["method"] == label]
        summary.append(
            {
                "dataset": args.dataset,
                "method": label,
                "true_q": group[0]["true_q"],
                "q_hat": fmt_avg_std([float(row["q_hat"]) for row in group]),
                "q_correct_rate": fmt_number(sum(float(row["q_correct"]) for row in group) / len(group)),
                "abs_q_error": fmt_avg_std([float(row["abs_q_error"]) for row in group]),
                "ari": fmt_avg_std([safe_float(row["ari"]) for row in group]),
                "nmi": fmt_avg_std([safe_float(row["nmi"]) for row in group]),
                "h_acc": fmt_avg_std([safe_float(row["h_acc"]) for row in group]),
                "exact_partition_rate": fmt_number(sum(float(row["exact_partition"]) for row in group) / len(group)),
            }
        )
    return per_unit, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate discovery tables for one dataset.")
    add_common_dataset_args(parser)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = args.output_root or default_output_root(args.dataset, args.clients_per_modality, "discovery")
    per_unit, summary = build_rows(args)
    write_csv(output_root / f"discovery_{args.dataset}_per_unit.csv", per_unit, ["dataset", "unit", "method", "true_q", "q_hat", "q_correct", "abs_q_error", "ari", "nmi", "h_acc", "exact_partition"], args.overwrite)
    write_csv(output_root / f"discovery_{args.dataset}_summary.csv", summary, ["dataset", "method", "true_q", "q_hat", "q_correct_rate", "abs_q_error", "ari", "nmi", "h_acc", "exact_partition_rate"], args.overwrite)
    print("DISCOVERY_RESULTS = READY")
    print(f"output_root = {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
