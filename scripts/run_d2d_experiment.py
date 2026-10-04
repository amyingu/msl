#!/usr/bin/env python3
"""Run formal four-policy D2D traces, summaries, and figures."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.d2d.formal import (
    FORMAL_ROOT,
    HDC_PROFILE,
    RUN_ROOT,
    SERVER_PROFILE,
    SOURCE_ROOT,
    STAGE_PROFILE,
    simulate_dataset,
)
from msl.results.d2d import export_d2d_results
from msl.protocol import dataset_names, scheduling_multipliers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", choices=["all", *dataset_names()])
    parser.add_argument("--multiplier", type=int, choices=scheduling_multipliers())
    parser.add_argument("--phase", default="all", choices=("all", "trace", "report"))
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--trace-root", type=Path, default=FORMAL_ROOT)
    parser.add_argument("--output-root", type=Path, default=Path("output/d2d/dynamic_cluster_slots"))
    parser.add_argument("--stage-profile", type=Path, default=STAGE_PROFILE)
    parser.add_argument("--server-profile", type=Path, default=SERVER_PROFILE)
    parser.add_argument("--hdc-profile", type=Path, default=HDC_PROFILE)
    args = parser.parse_args()
    datasets = dataset_names() if args.dataset == "all" else (args.dataset,)
    final_marker = args.run_root / "ALL_EXPERIMENTS_DONE.json"
    is_complete_matrix = args.dataset == "all" and args.multiplier is None and args.phase == "all"
    if is_complete_matrix:
        final_marker.unlink(missing_ok=True)
    if args.phase in ("all", "trace"):
        for dataset in datasets:
            multipliers = scheduling_multipliers() if args.multiplier is None else (args.multiplier,)
            for multiplier in multipliers:
                print(f"d2d trace {dataset} M={multiplier}", flush=True)
                simulate_dataset(
                    dataset,
                    multiplier,
                    args.source_root,
                    args.run_root,
                    args.trace_root,
                    args.stage_profile,
                    args.server_profile,
                    args.hdc_profile,
                )
    if args.phase in ("all", "report"):
        export_d2d_results(args.trace_root, args.output_root, datasets)
    if is_complete_matrix:
        expected_summaries = [
            args.trace_root / dataset / f"M{multiplier}" / "summary.json"
            for dataset in datasets
            for multiplier in scheduling_multipliers()
        ]
        expected_outputs = [
            args.output_root / dataset / f"M{multiplier}" / "final_metrics.xlsx"
            for dataset in datasets
            for multiplier in scheduling_multipliers()
        ]
        prerequisites = [args.run_root / "HDC_ALL_DONE.json", args.run_root / "LB_ALL_DONE.json"]
        missing = [str(path) for path in (*prerequisites, *expected_summaries, *expected_outputs) if not path.is_file()]
        if missing:
            raise RuntimeError(f"cannot mark complete; missing {len(missing)} artifacts: {missing}")
        final_marker.write_text(
            json.dumps(
                {
                    "status": "complete",
                    "hdc_runs": 36,
                    "lb_runs": 36,
                    "trace_summaries": len(expected_summaries),
                    "output_groups": len(expected_outputs),
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"ALL_EXPERIMENTS_DONE summaries={len(expected_summaries)} outputs={len(expected_outputs)}", flush=True)


if __name__ == "__main__":
    main()
