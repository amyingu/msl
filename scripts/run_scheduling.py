#!/usr/bin/env python3
"""Historical JSON scheduling workflow; never a frozen formal CSV publisher.

Use :mod:`scripts.run_reproduction` for every new paper run.  This command is
retained only for reproducing archived pre-freeze artifacts and therefore
requires an explicit acknowledgement flag.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/scheduling/default.yaml")
    parser.add_argument("--results-root", type=Path, default=Path("runs/legacy"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument(
        "--legacy-json-workflow",
        action="store_true",
        help="required acknowledgement: this generates archived JSON artifacts, not formal CSV results",
    )
    args = parser.parse_args()
    if not args.legacy_json_workflow:
        parser.error(
            "this is the historical JSON workflow. Use scripts/run_reproduction.py "
            "or the CSV-native formal entrypoints; pass --legacy-json-workflow "
            "only to reproduce archived artifacts."
        )
    if not 1 <= args.workers <= 4:
        parser.error("--workers must be between 1 and 4")

    os.environ["MSL_SCHEDULING_CONFIG"] = str(args.config.resolve())
    from msl.config import scheduling_config
    from msl.protocol import DATASETS, SCHEDULING_METHODS
    from msl.runs import (
        append_results_record,
        require_results,
        run_command,
    )

    methods = tuple(args.methods or SCHEDULING_METHODS)
    unknown = sorted(set(methods) - set(SCHEDULING_METHODS))
    if unknown:
        parser.error(f"unknown methods: {unknown}")
    paths = require_results(args.results_root)
    run_root = paths["scheduling_runs"]
    output_root = paths["scheduling_output"]
    for dataset, spec in DATASETS.items():
        required = run_root / dataset / "partition/partition.json"
        if not required.is_file():
            raise FileNotFoundError(f"prepared dataset is missing: {required}")
    env = os.environ.copy()
    env["MSL_SCHEDULING_CONFIG"] = str(args.config.resolve())
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    python = sys.executable
    append_results_record(
        args.results_root,
        "scheduling",
        "running",
        workers=int(args.workers),
        device=str(args.device),
        methods=list(methods),
        report_only=bool(args.report_only),
        configuration=scheduling_config(args.config),
    )
    try:
        if not args.report_only:
            append_results_record(args.results_root, "discovery", "running", expected_datasets=4)
            run_command([python, "-m", "msl.workflows.discovery", "--run-root", str(run_root), "--workers", str(args.workers), "--from-prepared"], ROOT, env)
            append_results_record(args.results_root, "discovery", "completed", completed_datasets=4, candidates_per_dataset=243)
            append_results_record(args.results_root, "centralized_weak", "running", expected_runs=12)
            run_command([python, "-m", "msl.workflows.centralized", "--run-root", str(run_root), "--condition", "centralized_weak", "--workers", str(args.workers), "--device", args.device], ROOT, env)
            append_results_record(args.results_root, "centralized_weak", "completed", completed_runs=12)
            from msl.quality_targets import freeze_quality_targets

            freeze_quality_targets(run_root)
            append_results_record(args.results_root, "quality_targets", "completed", levels=[0.60, 0.75, 0.80, 0.90])
            append_results_record(args.results_root, "training", "running", expected_runs=216)
            run_command([python, "-m", "msl.workflows.training", "--run-root", str(run_root), "--workers", str(args.workers), "--device", args.device], ROOT, env)
            append_results_record(args.results_root, "training", "completed", completed_runs=216)
            append_results_record(args.results_root, "centralized_paired", "running", expected_runs=12)
            run_command([python, "-m", "msl.workflows.centralized", "--run-root", str(run_root), "--condition", "centralized_paired", "--workers", str(args.workers), "--device", args.device], ROOT, env)
            append_results_record(args.results_root, "centralized_paired", "completed", completed_runs=12)
        from msl.results.scheduling import export_all

        append_results_record(args.results_root, "scheduling_report", "running", methods=list(methods))
        export_all(run_root, output_root, methods=methods)
        append_results_record(args.results_root, "scheduling_report", "completed", datasets=4)
        removed = []
        for dataset in DATASETS:
            cache = run_root / dataset / "_cache"
            if cache.exists():
                shutil.rmtree(cache)
                removed.append(str(cache))
        append_results_record(
            args.results_root,
            "scheduling",
            "completed",
            expected_runs=216,
            completed_runs=216,
            centralized_runs=24,
            removed_temporary=removed,
        )
    except BaseException as exc:
        append_results_record(args.results_root, "scheduling", "failed", error=repr(exc))
        raise
    print(f"SCHEDULING_COMPLETED root={run_root} output={output_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
