#!/usr/bin/env python3
"""Historical JSON D2D workflow; not a frozen formal CSV publisher."""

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
    parser.add_argument("--scheduling-config", type=Path, default=ROOT / "configs/scheduling/default.yaml")
    parser.add_argument("--d2d-config", type=Path, default=ROOT / "configs/d2d/default.yaml")
    parser.add_argument("--results-root", type=Path, default=Path("runs/legacy"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-id", type=int, default=0)
    parser.add_argument("--monitor-cpu-id", type=int, default=1)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument(
        "--legacy-json-workflow",
        action="store_true",
        help="required acknowledgement: this reproduces historical JSON artifacts, not formal CSV results",
    )
    args = parser.parse_args()
    if not args.legacy_json_workflow:
        parser.error(
            "this is the historical JSON workflow. Use run_reproduction.py, "
            "run_formal_baseline.py and run_formal_d2d_timing.py for the frozen protocol; "
            "pass --legacy-json-workflow only to reproduce archived artifacts."
        )
    if not 1 <= args.workers <= 4:
        parser.error("--workers must be between 1 and 4")

    os.environ["MSL_SCHEDULING_CONFIG"] = str(args.scheduling_config.resolve())
    os.environ["MSL_D2D_CONFIG"] = str(args.d2d_config.resolve())
    from msl.config import d2d_config, scheduling_config
    from msl.discovery.stage import build_client_encoders
    from msl.protocol import DATASETS
    from msl.runs import append_results_record, remove_temporary_encoders, require_results, run_command

    paths = require_results(args.results_root)
    scheduling_root = paths["scheduling_runs"]
    run_root = paths["d2d_runs"]
    output_root = paths["d2d_output"]
    profiles = run_root / "profiles"
    profiles.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["MSL_SCHEDULING_CONFIG"] = str(args.scheduling_config.resolve())
    env["MSL_D2D_CONFIG"] = str(args.d2d_config.resolve())
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    python = sys.executable
    append_results_record(
        args.results_root,
        "d2d",
        "running",
        workers=int(args.workers),
        device=str(args.device),
        cpu_id=int(args.cpu_id),
        monitor_cpu_id=int(args.monitor_cpu_id),
        report_only=bool(args.report_only),
        scheduling_configuration=scheduling_config(args.scheduling_config),
        d2d_configuration=d2d_config(args.d2d_config),
    )
    try:
        if not args.report_only:
            for dataset in DATASETS:
                encoder_root = scheduling_root / dataset / "fingerprints/client_encoders"
                if not encoder_root.is_dir():
                    build_client_encoders(dataset, scheduling_root)
            append_results_record(args.results_root, "hdc", "running", expected_runs=36)
            run_command([python, "-m", "msl.workflows.hdc", "--source-root", str(scheduling_root), "--run-root", str(run_root), "--workers", str(args.workers), "--device", args.device], ROOT, env)
            append_results_record(args.results_root, "hdc", "completed", completed_runs=36)
            append_results_record(args.results_root, "load_balance", "running", expected_runs=36)
            run_command([python, "-m", "msl.workflows.load_balance", "--source-root", str(scheduling_root), "--run-root", str(run_root), "--workers", str(args.workers), "--device", args.device], ROOT, env)
            append_results_record(args.results_root, "load_balance", "completed", completed_runs=36)
            append_results_record(args.results_root, "profiling", "running")
            run_command([python, "-m", "msl.d2d.stage_profile", "--source-root", str(scheduling_root), "--output", str(profiles / "client_stages.json"), "--cpu-id", str(args.cpu_id), "--monitor-cpu-id", str(args.monitor_cpu_id)], ROOT, env)
            run_command([python, "-m", "msl.d2d.hdc_profile", "--source-root", str(scheduling_root), "--output", str(profiles / "hdc.csv"), "--cpu-id", str(args.cpu_id), "--monitor-cpu-id", str(args.monitor_cpu_id)], ROOT, env)
            run_command([python, "-m", "msl.d2d.server_profile", "--source-root", str(scheduling_root), "--output", str(profiles / "server.json"), "--cpu-id", str(args.cpu_id)], ROOT, env)
            append_results_record(args.results_root, "profiling", "completed", files=3)
        append_results_record(args.results_root, "d2d_report" if args.report_only else "d2d_simulation", "running")
        run_command(
            [python, "-m", "msl.workflows.d2d_simulation", "--source-root", str(scheduling_root), "--run-root", str(run_root), "--trace-root", str(run_root), "--output-root", str(output_root), "--stage-profile", str(profiles / "client_stages.json"), "--server-profile", str(profiles / "server.json"), "--hdc-profile", str(profiles / "hdc.csv"), *( ["--phase", "report"] if args.report_only else [])],
            ROOT,
            env,
        )
        append_results_record(
            args.results_root,
            "d2d_report" if args.report_only else "d2d_simulation",
            "completed",
            groups=12,
        )
        removed: list[str] = []
        if not args.report_only:
            removed.extend(remove_temporary_encoders(scheduling_root))
            cache = run_root / "cache"
            if cache.exists():
                shutil.rmtree(cache)
                removed.append(str(cache))
        append_results_record(
            args.results_root,
            "d2d",
            "completed",
            hdc_runs=36,
            load_balance_runs=36,
            simulation_groups=12,
            removed_temporary=removed,
        )
    except BaseException as exc:
        append_results_record(args.results_root, "d2d", "failed", error=repr(exc))
        raise
    print(f"D2D_COMPLETED root={run_root} output={output_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
