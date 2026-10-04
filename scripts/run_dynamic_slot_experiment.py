#!/usr/bin/env python3
"""Run and export the complete dynamic discovered-group slot experiment."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path("local/runs/scheduling")
DEFAULT_RUNS = DEFAULT_SOURCE / "dynamic_cluster_slots"
DEFAULT_OUTPUT = Path("output/scheduling/dynamic_cluster_slots")
DEFAULT_D2D_RUNS = Path("local/runs/d2d")
DEFAULT_D2D_OUTPUT = Path("output/d2d/dynamic_cluster_slots")


def _run(*args: str) -> None:
    command = [sys.executable, *args]
    print("run " + " ".join(command), flush=True)
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(ROOT / "src") + (
        os.pathsep + existing_pythonpath if existing_pythonpath else ""
    )
    subprocess.run(command, cwd=ROOT, check=True, env=env)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--d2d-run-root", type=Path, default=DEFAULT_D2D_RUNS)
    parser.add_argument("--d2d-output-root", type=Path, default=DEFAULT_D2D_OUTPUT)
    parser.add_argument("--cpu-id", type=int, default=0)
    parser.add_argument("--monitor-cpu-id", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    marker = args.run_root / "DYNAMIC_SLOT_ALL_DONE.json"
    marker.unlink(missing_ok=True)
    _run(
        "scripts/prepare_dynamic_slot_root.py",
        "--source-root",
        str(args.source_root),
        "--run-root",
        str(args.run_root),
    )
    _run(
        "scripts/run_centralized_parallel.py",
        "--run-root",
        str(args.run_root),
        "--condition",
        "centralized_weak",
        "--workers",
        str(args.workers),
        "--device",
        args.device,
    )
    _run("scripts/freeze_quality_targets.py", "--run-root", str(args.run_root))
    _run(
        "scripts/run_scheduling_parallel.py",
        "--run-root",
        str(args.run_root),
        "--workers",
        str(args.workers),
        "--device",
        args.device,
    )
    _run(
        "scripts/run_centralized_parallel.py",
        "--run-root",
        str(args.run_root),
        "--condition",
        "centralized_paired",
        "--workers",
        str(args.workers),
        "--device",
        args.device,
    )
    _run(
        "scripts/run_scheduling.py",
        "--source-root",
        str(args.run_root),
        "--output-root",
        str(args.output_root),
    )
    _run(
        "scripts/run_hdc_parallel.py",
        "--source-root",
        str(args.run_root),
        "--run-root",
        str(args.d2d_run_root),
        "--workers",
        str(args.workers),
        "--device",
        args.device,
    )
    _run(
        "scripts/run_lb_parallel.py",
        "--source-root",
        str(args.run_root),
        "--run-root",
        str(args.d2d_run_root),
        "--workers",
        str(args.workers),
        "--device",
        args.device,
    )
    profiles = args.d2d_run_root / "profiles"
    profiles.mkdir(parents=True, exist_ok=True)
    _run(
        "-m",
        "msl.d2d.stage_profile",
        "--source-root",
        str(args.run_root),
        "--output",
        str(profiles / "stage_profiles_formal.json"),
        "--cpu-id",
        str(args.cpu_id),
        "--monitor-cpu-id",
        str(args.monitor_cpu_id),
    )
    _run(
        "-m",
        "msl.d2d.hdc_profile",
        "--source-root",
        str(args.run_root),
        "--output",
        str(profiles / "hdc_encoder_profiles.csv"),
        "--cpu-id",
        str(args.cpu_id),
        "--monitor-cpu-id",
        str(args.monitor_cpu_id),
    )
    _run(
        "-m",
        "msl.d2d.server_profile",
        "--source-root",
        str(args.run_root),
        "--output",
        str(profiles / "server_profiles_formal.json"),
        "--cpu-id",
        str(args.cpu_id),
    )
    _run(
        "scripts/run_d2d_experiment.py",
        "--source-root",
        str(args.run_root),
        "--run-root",
        str(args.d2d_run_root),
        "--trace-root",
        str(args.d2d_run_root / "traces"),
        "--output-root",
        str(args.d2d_output_root),
        "--stage-profile",
        str(profiles / "stage_profiles_formal.json"),
        "--server-profile",
        str(profiles / "server_profiles_formal.json"),
        "--hdc-profile",
        str(profiles / "hdc_encoder_profiles.csv"),
    )
    marker.write_text(
        json.dumps(
            {
                "status": "complete",
                "scheduling_runs": 216,
                "centralized_paired_runs": 12,
                "centralized_weak_runs": 12,
                "expected_runs": 240,
                "d2d_hdc_runs": 36,
                "d2d_lb_runs": 36,
                "d2d_trace_summaries": 12,
                "output_root": str(args.output_root),
                "d2d_output_root": str(args.d2d_output_root),
                "completed_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"DYNAMIC_SLOT_ALL_DONE marker={marker}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
