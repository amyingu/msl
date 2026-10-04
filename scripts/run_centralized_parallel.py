#!/usr/bin/env python3
"""Run paired or label-weak centralized baselines over four datasets and three seeds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.protocol import (
    CENTRALIZED_CONDITION,
    CENTRALIZED_CONDITIONS,
    SEEDS,
    dataset_names,
)
from msl.train.centralized import centralized_run_dir

DEFAULT_RUNS = Path("local/runs/scheduling")


def _jobs(run_root: Path, condition: str) -> tuple[list[tuple[str, int]], list[Path]]:
    pending, expected = [], []
    for dataset in dataset_names():
        for seed in SEEDS:
            metrics = centralized_run_dir(run_root, dataset, int(seed), condition) / "metrics_final.json"
            expected.append(metrics)
            if not metrics.is_file():
                pending.append((dataset, int(seed)))
    return pending, expected


def _prepare_one(dataset: str, run_root: str, device: str) -> str:
    from msl.train.centralized import prepare_centralized_pretraining

    prepare_centralized_pretraining(dataset, Path(run_root), device=device)
    return f"done centralized pretraining {dataset}"


def _run_one(dataset: str, seed: int, run_root: str, device: str, condition: str) -> str:
    from msl.train.centralized import train_centralized

    root = Path(run_root)
    output = centralized_run_dir(root, dataset, seed, condition)
    if (output / "metrics_final.json").is_file():
        return f"skip {condition} {dataset} seed={seed}"
    if output.exists():
        shutil.rmtree(output)
    print(f"start {condition} {dataset} seed={seed}", flush=True)
    train_centralized(dataset, seed, root, condition=condition, device=device)
    if not (output / "metrics_final.json").is_file():
        raise RuntimeError(f"missing centralized metrics for {dataset} seed={seed}")
    return f"done {condition} {dataset} seed={seed}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--condition", choices=CENTRALIZED_CONDITIONS, default=CENTRALIZED_CONDITION)
    parser.add_argument("--export-output-root", type=Path)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    marker_name = (
        "CENTRALIZED_ALL_DONE.json"
        if args.condition == CENTRALIZED_CONDITION
        else "CENTRALIZED_WEAK_ALL_DONE.json"
    )
    marker = args.run_root / marker_name
    marker.unlink(missing_ok=True)

    for dataset in dataset_names():
        print(f"prepare centralized pretraining {dataset}", flush=True)
        print(_prepare_one(dataset, str(args.run_root), args.device), flush=True)

    initial_pending, expected = _jobs(args.run_root, args.condition)
    workers = min(args.workers, max(1, len(initial_pending)))
    attempts = []
    context = mp.get_context("spawn")
    while True:
        pending, _ = _jobs(args.run_root, args.condition)
        if not pending:
            break
        active_workers = min(workers, len(pending))
        print(f"{args.condition}_WAVE workers={active_workers} pending={len(pending)}", flush=True)
        errors = []
        with ProcessPoolExecutor(max_workers=active_workers, mp_context=context, max_tasks_per_child=1) as pool:
            futures = {
                pool.submit(_run_one, dataset, seed, str(args.run_root), args.device, args.condition): (dataset, seed)
                for dataset, seed in pending
            }
            for future in as_completed(futures):
                job = futures[future]
                try:
                    print(future.result(), flush=True)
                except BaseException as exc:
                    errors.append({"job": job, "error": repr(exc)})
                    print(f"FAILED {args.condition} {job}: {exc!r}", flush=True)
                    traceback.print_exc()
        remaining, _ = _jobs(args.run_root, args.condition)
        attempts.append(
            {"workers": active_workers, "started_pending": len(pending), "remaining": len(remaining), "errors": errors}
        )
        if not remaining:
            break
        if not errors:
            raise RuntimeError(f"{len(remaining)} centralized jobs remain without a worker error")
        if workers == 1:
            raise RuntimeError(f"{len(remaining)} centralized jobs still fail with one worker")
        workers -= 1
        print(f"{args.condition}_FALLBACK next_workers={workers} remaining={len(remaining)}", flush=True)

    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise RuntimeError(f"centralized incomplete after queue: {len(missing)} missing")
    if args.export_output_root is not None:
        from msl.results.scheduling import export_all

        export_all(args.run_root, args.export_output_root)
    marker.write_text(
        json.dumps(
            {
                "status": "complete",
                "completed_runs": len(expected),
                "expected_runs": len(expected),
                "condition": args.condition,
                "output_root": None if args.export_output_root is None else str(args.export_output_root),
                "initially_pending": len(initial_pending),
                "attempts": attempts,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{marker_name} completed={len(expected)}/{len(expected)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
