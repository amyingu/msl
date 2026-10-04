#!/usr/bin/env python3
"""Fresh 216-run multiplier matrix with adaptive 4→3→2→1 GPU parallelism."""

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

from msl.protocol import DATASETS, SEEDS, TRAIN_CONDITIONS, dataset_names, scheduling_multipliers

DEFAULT_RUNS = Path("local/runs/scheduling")


def _run_dir(root: Path, dataset: str, multiplier: int, seed: int, condition: str) -> Path:
    return root / dataset / DATASETS[dataset]["unit"] / "training" / f"M{multiplier}" / f"seed_{seed}" / condition


def _jobs(run_root: Path) -> tuple[list[tuple[str, int, int, str]], list[Path]]:
    pending, expected = [], []
    for dataset in dataset_names():
        for multiplier in scheduling_multipliers():
            for seed in SEEDS:
                for condition in TRAIN_CONDITIONS:
                    metrics = _run_dir(run_root, dataset, multiplier, int(seed), condition) / "metrics_final.json"
                    expected.append(metrics)
                    if not metrics.is_file():
                        pending.append((dataset, multiplier, int(seed), condition))
    return pending, expected


def _run_one(dataset: str, multiplier: int, seed: int, condition: str, run_root: str, device: str) -> str:
    from msl.train.trainer import train_one

    root = Path(run_root)
    output = _run_dir(root, dataset, multiplier, seed, condition)
    if (output / "metrics_final.json").is_file():
        return f"skip scheduling {dataset} M={multiplier} seed={seed} {condition}"
    if output.exists():
        shutil.rmtree(output)
    label = f"scheduling {dataset} M={multiplier} seed={seed} {condition}"
    print(f"start {label}", flush=True)
    train_one(dataset, condition, seed, root, device=device, multiplier=multiplier)
    if not (output / "metrics_final.json").is_file():
        raise RuntimeError(f"missing metrics after {label}")
    return f"done {label}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUNS)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    marker = args.run_root / "TRAINING_ALL_DONE.json"
    marker.unlink(missing_ok=True)
    initial_pending, expected = _jobs(args.run_root)
    workers = min(args.workers, max(1, len(initial_pending)))
    attempts = []
    context = mp.get_context("spawn")
    while True:
        pending, _ = _jobs(args.run_root)
        if not pending:
            break
        active_workers = min(workers, len(pending))
        print(f"SCHEDULING_WAVE workers={active_workers} pending={len(pending)}", flush=True)
        errors = []
        with ProcessPoolExecutor(max_workers=active_workers, mp_context=context, max_tasks_per_child=1) as pool:
            futures = {
                pool.submit(_run_one, dataset, multiplier, seed, condition, str(args.run_root), args.device): (
                    dataset,
                    multiplier,
                    seed,
                    condition,
                )
                for dataset, multiplier, seed, condition in pending
            }
            for future in as_completed(futures):
                job = futures[future]
                try:
                    print(future.result(), flush=True)
                except BaseException as exc:
                    errors.append({"job": job, "error": repr(exc)})
                    print(f"FAILED scheduling {job}: {exc!r}", flush=True)
                    traceback.print_exc()
        remaining, _ = _jobs(args.run_root)
        attempts.append(
            {
                "workers": active_workers,
                "started_pending": len(pending),
                "remaining": len(remaining),
                "errors": errors,
            }
        )
        if not remaining:
            break
        if not errors:
            raise RuntimeError(f"{len(remaining)} scheduling jobs remain without a worker error")
        if workers == 1:
            raise RuntimeError(f"{len(remaining)} scheduling jobs still fail with one worker")
        workers -= 1
        print(f"SCHEDULING_FALLBACK next_workers={workers} remaining={len(remaining)}", flush=True)

    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise RuntimeError(f"scheduling incomplete after queue: {len(missing)} missing")
    marker.write_text(
        json.dumps(
            {
                "status": "complete",
                "completed_runs": len(expected),
                "expected_runs": len(expected),
                "initially_pending": len(initial_pending),
                "attempts": attempts,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"SCHEDULING_ALL_DONE completed={len(expected)}/{len(expected)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
