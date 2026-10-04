#!/usr/bin/env python3
"""Adaptive 4→3→2→1 GPU queue for all formal HDC runs."""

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

from msl.hdc.config import RUN_DIRNAME
from msl.protocol import DATASETS, SEEDS, dataset_names, scheduling_multipliers

DEFAULT_SOURCE = Path("local/runs/scheduling/dynamic_cluster_slots")
DEFAULT_RUNS = Path("local/runs/d2d")


def _run_dir(root: Path, dataset: str, multiplier: int, seed: int) -> Path:
    return root / dataset / DATASETS[dataset]["unit"] / RUN_DIRNAME / f"M{multiplier}" / f"seed_{seed}" / "isodata"


def _jobs(run_root: Path) -> tuple[list[tuple[str, int, int]], list[Path]]:
    pending, expected = [], []
    for dataset in dataset_names():
        for multiplier in scheduling_multipliers():
            for seed in SEEDS:
                metrics = _run_dir(run_root, dataset, multiplier, int(seed)) / "metrics_final.json"
                expected.append(metrics)
                if not metrics.is_file():
                    pending.append((dataset, multiplier, int(seed)))
    return pending, expected


def _run_one(dataset: str, multiplier: int, seed: int, source_root: str, run_root: str, device: str) -> str:
    from msl.hdc.train import train_hdc

    output = _run_dir(Path(run_root), dataset, multiplier, seed)
    if (output / "metrics_final.json").is_file():
        return f"skip HDC {dataset} M={multiplier} seed={seed}"
    if output.exists():
        shutil.rmtree(output)
    label = f"HDC {dataset} M={multiplier} seed={seed}"
    print(f"start {label}", flush=True)
    train_hdc(dataset, "isodata", seed, Path(source_root), Path(run_root), device=device, multiplier=multiplier)
    if not (output / "metrics_final.json").is_file():
        raise RuntimeError(f"missing metrics after {label}")
    return f"done {label}"


def _prepare_cache_one(dataset: str, source_root: str, run_root: str, device: str) -> str:
    from msl.hdc.train import prepare_hdc_cache

    path = prepare_hdc_cache(dataset, Path(source_root), Path(run_root), device=device)
    return f"ready HDC cache {dataset}: {path}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUNS)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    marker = args.run_root / "HDC_ALL_DONE.json"
    marker.unlink(missing_ok=True)
    initial_pending, expected = _jobs(args.run_root)
    workers = min(args.workers, max(1, len(initial_pending)))
    attempts = []
    context = mp.get_context("spawn")
    pending_datasets = sorted({dataset for dataset, _, _ in initial_pending})
    for dataset in pending_datasets:
        # A disposable process releases the large raw dataset and CUDA
        # allocations before the parallel server-training queue starts.
        print(f"prepare HDC cache {dataset}", flush=True)
        with ProcessPoolExecutor(max_workers=1, mp_context=context, max_tasks_per_child=1) as pool:
            print(
                pool.submit(
                    _prepare_cache_one,
                    dataset,
                    str(args.source_root),
                    str(args.run_root),
                    args.device,
                ).result(),
                flush=True,
            )
    while True:
        pending, _ = _jobs(args.run_root)
        if not pending:
            break
        active_workers = min(workers, len(pending))
        print(f"HDC_WAVE workers={active_workers} pending={len(pending)}", flush=True)
        errors = []
        with ProcessPoolExecutor(
            max_workers=active_workers,
            mp_context=context,
            max_tasks_per_child=1,
        ) as pool:
            futures = {
                pool.submit(
                    _run_one,
                    dataset,
                    multiplier,
                    seed,
                    str(args.source_root),
                    str(args.run_root),
                    args.device,
                ): (dataset, multiplier, seed)
                for dataset, multiplier, seed in pending
            }
            for future in as_completed(futures):
                job = futures[future]
                try:
                    print(future.result(), flush=True)
                except BaseException as exc:
                    errors.append({"job": job, "error": repr(exc)})
                    print(f"FAILED HDC {job}: {exc!r}", flush=True)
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
            raise RuntimeError(f"{len(remaining)} HDC jobs remain without a worker error")
        if workers == 1:
            raise RuntimeError(f"{len(remaining)} HDC jobs still fail with one worker")
        workers -= 1
        print(f"HDC_FALLBACK next_workers={workers} remaining={len(remaining)}", flush=True)

    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise RuntimeError(f"HDC incomplete after queue: {len(missing)} missing")
    marker.parent.mkdir(parents=True, exist_ok=True)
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
    print(f"HDC_ALL_DONE completed={len(expected)}/{len(expected)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
