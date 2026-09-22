#!/usr/bin/env python3
"""Fresh discovery pipeline with adaptive 4→3→2→1 dataset parallelism."""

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

from msl.protocol import DATASETS, FORMAL_METHODS, dataset_names

DEFAULT_RUNS = Path("local/runs/scheduling")


def _dataset_root(run_root: Path, dataset: str) -> Path:
    return run_root / dataset / DATASETS[dataset]["unit"]


def _complete(run_root: Path, dataset: str) -> bool:
    root = _dataset_root(run_root, dataset)
    required = [
        root / "dataset.pt",
        root / "partition/partition.json",
        root / "fingerprints/standardized.csv",
        root / "isodata_search/selected_config.json",
        *(root / "discovery" / method / "metrics.json" for method in FORMAL_METHODS),
    ]
    return all(path.is_file() and path.stat().st_size > 0 for path in required)


def _run_one(dataset: str, run_root: str) -> str:
    from msl.data.pipeline import build_holdout
    from msl.discovery.stage import build_fingerprints, discover, search_thresholds

    output_root = Path(run_root)
    dest = _dataset_root(output_root, dataset)
    if _complete(output_root, dataset):
        return f"skip discovery {dataset}"
    if dest.exists():
        shutil.rmtree(dest)
    print(f"start discovery {dataset}", flush=True)
    build_holdout(dataset, output_root)
    build_fingerprints(dataset, output_root)
    overlay = search_thresholds(dataset, output_root)
    discover(dataset, output_root, overlay)
    if not _complete(output_root, dataset):
        raise RuntimeError(f"incomplete discovery output for {dataset}")
    return f"done discovery {dataset}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUNS)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    marker = args.run_root / "DISCOVERY_ALL_DONE.json"
    marker.unlink(missing_ok=True)
    initial = [dataset for dataset in dataset_names() if not _complete(args.run_root, dataset)]
    workers = min(args.workers, max(1, len(initial)))
    attempts = []
    context = mp.get_context("spawn")
    while True:
        pending = [dataset for dataset in dataset_names() if not _complete(args.run_root, dataset)]
        if not pending:
            break
        active_workers = min(workers, len(pending))
        print(f"DISCOVERY_WAVE workers={active_workers} pending={len(pending)}", flush=True)
        errors = []
        with ProcessPoolExecutor(max_workers=active_workers, mp_context=context, max_tasks_per_child=1) as pool:
            futures = {pool.submit(_run_one, dataset, str(args.run_root)): dataset for dataset in pending}
            for future in as_completed(futures):
                dataset = futures[future]
                try:
                    print(future.result(), flush=True)
                except BaseException as exc:
                    errors.append({"dataset": dataset, "error": repr(exc)})
                    print(f"FAILED discovery {dataset}: {exc!r}", flush=True)
                    traceback.print_exc()
        remaining = [dataset for dataset in dataset_names() if not _complete(args.run_root, dataset)]
        attempts.append({"workers": active_workers, "remaining": len(remaining), "errors": errors})
        if not remaining:
            break
        if not errors:
            raise RuntimeError(f"{len(remaining)} discovery jobs remain without an error")
        if workers == 1:
            raise RuntimeError(f"{len(remaining)} discovery jobs still fail with one worker")
        workers -= 1
        print(f"DISCOVERY_FALLBACK next_workers={workers} remaining={len(remaining)}", flush=True)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps(
            {
                "status": "complete",
                "completed_datasets": len(DATASETS),
                "expected_datasets": len(DATASETS),
                "initially_pending": len(initial),
                "attempts": attempts,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"DISCOVERY_ALL_DONE completed={len(DATASETS)}/{len(DATASETS)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
