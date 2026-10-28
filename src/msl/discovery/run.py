#!/usr/bin/env python3
"""Fresh discovery pipeline with adaptive 4→3→2→1 dataset parallelism."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from msl.protocol import DATASETS, dataset_names

DEFAULT_RUNS = Path("runs/default/runs/scheduling")


def _dataset_root(run_root: Path, dataset: str) -> Path:
    return run_root / dataset


def _complete(run_root: Path, dataset: str) -> bool:
    root = _dataset_root(run_root, dataset)
    protocol_path = root / "isodata_search/selection.json"
    required = [
        root / "dataset.pt",
        root / "partition/partition.json",
        root / "fingerprints/standardized.csv",
        root / "isodata_search/candidates.csv",
        protocol_path,
        root / "clustering/assignments.csv",
        root / "clustering/metrics.csv",
    ]
    if not all(path.is_file() and path.stat().st_size > 0 for path in required):
        return False
    try:
        selection = json.loads(protocol_path.read_text(encoding="utf-8"))
        protocol = selection
    except (json.JSONDecodeError, OSError):
        return False
    return bool(
        protocol.get("transductive_unsupervised_calibration") is True
        and protocol.get("development_fraction") == 1.0
        and protocol.get("hidden_modality_used_for_selection") is False
        and protocol.get("true_q_used_for_selection") is False
    )


def _fingerprints_ready(run_root: Path, dataset: str) -> bool:
    root = _dataset_root(run_root, dataset)
    required = [
        root / "dataset.pt",
        root / "partition/partition.json",
        root / "partition/true-modality.csv",
        root / "fingerprints/standardized.csv",
        root / "fingerprints/client_encoders",
    ]
    return all(path.exists() for path in required)


def _prepared_ready(run_root: Path, dataset: str) -> bool:
    root = _dataset_root(run_root, dataset)
    required = [
        root / "dataset.pt",
        root / "partition/partition.json",
        root / "partition/true-modality.csv",
    ]
    return all(path.is_file() and path.stat().st_size > 0 for path in required)


def _run_one(
    dataset: str,
    run_root: str,
    from_fingerprints: bool = False,
    from_prepared: bool = False,
) -> str:
    from msl.datasets.pipeline import build_holdout
    from msl.discovery.stage import build_fingerprints, discover, search_thresholds

    output_root = Path(run_root)
    dest = _dataset_root(output_root, dataset)
    if _complete(output_root, dataset):
        return f"skip discovery {dataset}"
    if from_fingerprints:
        if not _fingerprints_ready(output_root, dataset):
            raise FileNotFoundError(f"incomplete precomputed fingerprints for {dataset}: {dest}")
        for generated in (dest / "isodata_search", dest / "clustering"):
            if generated.exists():
                shutil.rmtree(generated)
        print(f"start discovery from fingerprints {dataset}", flush=True)
    elif from_prepared:
        if not _prepared_ready(output_root, dataset):
            raise FileNotFoundError(f"incomplete prepared data for {dataset}: {dest}")
        for generated in (dest / "fingerprints", dest / "isodata_search", dest / "clustering"):
            if generated.exists():
                shutil.rmtree(generated)
        print(f"start discovery from prepared data {dataset}", flush=True)
        build_fingerprints(dataset, output_root)
    else:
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


def run_discovery(
    run_root: Path,
    datasets: tuple[str, ...] | None = None,
    *,
    workers: int = 1,
    from_fingerprints: bool = False,
    from_prepared: bool = True,
) -> None:
    """Build fresh encoder fingerprints and all frozen cluster assignments."""
    if from_fingerprints and from_prepared:
        raise ValueError("fingerprint and prepared modes are mutually exclusive")
    if not 1 <= workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    selected = tuple(datasets or dataset_names())
    initial = [dataset for dataset in selected if not _complete(run_root, dataset)]
    workers = min(workers, max(1, len(initial)))
    context = mp.get_context("spawn")
    while True:
        pending = [dataset for dataset in selected if not _complete(run_root, dataset)]
        if not pending:
            break
        active_workers = min(workers, len(pending))
        print(f"DISCOVERY_WAVE workers={active_workers} pending={len(pending)}", flush=True)
        errors = []
        with ProcessPoolExecutor(max_workers=active_workers, mp_context=context, max_tasks_per_child=1) as pool:
            futures = {
                pool.submit(
                    _run_one,
                    dataset,
                    str(run_root),
                    from_fingerprints,
                    from_prepared,
                ): dataset
                for dataset in pending
            }
            for future in as_completed(futures):
                dataset = futures[future]
                try:
                    print(future.result(), flush=True)
                except BaseException as exc:
                    errors.append({"dataset": dataset, "error": repr(exc)})
                    print(f"FAILED discovery {dataset}: {exc!r}", flush=True)
                    traceback.print_exc()
        remaining = [dataset for dataset in selected if not _complete(run_root, dataset)]
        if not remaining:
            break
        if not errors:
            raise RuntimeError(f"{len(remaining)} discovery jobs remain without an error")
        if workers == 1:
            raise RuntimeError(f"{len(remaining)} discovery jobs still fail with one worker")
        workers -= 1
        print(f"DISCOVERY_FALLBACK next_workers={workers} remaining={len(remaining)}", flush=True)
    print(f"DISCOVERY_ALL_DONE completed={len(selected)}/{len(selected)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--datasets", nargs="+", choices=dataset_names())
    parser.add_argument("--from-fingerprints", action="store_true")
    parser.add_argument("--from-prepared", action="store_true")
    args = parser.parse_args()
    run_discovery(
        args.run_root,
        tuple(args.datasets or dataset_names()),
        workers=args.workers,
        from_fingerprints=args.from_fingerprints,
        from_prepared=args.from_prepared,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
