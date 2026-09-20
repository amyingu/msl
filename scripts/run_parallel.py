#!/usr/bin/env python3
"""Run remaining neural or HDC train jobs on one GPU with several workers."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.protocol import DATASETS, SEEDS, TRAIN_CONDITIONS, budgets_for, dataset_names


def _ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _run_dir(kind: str, root: Path, dataset: str, budget: int, seed: int, condition: str) -> Path:
    unit = DATASETS[dataset]["unit"]
    folder = "training" if kind == "neural" else "hdc"
    return root / dataset / unit / folder / f"B{budget}" / f"seed_{seed}" / condition


def pending_jobs(kind: str, root: Path) -> list[tuple[str, int, int, str]]:
    jobs = []
    for dataset in dataset_names():
        for budget in budgets_for(dataset):
            for seed in SEEDS:
                for condition in TRAIN_CONDITIONS:
                    dest = _run_dir(kind, root, dataset, budget, seed, condition)
                    if not _ready(dest / "metrics_final.json"):
                        jobs.append((dataset, budget, seed, condition))
    return jobs


def run_one(kind: str, dataset: str, budget: int, seed: int, condition: str, output_root: str, device: str) -> str:
    sys.path.insert(0, str(ROOT / "src"))
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", device.replace("cuda:", "") if device.startswith("cuda") else os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    from msl.hdc.train import train_hdc
    from msl.train.trainer import train_one

    root = Path(output_root)
    dest = _run_dir(kind, root, dataset, budget, seed, condition)
    if _ready(dest / "metrics_final.json"):
        return f"skip {kind} {dataset} B{budget} seed={seed} {condition}"
    if dest.exists():
        shutil.rmtree(dest)
    label = f"{kind} {dataset} B{budget} seed={seed} {condition}"
    print(f"start {label} pid={os.getpid()}", flush=True)
    try:
        if kind == "neural":
            train_one(dataset, condition, seed, root, device=device, budget=budget)
        else:
            train_hdc(dataset, condition, seed, root, device=device, budget=budget)
    except Exception:
        traceback.print_exc()
        raise
    return f"done {label}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("neural", "hdc"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    jobs = pending_jobs(args.kind, args.output_root)
    print(f"{args.kind} pending={len(jobs)} workers={args.workers}", flush=True)
    if not jobs:
        return
    workers = max(1, min(args.workers, len(jobs)))
    ctx = mp.get_context("spawn")
    while jobs:
        errors = []
        print(f"wave pending={len(jobs)} workers={workers}", flush=True)
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = [
                pool.submit(run_one, args.kind, dataset, budget, seed, condition, str(args.output_root), args.device)
                for dataset, budget, seed, condition in jobs
            ]
            for future in as_completed(futures):
                try:
                    print(future.result(), flush=True)
                except Exception as exc:
                    errors.append(str(exc))
                    print(f"FAILED {exc}", flush=True)
        jobs = pending_jobs(args.kind, args.output_root)
        if not jobs:
            break
        if not errors:
            raise SystemExit(f"{len(jobs)} jobs still pending without a recorded failure")
        if workers == 1:
            raise SystemExit(f"{len(jobs)} jobs failed after single-worker retry")
        workers = max(1, workers // 2)
        print(f"retry remaining={len(jobs)} workers={workers}", flush=True)


if __name__ == "__main__":
    main()
