#!/usr/bin/env python3
"""Restart-safe orchestration of a fresh CSV-native formal reproduction.

This deliberately calls the frozen CLIs instead of reimplementing learning or
timing.  A run root is self-contained and never accepts snapshots, smoke
results, or historical JSON as an input.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from msl.protocol import SEEDS, TRAIN_CONDITIONS, dataset_names  # noqa: E402
from msl.evaluation.csv import existing_complete, validate_formal_csv  # noqa: E402
from msl.datasets.prepare import prepare  # noqa: E402
from msl.discovery.run import run_discovery  # noqa: E402
from msl.split_learning.runner import train_formal  # noqa: E402
from msl.baselines.load_balance.train import train_lb  # noqa: E402
from msl.baselines.hdc.train import train_hdc  # noqa: E402
from msl.d2d.publish import main as publish_timing  # noqa: E402
from msl.d2d.profile import main as build_profiles  # noqa: E402
from msl.evaluation.summary import main as summarize_results  # noqa: E402

ALL_STAGES = ("data", "discovery", "profiles", "sl", "baselines", "timing", "audit", "plots")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def git_state() -> dict:
    return {"commit": subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=ROOT, text=True).strip(), "dirty": bool(subprocess.check_output(("git", "status", "--porcelain"), cwd=ROOT, text=True).strip())}


def source_root(run_root: Path) -> Path:
    return run_root / "source_build" / "runs" / "scheduling"


def state_path(run_root: Path) -> Path: return run_root / "state.json"


def initialize(run_root: Path) -> None:
    if run_root.exists() and any(run_root.iterdir()):
        if not (run_root / "manifest.json").is_file():
            raise FileExistsError(f"refuse non-reproduction directory: {run_root}")
        return
    run_root.mkdir(parents=True, exist_ok=True)
    protocol = ROOT / "FORMAL_PROTOCOL.md"
    config_files = ("configs/scheduling/default.yaml", "configs/d2d/default.yaml", "environment.yml")
    snapshots = {}
    for relative in config_files:
        source, target = ROOT / relative, run_root / "config_snapshot" / relative.replace("/", "__")
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(source.read_bytes()); snapshots[relative] = {"path": str(target), "sha256": digest(source)}
    manifest = {"protocol": "formal-reproduction-v1", "created_at_unix": time.time(), "git": git_state(), "formal_protocol_sha256": digest(protocol), "formal_protocol": str(protocol), "configuration_snapshots": snapshots, "source_policy": "fresh artifacts generated below this run root only; snapshots, smoke outputs, and legacy JSON are forbidden", "layout": {"source": "source_build/runs/scheduling", "metrics": "metrics", "profiles": "profiles", "timing": "timing", "reports": "reports", "logs": "logs"}}
    atomic_json(run_root / "manifest.json", manifest); atomic_json(state_path(run_root), {"status": "RUNNING", "stages": {}})
    (run_root / "protocol_snapshot.md").write_bytes(protocol.read_bytes())
    (run_root / "logs").mkdir()


def mark(run_root: Path, stage: str, status: str, **details) -> None:
    state = json.loads(state_path(run_root).read_text())
    state["stages"][stage] = {"status": status, "updated_at_unix": time.time(), **details}
    state["status"] = "FAILED" if status == "FAILED" else state.get("status", "RUNNING")
    atomic_json(state_path(run_root), state)


def execute(run_root: Path, key: str, command: list[str], dry_run: bool) -> None:
    log = run_root / "logs" / f"{key}.log"
    mark(run_root, key, "RUNNING", command=command, log=str(log))
    if dry_run:
        log.write_text("DRY RUN\n$ " + " ".join(command) + "\n", encoding="utf-8"); mark(run_root, key, "SUCCESS", dry_run=True, command=command, log=str(log)); return
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    try:
        with log.open("a", encoding="utf-8") as handle:
            handle.write("$ " + " ".join(command) + "\n"); handle.flush()
            subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
        mark(run_root, key, "SUCCESS", command=command, log=str(log))
    except BaseException as exc:
        mark(run_root, key, "FAILED", command=command, log=str(log), error=repr(exc)); raise


def execute_action(run_root: Path, key: str, label: str, action, dry_run: bool) -> None:
    """Run a paper module directly while preserving run-local logs and state."""
    log = run_root / "logs" / f"{key}.log"
    mark(run_root, key, "RUNNING", command=[label], log=str(log))
    if dry_run:
        log.write_text(f"DRY RUN\n$ {label}\n", encoding="utf-8")
        mark(run_root, key, "SUCCESS", dry_run=True, command=[label], log=str(log))
        return
    try:
        with log.open("a", encoding="utf-8") as handle, contextlib.redirect_stdout(handle), contextlib.redirect_stderr(handle):
            action()
        mark(run_root, key, "SUCCESS", command=[label], log=str(log))
    except BaseException as exc:
        mark(run_root, key, "FAILED", command=[label], log=str(log), error=repr(exc))
        raise


def prepared(source: Path, datasets: tuple[str, ...]) -> bool:
    return all((source / dataset / "dataset.pt").is_file() and (source / dataset / "partition" / "partition.json").is_file() for dataset in datasets)


def discovered(source: Path, datasets: tuple[str, ...]) -> bool:
    return prepared(source, datasets) and all((source / dataset / "clustering" / "assignments.csv").is_file() and (source / dataset / "fingerprints" / "client_encoders").is_dir() for dataset in datasets)


def metric_complete(root: Path, dataset: str, method: str, seed: int) -> bool:
    path = root / dataset / method / f"seed_{seed}.csv"
    return path.is_file() and existing_complete(path, 200, 10)


def require_fresh_source(source: Path, run_root: Path) -> None:
    if not source.resolve().is_relative_to(run_root.resolve()):
        raise ValueError("formal source must be generated inside --run-root; snapshots are forbidden")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--stage", choices=(*ALL_STAGES, "all"), default="all")
    parser.add_argument("--dataset", choices=dataset_names())
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(); initialize(args.run_root)
    datasets = (args.dataset,) if args.dataset else tuple(dataset_names()); seeds = (args.seed,) if args.seed else tuple(SEEDS)
    stages = ALL_STAGES if args.stage == "all" else (args.stage,); source = source_root(args.run_root); require_fresh_source(source, args.run_root)
    py = sys.executable
    for stage in stages:
        if stage == "data":
            if prepared(source, datasets): mark(args.run_root, "data", "SUCCESS", skipped=True, source=str(source)); continue
            execute_action(args.run_root, "data", "datasets.prepare", lambda: prepare(source, datasets, device=args.device), args.dry_run)
        elif stage == "discovery":
            if not args.dry_run and not prepared(source, datasets): mark(args.run_root, "discovery", "BLOCKED", reason="data stage is incomplete"); raise RuntimeError("BLOCKED: data stage is incomplete")
            if discovered(source, datasets): mark(args.run_root, "discovery", "SUCCESS", skipped=True); continue
            execute_action(args.run_root, "discovery", "discovery.run_discovery", lambda: run_discovery(source, datasets, workers=args.workers, from_prepared=True), args.dry_run)
        elif stage == "profiles":
            if args.dataset is not None and not args.dry_run:
                mark(args.run_root, "profiles", "BLOCKED", reason="traceable formal Profile manifest is all-dataset only"); raise RuntimeError("BLOCKED: traceable formal Profile manifest is all-dataset only")
            if not args.dry_run and not discovered(source, datasets): mark(args.run_root, "profiles", "BLOCKED", reason="discovery stage is incomplete"); raise RuntimeError("BLOCKED: discovery stage is incomplete")
            manifest = args.run_root / "profiles" / "profile_manifest.json"
            if manifest.is_file() and json.loads(manifest.read_text()).get("status") == "SUCCESS": mark(args.run_root, "profiles", "SUCCESS", skipped=True); continue
            execute_action(
                args.run_root, "profiles", "d2d.profile",
                lambda: build_profiles([
                    "--source-root", str(source), "--output-root", str(args.run_root / "profiles"),
                    "--cpu-id", "0", "--monitor-cpu-id", "1",
                ]), args.dry_run,
            )
        elif stage == "sl":
            if not args.dry_run and not discovered(source, datasets): mark(args.run_root, "sl", "BLOCKED", reason="discovery stage is incomplete"); raise RuntimeError("BLOCKED: discovery stage is incomplete")
            for dataset in datasets:
                for method in TRAIN_CONDITIONS:
                    for seed in seeds:
                        key = f"sl_{dataset}_{method}_{seed}"
                        if metric_complete(args.run_root / "metrics", dataset, method, seed): mark(args.run_root, key, "SUCCESS", skipped=True); continue
                        execute_action(
                            args.run_root, key, f"split_learning.train_formal {dataset} {method} seed={seed}",
                            lambda dataset=dataset, method=method, seed=seed: train_formal(
                                dataset, method, seed, source, args.run_root / "metrics", device=args.device
                            ), args.dry_run,
                        )
        elif stage == "baselines":
            if not args.dry_run and not discovered(source, datasets): mark(args.run_root, "baselines", "BLOCKED", reason="discovery stage is incomplete"); raise RuntimeError("BLOCKED: discovery stage is incomplete")
            for dataset in datasets:
                for baseline in ("load_balance", "hdc"):
                    for seed in seeds:
                        key = f"{baseline}_{dataset}_{seed}"
                        if metric_complete(args.run_root / "metrics", dataset, baseline, seed): mark(args.run_root, key, "SUCCESS", skipped=True); continue
                        action = (
                            lambda dataset=dataset, seed=seed: train_lb(
                                dataset, seed, source, args.run_root / "baseline_artifacts",
                                device=args.device, results_root=args.run_root / "metrics",
                            )
                            if baseline == "load_balance"
                            else lambda dataset=dataset, seed=seed: train_hdc(
                                dataset, "isodata", seed, source, args.run_root / "baseline_artifacts",
                                device=args.device, results_root=args.run_root / "metrics",
                            )
                        )
                        execute_action(args.run_root, key, f"baselines.{baseline} {dataset} seed={seed}", action, args.dry_run)
        elif stage == "timing":
            manifest = args.run_root / "profiles" / "profile_manifest.json"
            if not args.dry_run and not manifest.is_file(): mark(args.run_root, "timing", "BLOCKED", reason="successful Profile manifest is required"); raise RuntimeError("BLOCKED: successful Profile manifest is required")
            for dataset in datasets:
                for seed in seeds:
                    required = ("isodata", "load_balance", "hdc")
                    if not args.dry_run and not all(metric_complete(args.run_root / "metrics", dataset, method, seed) for method in required): mark(args.run_root, f"timing_{dataset}_{seed}", "BLOCKED", reason="missing real metric CSV"); raise RuntimeError(f"BLOCKED: missing real metric CSV for {dataset}/seed_{seed}")
                    key = f"timing_{dataset}_{seed}"; output = args.run_root / "timing" / dataset / f"seed_{seed}"
                    if (output / "summary.json").is_file(): mark(args.run_root, key, "SUCCESS", skipped=True); continue
                    execute_action(
                        args.run_root, key, f"d2d.publish {dataset} seed={seed}",
                        lambda dataset=dataset, seed=seed, output=output: publish_timing([
                            "--dataset", dataset, "--seed", str(seed), "--source-root", str(source),
                            "--performance-root", str(args.run_root / "metrics"), "--profile-manifest", str(manifest),
                            "--output-root", str(output),
                        ]), args.dry_run,
                    )
        elif stage == "audit":
            if args.dry_run:
                mark(args.run_root, "audit", "SUCCESS", dry_run=True, datasets=list(datasets), seeds=list(seeds)); continue
            for dataset in datasets:
                for method in (*TRAIN_CONDITIONS, "load_balance", "hdc"):
                    for seed in seeds: validate_formal_csv(args.run_root / "metrics" / dataset / method / f"seed_{seed}.csv", 200, 10)
            mark(args.run_root, "audit", "SUCCESS", datasets=list(datasets), seeds=list(seeds))
        elif stage == "plots":
            execute_action(args.run_root, "plots", "evaluation.summary", lambda: summarize_results([
                "--results-root", str(args.run_root / "metrics"), "--output-root", str(args.run_root / "reports"), "--require-complete",
            ]), args.dry_run)
    state = json.loads(state_path(args.run_root).read_text(encoding="utf-8"))
    if state.get("status") != "FAILED" and all(row.get("status") == "SUCCESS" for row in state["stages"].values()):
        state["status"] = "SUCCESS"
        atomic_json(state_path(args.run_root), state)
    return 0


if __name__ == "__main__": raise SystemExit(main())
