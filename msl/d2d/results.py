#!/usr/bin/env python3
"""CSV-native formal D2D timing publisher; never reads legacy convergence JSON."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

from msl.d2d.physics import load_config
from msl.d2d.clock import StageCost
from msl.d2d.clock import _read_csv_map, _round_trace, compute_seconds
from msl.d2d.wireless import assign_physical_world
from msl.protocol import EVAL_EVERY, ROUNDS
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups
from msl.split_learning.common import scheduling_plan
from msl.evaluation.csv import validate_formal_csv

_TIMED_FIELDS = ("round", "accuracy", "macro_f1", "weighted_f1", "cumulative_time_s")


def _write_timed_curve(performance_csv: Path, round_seconds: list[float], output: Path, rounds: int, eval_every: int, initial_time_s: float) -> Path:
    rows = validate_formal_csv(performance_csv, rounds, eval_every)
    if len(round_seconds) != rounds or any(not math.isfinite(value) or value < 0 for value in round_seconds):
        raise ValueError("clock must provide one finite non-negative duration per training round")
    if not math.isfinite(initial_time_s) or initial_time_s < 0:
        raise ValueError("initial_time_s must be finite and non-negative")
    cumulative = [float(initial_time_s)]
    for value in round_seconds: cumulative.append(cumulative[-1] + float(value))
    output.parent.mkdir(parents=True, exist_ok=True); temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_TIMED_FIELDS); writer.writeheader()
        for row in rows: writer.writerow({**row, "cumulative_time_s": cumulative[int(row["round"])]})
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(output); return output


def write_four_policy_timed_curves(performance: dict[str, Path], clocks: dict[str, list[float]], output_root: Path, *, rounds: int = 200, eval_every: int = 10, initial_times: dict[str, float] | None = None) -> dict[str, Path]:
    required = {"ours_no_d2d", "ours_d2d", "load_balance", "hdc"}
    if set(performance) != required or set(clocks) != required: raise ValueError(f"expected exactly {sorted(required)}")
    if validate_formal_csv(Path(performance["ours_no_d2d"]), rounds, eval_every) != validate_formal_csv(Path(performance["ours_d2d"]), rounds, eval_every):
        raise ValueError("ours_no_d2d and ours_d2d must use identical performance rows")
    initial_times = {name: 0.0 for name in required} if initial_times is None else initial_times
    if set(initial_times) != required: raise ValueError(f"initial_times must contain exactly {sorted(required)}")
    return {name: _write_timed_curve(Path(performance[name]), clocks[name], Path(output_root) / f"{name}.csv", rounds, eval_every, float(initial_times[name])) for name in sorted(required)}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(path: Path, source_root: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "SUCCESS" or manifest.get("protocol") != "formal-d2d-profile-manifest-v1":
        raise ValueError("profile manifest is not a successful formal v2 profile batch")
    if Path(manifest.get("source_root", "")).resolve() != source_root.resolve():
        raise ValueError("profile manifest source root does not match requested formal source root")
    for name, path_text in manifest["profiles"].items():
        actual = Path(path_text)
        if not actual.is_file() or digest(actual) != manifest["sha256"][name]:
            raise ValueError(f"profile manifest mismatch or missing file: {name}")
    if "client_reports" not in manifest["profiles"]:
        raise ValueError("profile manifest lacks opaque client compute reports")
    hdc = Path(manifest["profiles"]["hdc"])
    metadata = json.loads(hdc.with_suffix(hdc.suffix + ".metadata.json").read_text(encoding="utf-8"))
    if metadata.get("csv_sha256") != digest(hdc):
        raise ValueError("HDC profile metadata digest mismatch")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--performance-root", required=True, type=Path)
    parser.add_argument("--profile-manifest", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--development", action="store_true", help="explicitly allow a short, non-formal smoke")
    args = parser.parse_args(argv)
    if not args.development and (args.rounds != ROUNDS or args.eval_every != EVAL_EVERY):
        raise ValueError("formal timing requires the frozen 200-round, 10-round-evaluation protocol")
    manifest = verify_manifest(args.profile_manifest, args.source_root)
    profiles = manifest["profiles"]
    source = args.source_root / args.dataset
    groups = canonicalize_groups(_read_csv_map(source / "clustering" / "assignments.csv", "pred_cluster", method="isodata"))
    q_hat, budget = scheduling_plan("isodata", 1, groups)
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, args.seed)
    reports = json.loads(Path(profiles["client_reports"]).read_text(encoding="utf-8"))
    if reports.get("protocol") != "client-reported-opaque-compute-profile-v1":
        raise ValueError("invalid client compute report protocol")
    client_reports = reports["clients"][args.dataset]
    stage_catalog = reports["stage_catalog"]
    hdc_catalog = reports["hdc_catalog"]
    server_profiles = json.loads(Path(profiles["server"]).read_text(encoding="utf-8"))["rows"]
    world = assign_physical_world(sorted(groups), args.seed, load_config(), dataset=args.dataset)
    clocks = {"ours_no_d2d": [], "ours_d2d": [], "load_balance": [], "hdc": []}
    traces = []
    for round_index in range(1, args.rounds + 1):
        selected = scheduler.sample_round()
        stages = {client: [StageCost(stage_id=int(row["stage_id"]), name=str(row["stage_name"]), forward_cycles=float(row["forward_cycles_per_sample"]), backward_cycles=float(row["backward_cycles_per_sample"]), activation_bytes=float(row["activation_bytes_per_sample"]), gradient_bytes=float(row["gradient_bytes_per_sample"]), parameter_bytes=float(row["parameter_bytes"]), buffer_bytes=float(row.get("buffer_bytes", 0.0))) for row in stage_catalog[client_reports[client]]] for client in selected}
        hdc = {client: (float(hdc_catalog[client_reports[client]]["cycles_per_sample"]), float(hdc_catalog[client_reports[client]]["output_bytes_per_sample"])) for client in selected}
        trace = _round_trace(args.dataset, args.seed, round_index, selected, stages, hdc, world, server_profiles, 1, q_hat)
        for policy in clocks:
            clocks[policy].append(float(trace[policy]["round_s"]))
            traces.append(trace[policy])
    base = args.performance_root / args.dataset
    performance = {
        "ours_no_d2d": base / "isodata" / f"seed_{args.seed}.csv",
        "ours_d2d": base / "isodata" / f"seed_{args.seed}.csv",
        "load_balance": base / "load_balance" / f"seed_{args.seed}.csv",
        "hdc": base / "hdc" / f"seed_{args.seed}.csv",
    }
    partition = json.loads((source / "partition" / "partition.json").read_text(encoding="utf-8"))
    sample_count = {str(row["client_id"]): len(row["sample_indices"]) for row in partition["clients"]}
    hdc_preprocessing = max(compute_seconds(float(hdc_catalog[client_reports[client]]["cycles_per_sample"]), sample_count[client], world.frequency_hz[client]) for client in groups)
    initial = {"ours_no_d2d": 0.0, "ours_d2d": 0.0, "load_balance": 0.0, "hdc": hdc_preprocessing}
    timed = write_four_policy_timed_curves(performance, clocks, args.output_root, rounds=args.rounds, eval_every=args.eval_every, initial_times=initial)
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / "trace.jsonl").open("w", encoding="utf-8") as handle:
        for row in traces: handle.write(json.dumps(row) + "\n")
    summary = {"status": "SUCCESS", "formal": not args.development, "dataset": args.dataset, "seed": args.seed, "rounds": args.rounds, "eval_every": args.eval_every, "q_hat": q_hat, "budget": budget, "profile_manifest": str(args.profile_manifest), "profile_manifest_sha256": digest(args.profile_manifest), "performance": {name: str(path) for name, path in performance.items()}, "timed": {name: str(path) for name, path in timed.items()}, "initial_times_s": initial, "world_sha256": world.digest()}
    (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(args.output_root / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
