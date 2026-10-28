#!/usr/bin/env python3
"""CSV-native formal D2D timing publisher; never reads legacy convergence JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.d2d.config import load_config  # noqa: E402
from msl.d2d.costs import StageCost  # noqa: E402
from msl.d2d.formal import _read_csv_map, _round_trace, compute_seconds  # noqa: E402
from msl.d2d.formal_results import write_four_policy_timed_curves  # noqa: E402
from msl.d2d.frozen_world import assign_physical_world  # noqa: E402
from msl.protocol import EVAL_EVERY, ROUNDS  # noqa: E402
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups  # noqa: E402
from msl.split_learning.common import scheduling_plan  # noqa: E402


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


def main() -> int:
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
    args = parser.parse_args()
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
