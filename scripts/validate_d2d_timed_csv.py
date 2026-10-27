#!/usr/bin/env python3
"""Development-only join of real metric CSVs with frozen event-clock traces."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.d2d.config import load_config  # noqa: E402
from msl.d2d.formal import (  # noqa: E402
    _read_csv_map,
    _read_truth,
    _round_trace,
    compute_seconds,
    load_hdc_profiles,
    load_stage_profiles,
)
from msl.d2d.formal_results import write_four_policy_timed_curves  # noqa: E402
from msl.d2d.frozen_world import assign_physical_world  # noqa: E402
from msl.train.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups  # noqa: E402
from msl.train.trainer import scheduling_plan  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--rounds", required=True, type=int)
    parser.add_argument("--eval-every", required=True, type=int)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--performance-root", required=True, type=Path)
    parser.add_argument("--stage-profile", required=True, type=Path)
    parser.add_argument("--server-profile", required=True, type=Path)
    parser.add_argument("--hdc-profile", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    source = args.source_root / args.dataset
    groups = canonicalize_groups(_read_csv_map(source / "clustering" / "assignments.csv", "pred_cluster", "isodata"))
    q_hat, budget = scheduling_plan("isodata", 1, groups)
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, args.seed)
    truth = _read_truth(source / "partition" / "true-modality.csv")
    profiles = load_stage_profiles(args.stage_profile)
    hdc_profiles = load_hdc_profiles(args.hdc_profile)
    server_profiles = json.loads(args.server_profile.read_text(encoding="utf-8"))["rows"]
    world = assign_physical_world(sorted(groups), args.seed, load_config(), dataset=args.dataset)
    clocks = {"ours_no_d2d": [], "ours_d2d": [], "load_balance": [], "hdc": []}
    for round_index in range(1, args.rounds + 1):
        selected = scheduler.sample_round()
        stages = {client: profiles[(args.dataset, truth[client])] for client in selected}
        hdc = {client: hdc_profiles[(args.dataset, truth[client])] for client in selected}
        trace = _round_trace(args.dataset, args.seed, round_index, selected, stages, hdc, world, server_profiles, 1, q_hat)
        for policy in clocks:
            clocks[policy].append(float(trace[policy]["round_s"]))
    base = args.performance_root / args.dataset
    performance = {
        "ours_no_d2d": base / "isodata" / f"seed_{args.seed}.csv",
        "ours_d2d": base / "isodata" / f"seed_{args.seed}.csv",
        "load_balance": base / "load_balance" / f"seed_{args.seed}.csv",
        "hdc": base / "hdc" / f"seed_{args.seed}.csv",
    }
    partition = json.loads((source / "partition" / "partition.json").read_text(encoding="utf-8"))
    sample_count = {str(row["client_id"]): len(row["sample_indices"]) for row in partition["clients"]}
    hdc_preprocessing = max(
        compute_seconds(hdc_profiles[(args.dataset, truth[client])][0], sample_count[client], world.frequency_hz[client])
        for client in groups
    )
    initial_times = {"ours_no_d2d": 0.0, "ours_d2d": 0.0, "load_balance": 0.0, "hdc": hdc_preprocessing}
    output = write_four_policy_timed_curves(performance, clocks, args.output_root, rounds=args.rounds, eval_every=args.eval_every, initial_times=initial_times)
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps({"dataset": args.dataset, "seed": args.seed, "q_hat": q_hat, "budget": budget, "performance": {key: str(value) for key, value in performance.items()}, "timed": {key: str(value) for key, value in output.items()}, "round_seconds": clocks, "initial_times": initial_times}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(args.output_root / "summary.json")


if __name__ == "__main__":
    main()
