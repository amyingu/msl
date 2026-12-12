#!/usr/bin/env python3
"""Run the original D2D suite or a matched CSFL-G comparison from offline profiles."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from msl.protocol import EVAL_EVERY, ROUNDS, SEEDS, dataset_names, scheduling_multipliers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=dataset_names(), action="append")
    parser.add_argument("--seed", choices=SEEDS, type=int, action="append")
    parser.add_argument("--stage", choices=("profile", "timing"), default="timing")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--clients-per-cluster", type=int, choices=scheduling_multipliers(), action="append", help="repeat to run scale ablations")
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/formal"))
    parser.add_argument("--source-root", type=Path, help="reuse an existing preparation/ directory read-only")
    parser.add_argument("--compare-csfl-g", action="store_true",
                        help="compare CSFL-G with MSL and no offload, using only the ISODATA training CSV")
    parser.add_argument("--profile-root", type=Path)
    parser.add_argument("--profile-manifest", type=Path)
    parser.add_argument("--cpu-id", type=int, default=0)
    parser.add_argument("--monitor-cpu-id", type=int, default=1)
    parser.add_argument("--stage-repeats", type=int, default=8)
    parser.add_argument("--server-repeats", type=int, default=20)
    parser.add_argument("--hdc-repeats", type=int, default=3)
    parser.add_argument("--cpu-min-ghz", type=float, default=0.3)
    parser.add_argument("--cpu-max-ghz", type=float, default=2.0)
    parser.add_argument("--d2d-radius-m", type=float, default=4.0)
    parser.add_argument("--d2d-carrier-ghz", type=float, default=60.0)
    parser.add_argument("--d2d-bandwidth-ghz", type=float, default=2.16)
    parser.add_argument("--d2d-transmit-power-dbm", type=float, default=10.0)
    parser.add_argument("--uplink-bandwidth-mhz", type=float, default=400.0)
    parser.add_argument("--downlink-bandwidth-mhz", type=float, default=400.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    names = tuple(args.dataset or dataset_names())
    seeds = tuple(args.seed or SEEDS)
    multipliers = tuple(args.clients_per_cluster or (1,))
    source = args.source_root or args.output_root / "preparation"
    profile_root = args.profile_root or args.output_root / "profiles"
    profile_manifest = args.profile_manifest or profile_root / "manifest.json"
    metrics = args.results_root or args.output_root / "training"
    timing_dir = "d2d_csfl_g" if args.compare_csfl_g else "d2d"
    timing = args.output_root / timing_dir
    development = args.rounds != ROUNDS or args.eval_every != EVAL_EVERY
    if development:
        base = args.output_root / "development" / f"r{args.rounds}_e{args.eval_every}"
        metrics = args.results_root or base / "training"
        timing = base / timing_dir
    if any(not (source / name / "discovery" / "assignments.csv").is_file() for name in names):
        raise FileNotFoundError("prepared discovery artifacts are absent; run `python experiment/prepare.py` first")
    if args.stage == "timing" and not profile_manifest.is_file():
        raise FileNotFoundError(
            "fixed Profile manifest is absent; run the explicit one-time "
            "`python experiment/simulate.py --stage profile ...` calibration first"
        )
    if args.stage == "profile":
        from msl.d2d.profiles import main as build_profiles

        build_profiles([
            "--source-root", str(source), "--output-root", str(profile_root),
            "--cpu-id", str(args.cpu_id), "--monitor-cpu-id", str(args.monitor_cpu_id),
            "--stage-repeats", str(args.stage_repeats), "--server-repeats", str(args.server_repeats),
            "--hdc-repeats", str(args.hdc_repeats), "--datasets", *names,
        ])
        return 0

    from msl.d2d.results import main as publish

    physical = [
        "--cpu-min-ghz", str(args.cpu_min_ghz), "--cpu-max-ghz", str(args.cpu_max_ghz),
        "--d2d-radius-m", str(args.d2d_radius_m), "--d2d-carrier-ghz", str(args.d2d_carrier_ghz),
        "--d2d-bandwidth-ghz", str(args.d2d_bandwidth_ghz),
        "--d2d-transmit-power-dbm", str(args.d2d_transmit_power_dbm),
        "--uplink-bandwidth-mhz", str(args.uplink_bandwidth_mhz),
        "--downlink-bandwidth-mhz", str(args.downlink_bandwidth_mhz),
    ]
    for multiplier in multipliers:
        multiplier_metrics = metrics / f"M{multiplier}"
        multiplier_timing = timing / f"M{multiplier}"
        for dataset in names:
            for seed in seeds:
                publish([
                    "--dataset", dataset, "--seed", str(seed),
                    "--source-root", str(source), "--performance-root", str(multiplier_metrics),
                    "--profile-manifest", str(profile_manifest),
                    "--output-root", str(multiplier_timing / dataset / f"seed_{seed}"),
                    "--rounds", str(args.rounds), "--eval-every", str(args.eval_every),
                    "--clients-per-cluster", str(multiplier),
                    *(["--development"] if development else []),
                    *(["--compare-csfl-g"] if args.compare_csfl_g else []), *physical,
                ])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
