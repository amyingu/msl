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

from msl.d2d.physics import load_config, validate_config
from msl.d2d.profiles import validate_profile_compatibility
from msl.d2d.clock import StageCost
from msl.d2d.clock import _read_csv_map, _round_trace, compute_seconds, neural_trace
from msl.d2d.wireless import assign_physical_world
from msl.protocol import DATASETS, EVAL_EVERY, ROUNDS, scheduling_multipliers
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups
from msl.split_learning.common import scheduling_plan
from msl.evaluation.csv import validate_formal_csv

_TIMED_FIELDS = ("round", "accuracy", "macro_f1", "weighted_f1", "round_time_s", "cumulative_time_s")


def _write_timed_curve(performance_csv: Path, round_seconds: list[float], output: Path, rounds: int, eval_every: int, initial_time_s: float) -> Path:
    rows = validate_formal_csv(performance_csv, rounds, eval_every)
    if len(round_seconds) != rounds or any(not math.isfinite(value) or value < 0 for value in round_seconds):
        raise ValueError("clock must provide one finite non-negative duration per training round")
    if not math.isfinite(initial_time_s) or initial_time_s < 0:
        raise ValueError("initial_time_s must be finite and non-negative")
    cumulative = [float(initial_time_s)]
    for value in round_seconds: cumulative.append(cumulative[-1] + float(value))
    if output.exists():
        raise FileExistsError(
            f"refusing to overwrite formal timing output: {output}; "
            "use a fresh --output-root for a new reproduction"
        )
    output.parent.mkdir(parents=True, exist_ok=True); temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_TIMED_FIELDS); writer.writeheader()
        for row in rows:
            point = int(row["round"])
            elapsed = sum(round_seconds[point - eval_every:point]) if point else 0.0
            writer.writerow({**row, "round_time_s": elapsed, "cumulative_time_s": cumulative[point]})
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(output); return output


def write_four_policy_timed_curves(performance: dict[str, Path], clocks: dict[str, list[float]], output_root: Path, *, rounds: int = 200, eval_every: int = 10, initial_times: dict[str, float] | None = None) -> dict[str, Path]:
    required = {"ours_no_d2d", "ours_d2d", "load_balance", "hdc"}
    if set(performance) != required or set(clocks) != required: raise ValueError(f"expected exactly {sorted(required)}")
    if validate_formal_csv(Path(performance["ours_no_d2d"]), rounds, eval_every) != validate_formal_csv(Path(performance["ours_d2d"]), rounds, eval_every):
        raise ValueError("ours_no_d2d and ours_d2d must use identical performance rows")
    initial_times = {name: 0.0 for name in required} if initial_times is None else initial_times
    if set(initial_times) != required: raise ValueError(f"initial_times must contain exactly {sorted(required)}")
    occupied = [Path(output_root) / f"{name}.csv" for name in required if (Path(output_root) / f"{name}.csv").exists()]
    if occupied:
        raise FileExistsError(
            "refusing to overwrite formal timing output(s): "
            + ", ".join(str(path) for path in sorted(occupied))
            + "; use a fresh --output-root for a new reproduction"
        )
    return {name: _write_timed_curve(Path(performance[name]), clocks[name], Path(output_root) / f"{name}.csv", rounds, eval_every, float(initial_times[name])) for name in sorted(required)}


def _physical_config(args: argparse.Namespace) -> dict:
    config = load_config()
    config["f_hz"] = {"low": args.cpu_min_ghz * 1e9, "high": args.cpu_max_ghz * 1e9}
    config["topology"]["local_disk_radius_m"] = args.d2d_radius_m
    config["d2d"]["radius_m"] = args.d2d_radius_m
    config["d2d"]["carrier_frequency_hz"] = args.d2d_carrier_ghz * 1e9
    config["d2d"]["bandwidth_hz"] = args.d2d_bandwidth_ghz * 1e9
    config["d2d"]["transmit_power_dbm"] = args.d2d_transmit_power_dbm
    config["client_server"]["uplink"]["bandwidth_hz"] = args.uplink_bandwidth_mhz * 1e6
    config["client_server"]["downlink"]["bandwidth_hz"] = args.downlink_bandwidth_mhz * 1e6
    return validate_config(config)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(path: Path, source_root: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "SUCCESS" or manifest.get("protocol") != "formal-d2d-profile-manifest-v1":
        raise ValueError("Profile manifest is not a successful offline calibration")
    for name, path_text in manifest["profiles"].items():
        actual = Path(path_text)
        if not actual.is_absolute():
            actual = path.parent / actual
        if not actual.is_file() or digest(actual) != manifest["sha256"][name]:
            raise ValueError(f"Profile manifest mismatch or missing file: {name}")
    hdc = Path(manifest["profiles"]["hdc"])
    if not hdc.is_absolute(): hdc = path.parent / hdc
    if manifest.get("hdc_provenance", {}).get("csv_sha256") != digest(hdc):
        raise ValueError("HDC Profile metadata digest mismatch")
    return manifest


def _client_stages(catalog: list[dict]) -> list[StageCost]:
    return [StageCost(
        stage_id=int(row["stage_id"]), name=str(row["stage_name"]),
        forward_cycles=float(row["forward_cycles_per_sample"]),
        backward_cycles=float(row["backward_cycles_per_sample"]),
        activation_bytes=float(row["activation_bytes_per_sample"]),
        gradient_bytes=float(row["gradient_bytes_per_sample"]),
        parameter_bytes=float(row["parameter_bytes"]), buffer_bytes=float(row.get("buffer_bytes", 0.0)),
        optimizer_cycles=float(row.get("optimizer_cycles_per_sample", 0.0)), optimizer_batch=int(row["batch_size"]),
    ) for row in catalog]


def _compare_csfl_g(args, scheduler, world, stages, server_s):
    """Compare execution policies without fabricating independent learning curves."""
    from msl.d2d.validation import check_prepared_cuts

    out = args.output_root
    if out.exists():
        raise FileExistsError(f"refusing to overwrite a CSFL-G comparison: {out}")
    performance = args.performance_root / args.dataset / "isodata" / f"seed_{args.seed}.csv"
    validate_formal_csv(performance, args.rounds, args.eval_every)
    checked = check_prepared_cuts(args.dataset, args.source_root / args.dataset, args.seed)
    clocks = {policy: [] for policy in ("ours_no_d2d", "csfl_g", "ours_d2d")}
    events = []
    batch = DATASETS[args.dataset]["batch_size"]
    for index in range(1, args.rounds + 1):
        selected = scheduler.sample_round()
        n_of = dict.fromkeys(selected, batch)
        for policy, times in clocks.items():
            trace = neural_trace(policy, selected, stages, n_of, world, index, server_s)
            times.append(trace["round_s"])
            events.append(dict(round=index, policy=policy, selected=json.dumps(selected),
                               forward_sync_s=trace["forward_sync_s"], server_s=server_s,
                               backward_sync_s=trace["backward_sync_s"], round_s=trace["round_s"],
                               uplink_feature_bytes=sum(batch * stages[c][-1].activation_bytes for c in selected),
                               downlink_gradient_bytes=sum(batch * stages[c][-1].gradient_bytes for c in selected),
                               d2d_bytes=trace["d2d_bytes"], plans=json.dumps(trace["plans"]), **trace["pairing"]))
    out.mkdir(parents=True, exist_ok=False)
    for policy, times in clocks.items():
        _write_timed_curve(performance, times, out / f"{policy}.csv", args.rounds, args.eval_every, 0.0)
    if events:
        with (out / "rounds.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(events[0]))
            writer.writeheader()
            writer.writerows(events)
    metadata = dict(dataset=args.dataset, seed=args.seed, multiplier=args.clients_per_cluster,
                    shared_isodata_csv=str(performance.resolve()), performance_sha256=digest(performance),
                    cpu_checked_cuts=checked, profile_sha256=digest(args.profile_manifest),
                    world_sha256=world.digest(), physical_config=world.config,
                    clock="simulated forward + server + backward, excludes startup, scheduling and aggregation")
    (out / "comparison.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(out)
    return 0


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
    parser.add_argument("--compare-csfl-g", action="store_true")
    parser.add_argument("--cpu-min-ghz", type=float, default=0.3)
    parser.add_argument("--cpu-max-ghz", type=float, default=2.0)
    parser.add_argument("--d2d-radius-m", type=float, default=4.0)
    parser.add_argument("--d2d-carrier-ghz", type=float, default=60.0)
    parser.add_argument("--d2d-bandwidth-ghz", type=float, default=2.16)
    parser.add_argument("--d2d-transmit-power-dbm", type=float, default=10.0)
    parser.add_argument("--uplink-bandwidth-mhz", type=float, default=400.0)
    parser.add_argument("--downlink-bandwidth-mhz", type=float, default=400.0)
    parser.add_argument("--clients-per-cluster", type=int, choices=scheduling_multipliers(), default=1)
    args = parser.parse_args(argv)
    if not args.development and (args.rounds != ROUNDS or args.eval_every != EVAL_EVERY):
        raise ValueError("formal timing requires the frozen 200-round, 10-round-evaluation protocol")
    manifest = verify_manifest(args.profile_manifest, args.source_root)
    profiles = {
        name: str((args.profile_manifest.parent / value).resolve()) if not Path(value).is_absolute() else value
        for name, value in manifest["profiles"].items()
    }
    validate_profile_compatibility(args.source_root, args.dataset, Path(profiles["client_stages"]))
    source = args.source_root / args.dataset
    groups = canonicalize_groups(_read_csv_map(source / "discovery" / "assignments.csv", "pred_cluster", method="isodata"))
    multiplier = int(args.clients_per_cluster)
    q_hat, budget = scheduling_plan("isodata", multiplier, groups)
    profiled_server = json.loads(Path(profiles["server"]).read_text(encoding="utf-8"))["rows"]
    if int(profiled_server[args.dataset][f"M{multiplier}"]["q_hat"]) != q_hat:
        raise ValueError("server Profile slot count is incompatible with current ISODATA discovery")
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, args.seed)
    reports = json.loads(Path(profiles["client_reports"]).read_text(encoding="utf-8"))
    if reports.get("protocol") != "client-reported-opaque-compute-profile-v1":
        raise ValueError("invalid client compute report protocol")
    client_reports = reports["clients"][args.dataset]
    stage_catalog = reports["stage_catalog"]
    hdc_catalog = reports["hdc_catalog"]
    server_profiles = profiled_server
    physical_config = _physical_config(args)
    world = assign_physical_world(sorted(groups), args.seed, physical_config, dataset=args.dataset)
    all_stages = {cid: _client_stages(stage_catalog[client_reports[cid]]) for cid in groups}
    if args.compare_csfl_g:
        server_s = float(server_profiles[args.dataset][f"M{multiplier}"]["neural"]["mean_seconds"])
        return _compare_csfl_g(args, scheduler, world, all_stages, server_s)
    clocks = {"ours_no_d2d": [], "ours_d2d": [], "load_balance": [], "hdc": []}
    d2d_pairs: list[dict[str, object]] = []
    for round_index in range(1, args.rounds + 1):
        selected = scheduler.sample_round()
        stages = {client: all_stages[client] for client in selected}
        hdc = {client: (float(hdc_catalog[client_reports[client]]["cycles_per_sample"]), float(hdc_catalog[client_reports[client]]["output_bytes_per_sample"])) for client in selected}
        trace = _round_trace(args.dataset, args.seed, round_index, selected, stages, hdc, world, server_profiles, multiplier, q_hat)
        for policy in clocks:
            clocks[policy].append(float(trace[policy]["round_s"]))
        for plan in trace["ours_d2d"]["plans"]:
            d2d_pairs.append({"round": round_index, **plan})
    base = args.performance_root / args.dataset
    performance = {
        "ours_no_d2d": base / "isodata" / f"seed_{args.seed}.csv",
        "ours_d2d": base / "isodata" / f"seed_{args.seed}.csv",
        "load_balance": base / "load_balance" / f"seed_{args.seed}.csv",
        "hdc": base / "hdc" / f"seed_{args.seed}.csv",
    }
    partition = json.loads((source / "partition.json").read_text(encoding="utf-8"))
    sample_count = {str(row["client_id"]): len(row["sample_indices"]) for row in partition["clients"]}
    hdc_preprocessing = max(compute_seconds(float(hdc_catalog[client_reports[client]]["cycles_per_sample"]), sample_count[client], world.frequency_hz[client]) for client in groups)
    initial = {"ours_no_d2d": 0.0, "ours_d2d": 0.0, "load_balance": 0.0, "hdc": hdc_preprocessing}
    pair_path = args.output_root / "ours_d2d_pairings.csv"
    if pair_path.exists():
        raise FileExistsError(
            f"refusing to overwrite formal pairing output: {pair_path}; "
            "use a fresh --output-root for a new reproduction"
        )
    timed = write_four_policy_timed_curves(performance, clocks, args.output_root, rounds=args.rounds, eval_every=args.eval_every, initial_times=initial)
    pair_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("round", "owner_id", "helper_id", "cut", "owner_arrival_before_s", "owner_arrival_after_s", "forward_sync_before_s", "forward_sync_after_s", "activation_bytes", "suffix_state_bytes", "reverse_parameter_gradient_bytes", "reverse_buffer_bytes", "protocol_bytes", "distance_m")
    with pair_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(d2d_pairs)
    print(args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
