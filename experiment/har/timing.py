"""Recalibrate and replay the paper's CPU/wireless timing model for a HAR fold.

The command runs in its own process, as the submission modules bind their
MSL_OUT, MSL_PILOT and MSL_PROFILES paths at import time. The D2D clock never
uses training wall times. Only the segment costs may be shared across folds
of the same dataset, after verifying encoder layout and payload dimensions.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil
from types import SimpleNamespace


def require(test, detail):
    if not test:
        raise ValueError(detail)


def load(path):
    return json.loads(path.read_text())


def inputs(ctx):
    """Identify the exact preparation and measurements needed by this fold."""
    from experiment.submission.common import digest
    folder = ctx.source / ctx.dataset
    paths = [
        folder / name for name in (
            "dataset.pt", "partition.json", "formal_modality.csv", "fingerprint.csv",
            "discovery/assignments.csv"
        )
    ]
    paths.extend(sorted((folder / "encoders").glob("*.pt")))
    paths.extend([ctx.calibration, ctx.stages, ctx.reports, ctx.server])
    return {str(p.relative_to(ctx.root)): digest(p) for p in paths}


def verify_profile(ctx):
    from msl.d2d.profiles import valid_stage, validate_profile_compatibility
    manifest = load(ctx.manifest)
    require((manifest["dataset"], manifest["fold"]) == (ctx.dataset, ctx.fold), ctx.manifest)
    require(inputs(ctx) == manifest["sha256"], "timing inputs changed")
    require(valid_stage(ctx.stages, ctx.dataset), ctx.stages)
    compat = validate_profile_compatibility(ctx.source, ctx.dataset, ctx.stages)
    require(compat == manifest["architecture"], ctx.stages)


def benchmark(ctx, group_payloads=None):
    import torch
    from experiment.submission import calibrate, check_clock
    from experiment.submission.common import export_json, write_csv, groups
    from msl.d2d.measurements.client import profile_dataset
    from msl.d2d.measurements.provenance import runtime_metadata
    from msl.d2d.profiles import profile_id, valid_stage, validate_profile_compatibility
    from msl.datasets.pipeline import read_true_modality
    from msl.protocol import DATASETS

    ds = ctx.dataset
    if ctx.manifest.exists():
        verify_profile(ctx)
        print(ds, ctx.fold, "verified saved profile", flush=True)
        return
    calibrate.CPU = ctx.cpu
    torch.manual_seed(101)
    environment = runtime_metadata(device="cpu", benchmark_cpu_id=ctx.cpu, monitor_cpu_id=ctx.monitor)
    if ctx.stage_source:
        ref = ctx.stage_source / "profiles/measurements/client_stages.json"
        from experiment.submission.common import digest
        old = load(ctx.stage_source / "profiles/manifest.json")
        require(old["dataset"] == ds and old["sha256"][str(ref.relative_to(ctx.stage_source))] == digest(ref), ref)
        ctx.stages.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ref, ctx.stages)
    else:
        print(ds, ctx.fold, "measuring forward, backward and optimizer costs", flush=True)
        rows = profile_dataset(ds, ctx.source, ctx.cpu, ctx.monitor, repeats=8)
        export_json(ctx.stages, dict(protocol="safe-stage-forward-backward-v2", environment=environment,
                                     source_root=str(ctx.source), rows=rows))
    require(valid_stage(ctx.stages, ds), ctx.stages)
    architecture = validate_profile_compatibility(ctx.source, ds, ctx.stages)
    names = list(DATASETS[ds]["modalities"])
    if not ctx.stage_source:
        rows = [check_clock.measure((ds, mid, ctx.cpu)) for mid in range(len(names))]
        write_csv(ctx.root / "tables/intact_clock_check.csv", rows)

    # The execution scheduler receives opaque measured stage IDs only. True
    # membership is used offline for binding an encoder to its measured costs.
    measured = load(ctx.stages)["rows"]
    catalog, clients = {}, {}
    truth = read_true_modality(ctx.source / ds / "formal_modality.csv")
    for cid, (_, name) in truth.items():
        stages = [r for r in measured if r["modality"] == name]
        key = f"{ds}:{profile_id(stages)}"
        clients[cid] = key
        catalog[key] = [
            {k: v for k, v in r.items() if k not in (
                "dataset", "modality", "representative_client_id", "checkpoint_sha256", "dataset_sha256"
            )} for r in stages
        ]
    export_json(ctx.reports, dict(protocol="client-reported-opaque-compute-profile-v1",
                                  clients={ds: clients}, stage_catalog=catalog))
    assigned = groups(ds)
    require(set(assigned) == set(truth), "incomplete ISODATA assignments")
    slots = len(set(assigned.values()))
    print(ds, ctx.fold, "calibrating", Counter(assigned.values()), "on CPU", ctx.cpu, flush=True)
    calibration = calibrate.measure(ds)
    if group_payloads is not None:
        calibration["group_payloads"] = group_payloads(ctx, assigned)
    export_json(ctx.calibration, calibration)
    # The device-policy sweeps consume just the M1 server time. The complete
    # clock adds method-specific server times directly from calibration.
    neural = dict(mean_seconds=calibration["server"]["isodata"]["seconds"])
    export_json(ctx.server, dict(rows={ds: {"M1": dict(neural=neural, q_hat=slots)}}))
    export_json(ctx.manifest, dict(protocol="har-cpu-v1", dataset=ds, fold=ctx.fold, environment=environment,
                                  architecture=architecture, sha256=inputs(ctx), slots=slots,
                                  stage_source=str(ctx.stage_source or ctx.root)))
    verify_profile(ctx)
    print(ds, ctx.fold, "profile complete", flush=True)


def await_training(ctx, seed, methods):
    """Wait for atomic run stamps, then reject stale or incomplete trajectories."""
    import time
    from experiment.submission.common import digest

    discovery = digest(ctx.root / "discovery.json")
    deadline = time.monotonic() + ctx.wait
    for method in methods:
        stamp = ctx.root / f"runs/{method}/seed_{seed}.json"
        while not stamp.is_file() and time.monotonic() < deadline:
            time.sleep(3)
        run = load(stamp)
        fields = ("dataset", "fold", "seed", "method", "discovery_sha256")
        require(tuple(run[k] for k in fields) == (ctx.dataset, ctx.fold, seed, method, discovery), stamp)
        for p, expected in run["artifacts"].items():
            require(digest(ctx.root / p) == expected, p)


def schedule(ctx, seed):
    """Replay the M1 policy sweep and compare it with the core event clock."""
    from experiment.submission import sensitivity
    from experiment.submission.common import read_csv
    from msl.d2d.results import _compare_csfl_g
    from msl.protocol import ROUNDS, EVAL_EVERY
    from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler

    ds = ctx.dataset
    groups, world, stages = sensitivity.setup(ds, seed)
    slots = len(set(groups.values()))
    require(slots == load(ctx.manifest)["slots"], ds)
    server = load(ctx.calibration)["server"]["isodata"]["seconds"]
    directory = ctx.root / f"d2d_csfl_g/M1/{ds}/seed_{seed}"
    if not (directory / "comparison.json").is_file():
        sampler = FixedBudgetGroupRoundRobinScheduler(groups, slots, seed)
        args = SimpleNamespace(
            source_root=ctx.source, performance_root=ctx.root / "training/M1", output_root=directory,
            dataset=ds, seed=seed, profile_manifest=ctx.manifest, clients_per_cluster=1,
            rounds=ROUNDS, eval_every=EVAL_EVERY,
        )
        _compare_csfl_g(args, sampler, world, stages, server)
    sensitivity.run_one(ds, seed, 1, "default")
    folder = sensitivity.FOLDER / f"M1/{ds}/{seed}"
    require(load(folder / "default.json")["world_hash"] == world.digest(), folder)
    records = read_csv(folder / "default.csv")
    policies = (*sensitivity.POLICIES, "exhaustive", "slow_first")
    require(len(records) == len(policies) * ROUNDS, folder)
    core = {(r["policy"], int(r["round"])): r for r in read_csv(directory / "rounds.csv")}
    sampler = FixedBudgetGroupRoundRobinScheduler(groups, slots, seed)
    ids = {i: sampler.sample_round() for i in range(1, ROUNDS + 1)}
    for policy in policies:
        rows = [r for r in records if r["policy"] == policy]
        require([int(r["round"]) for r in rows] == list(ids), (folder, policy))
        for i, r in enumerate(rows, 1):
            plan = json.loads(r["chosen"])
            used = [cid for a, b, _ in plan for cid in (a, b)]
            require(len(used) == len(set(used)) == 2 * int(r["pairs"]), r)
            require(r["selected"].split() == ids[i] and set(used) <= set(ids[i]), r)
            require(all(world.has_d2d_edge(a, b) and 0 <= cut < len(stages[a]) - 1
                        for a, b, cut in plan), r)
            if policy in ("isodata", "csfl_g", "msl"):
                lookup = {"msl": "ours_d2d", "csfl_g": "csfl_g", "isodata": "ours_no_d2d"}
                other = core[lookup[policy], i]
                require(float(other["d2d_bytes"]) == float(r["d2d_bytes"]), r)
                require([(p["owner_id"], p["helper_id"], p["cut"]) for p in json.loads(other["plans"])]
                        == list(map(tuple, plan)), r)
        yield dict(dataset=ds, fold=ctx.fold, multiplier=1, seed=seed, scene="default",
                   policy=policy, participants=slots, rounds=ROUNDS, world_hash=world.digest(),
                   device_network_s=sum(float(r["modeled_s"]) - server for r in rows),
                   search_s=sum(float(r["search_cpu_s"]) for r in rows),
                   d2d_bytes=sum(int(float(r["d2d_bytes"])) for r in rows),
                   pairs=sum(int(r["pairs"]) for r in rows))


def replay(ctx):
    from experiment.har.protocol import METHODS, SEEDS
    from experiment.submission import rescale, timing
    from experiment.submission.common import read_csv, write_csv

    verify_profile(ctx)
    target = ctx.root / "tables/paired_results.csv"
    require(not target.exists(), f"{target} already complete, use --summary-root for rechecks")
    measurements = Path(load(ctx.manifest)["stage_source"]) / "tables/intact_clock_check.csv"
    factors = {(r["dataset"], r["modality"]): float(r["measured_cycles"]) / float(r["simulated_cycles"])
               for r in read_csv(measurements)}
    outcomes, policies, alternatives = [], [], []
    for seed in SEEDS:
        await_training(ctx, seed, ["isodata"])
        policies.extend(schedule(ctx, seed))
        await_training(ctx, seed, METHODS)
        for row in timing.run(ctx.dataset, seed):
            outcomes.append(dict(fold=ctx.fold, **row))
        for row in rescale.rescale(ctx.dataset, seed, factors):
            alternatives.append(dict(fold=ctx.fold, **row))
        print("replayed", ctx.dataset, ctx.fold, seed, flush=True)
    write_csv(ctx.root / "tables/schedule_runs.csv", policies)
    write_csv(ctx.root / "tables/calibration_sensitivity.csv", alternatives)
    write_csv(target, outcomes)


def close(x, y, info):
    require(math.isfinite(float(x)) and math.isclose(float(x), float(y), rel_tol=1e-11, abs_tol=1e-7),
            (info, x, y))


def check_trace(row, folder, read, truth, groups, deadline):
    """Recompute durations and threshold crossings from the 200 recorded steps."""
    from experiment.har.metrics import TRACE, METRICS

    dataset, method, seed = row["dataset"], row["method"], row["seed"]
    trace = TRACE.get(method, method)
    model = folder / f"training/M1/{dataset}/{trace}/seed_{seed}.csv"
    raw = read(model)
    directory = folder / f"timing/{dataset}/{seed}"
    points = read(directory / f"{method}_curve.csv")
    events = read(directory / f"{method}.csv")
    require([int(r["round"]) for r in points] == list(range(0, 201, 10)), directory)
    require([int(r["round"]) for r in events] == list(range(1, 201)), directory)
    for r, p in zip(raw, points, strict=True):
        require(all(r[k] == p[k] for k in ("round", *METRICS)), model)
    for k in METRICS:
        close(row[k], 100 * float(raw[-1][k]), model)
    seconds = float(row["init_s"])
    close(seconds, sum(float(row[k]) for k in ("pretrain_s", "fingerprint_s", "discovery_s", "init_network_s")), row)
    up, down, peer = int(row["init_up"]), int(row["init_down"]), 0
    close(seconds, points[0]["cumulative_s"], model)
    close((up + down) / 1e6, points[0]["payload_MB"], model)
    coverage, selected = 0, []
    budget = len(set(groups.values()))
    modalities = set(truth.values())
    for i, event in enumerate(events, 1):
        ids = event["selected"].split()
        selected.append(ids)
        require(len(ids) == len(set(ids)) == budget and set(ids) <= truth.keys(), event)
        if trace in ("isodata", "mu_splitfed"):
            require(len({groups[cid] for cid in ids}) == budget, event)
        full = int({truth[cid] for cid in ids} == modalities)
        require(full == int(event["coverage"]), event)
        coverage += full
        parts = ("select_s", "search_s", "coordinate_s", "device_network_s", "server_s", "sync_s")
        values = [float(event[k]) for k in parts]
        require(min(values) >= 0 and values[3] > 0, event)
        close(sum(values), event["round_s"], event)
        seconds += sum(values)
        close(seconds, event["cumulative_s"], event)
        up += float(event["up_bytes"])
        down += float(event["down_bytes"])
        peer += float(event["d2d_bytes"])
        close(up + down + peer, event["cumulative_bytes"], event)
        if i % 10 == 0:
            close(seconds, points[i // 10]["cumulative_s"], event)
            close((up + down + peer) / 1e6, points[i // 10]["payload_MB"], event)
    for key, value in (("cold_s", seconds), ("warm_s", seconds - float(row["init_s"])),
                       ("coverage_pct", coverage / 2), ("up_MB", up / 1e6), ("down_MB", down / 1e6),
                       ("d2d_MB", peer / 1e6), ("payload_MB", (up + down + peer) / 1e6)):
        close(row[key], value, key)
    for threshold in (75, 80, 85):
        first = next((r for r in points if float(r["accuracy"]) >= threshold / 100), None)
        for field, raw_field in (("s", "cumulative_s"), ("round", "round"), ("MB", "payload_MB")):
            key = f"hit{threshold}_{field}"
            if first is None:
                require(not row[key], key)
            else:
                close(row[key], first[raw_field], key)
    for percentage in (50, 100):
        last = next((r for r in reversed(points) if float(r["cumulative_s"]) <= deadline * (percentage / 100)), None)
        for field in ("accuracy", "macro_f1", "round"):
            key = f"budget{percentage}_{field}"
            if last is None:
                require(not row[key], key)
            else:
                close(row[key], float(last[field]) * (1 if field == "round" else 100), key)
    return selected


def average(rows, base):
    """Report a mean time to target only when every run reaches it."""
    from statistics import mean

    fields = ("init_s", "cold_s", "warm_s", "alternative_s", "coverage_pct", "payload_MB", "d2d_MB",
              "accuracy", "macro_f1", "weighted_f1", "budget100_accuracy", "budget100_macro_f1")
    stats = {k: mean(float(r[k]) for r in rows) if all(r[k] for r in rows) else None for k in fields}
    reference = mean(float(r["cold_s"]) for r in base)
    stats.update(runs=len(rows), saving_vs_local_pct=100 * (1 - stats["cold_s"] / reference))
    for threshold in (75, 80, 85):
        key = f"hit{threshold}_s"
        values = [float(r[key]) for r in rows if r[key]]
        stats[f"hit{threshold}_count"] = len(values)
        stats[key] = mean(values) if len(values) == len(rows) else None
    return stats


def check_sweep(folder, ds, seed, world, sweep, selected):
    """Validate pairing totals against the independent event log and planner trace."""
    from hashlib import sha256
    from experiment.har.metrics import read

    core = folder / f"d2d_csfl_g/M1/{ds}/seed_{seed}"
    search = folder / f"sensitivity/M1/{ds}/{seed}"
    meta, info = load(core / "comparison.json"), load(search / "default.json")
    require(meta["world_sha256"] == info["world_hash"] == world, core)
    require(meta["physical_config"] == info["physical"], core)
    for key, path in (("performance_sha256", f"training/M1/{ds}/isodata/seed_{seed}.csv"),
                      ("profile_sha256", "profiles/manifest.json")):
        require(meta[key] == sha256((folder / path).read_bytes()).hexdigest(), path)
    names = load(folder / "protocol.json")["modalities"]
    manifest = load(folder / "profiles/manifest.json")
    stages = folder / "profiles/measurements/client_stages.json"
    require(manifest["sha256"][str(stages.relative_to(folder))] == sha256(stages.read_bytes()).hexdigest(), stages)
    rows = load(stages)["rows"]
    require({r["modality"] for r in rows} == set(names) and all(r["dataset"] == ds for r in rows), stages)
    expected = []
    for name in names:
        ids = sorted(r["stage_id"] for r in rows if r["modality"] == name)
        require(ids == list(range(len(ids))) and len(ids) > 1, stages)
        expected.extend((name, cut) for cut in ids[:-1])
    require(sorted((r["modality"], r["cut"]) for r in meta["cpu_checked_cuts"]) == sorted(expected), core)
    calibration = folder / f"calibration/{ds}.json"
    require(manifest["sha256"][str(calibration.relative_to(folder))] ==
            sha256(calibration.read_bytes()).hexdigest(), calibration)
    server = load(calibration)["server"]["isodata"]["seconds"]
    records, decisions = read(core / "rounds.csv"), read(search / "default.csv")
    events = {(r["policy"], int(r["round"])): r for r in records}
    require(len(events) == len(records) == 600 and len(decisions) == 1400, core)
    mapping = {"msl": "ours_d2d", "csfl_g": "csfl_g", "isodata": "ours_no_d2d"}
    for method, stats in sweep.items():
        plan = [r for r in decisions if r["policy"] == method]
        require([int(r["round"]) for r in plan] == list(range(1, 201)), search)
        require([r["selected"].split() for r in plan] == selected, search)
        close(sum(float(r["modeled_s"]) - server for r in plan), stats["device_network_s"], stats)
        for key, field in (("search_s", "search_cpu_s"), ("pairs", "pairs"), ("d2d_bytes", "d2d_bytes")):
            close(sum(float(r[field]) for r in plan), stats[key], stats)
        if method not in mapping:
            continue
        for i, r in enumerate(plan, 1):
            event = events[mapping[method], i]
            require(json.loads(event["selected"]) == selected[i - 1], event)
            close(event["d2d_bytes"], r["d2d_bytes"], event)
            close(event["round_s"], r["modeled_s"], event)
            close(event["server_s"], server, event)
            trace = [[p["owner_id"], p["helper_id"], p["cut"]] for p in json.loads(event["plans"])]
            require(trace == json.loads(r["chosen"]) and len(trace) == int(r["pairs"]), event)


def summarize(root, *, fold_counts=None):
    """Verify the archived experiment tables without raw sensor data or Torch."""
    from experiment.har.metrics import FOLDS, TRACE, SEEDS, read, write

    runs, folds, summary, schedules, sensitivity = [], [], [], [], []
    methods = (*TRACE, "isodata")
    for ds, count in (FOLDS if fold_counts is None else fold_counts).items():
        worlds = {}
        index = {}
        for i in range(count):
            folder = root / ds / f"fold_{i}"
            split = folder / "preparation" / ds
            truth = {r["client_id"]: r["true_modality_name"] for r in read(split / "formal_modality.csv")}
            groups = {r["client_id"]: r["pred_cluster"] for r in read(split / "discovery/assignments.csv")
                      if r["method"] == "isodata"}
            require(groups.keys() == truth.keys() and truth, folder)
            paired = read(folder / "tables/paired_results.csv")
            policies = read(folder / "tables/schedule_runs.csv")
            alternative = read(folder / "tables/calibration_sensitivity.csv")
            alt = {(int(r["seed"]), r["method"]): r for r in alternative}
            require(len(paired) == len(methods) * len(SEEDS), folder)
            require(len(policies) == 7 * len(SEEDS), folder)
            require(len(alt) == len(alternative) == len(paired), folder)
            for seed in SEEDS:
                sub = [r for r in paired if int(r["seed"]) == seed]
                require({r["method"] for r in sub} == set(methods), folder)
                deadline = float(next(r["cold_s"] for r in sub if r["method"] == "isodata"))
                selected = {}
                for r in sub:
                    require((r["dataset"], int(r["fold"])) == (ds, i), r)
                    other = alt[seed, r["method"]]
                    require((other["dataset"], int(other["fold"])) == (ds, i), other)
                    close(other["original_s"], r["cold_s"], other)
                    require(0 < float(other["alternative_s"]) < math.inf, other)
                    if r["method"] in ("cool_inspired", "fedavg_lf"):
                        close(other["alternative_s"], r["cold_s"], other)
                    r["alternative_s"] = other["alternative_s"]
                    require(worlds.setdefault(seed, r["world_hash"]) == r["world_hash"], r)
                    index[i, seed, r["method"]] = r
                    selected[r["method"]] = check_trace(r, folder, read, truth, groups, deadline)
                require(selected["msl"] == selected["isodata"] == selected["mu_splitfed"] == selected["csfl_g"], folder)
                require(selected["random"] == selected["fedavg_lf"], folder)
                sweep = {r["policy"]: r for r in policies if int(r["seed"]) == seed}
                require(set(sweep) == {"msl", "isodata", "csfl_g", "csfl_r", "slow_first", "fixed_cut", "exhaustive"}, folder)
                check_sweep(folder, ds, seed, worlds[seed], sweep, selected["msl"])
                for method, r in sweep.items():
                    require((r["dataset"], int(r["fold"]), r["world_hash"]) == (ds, i, worlds[seed]), r)
                    require(int(r["rounds"]) == 200 and int(r["participants"]) == len(set(groups.values())), r)
                    if method in ("msl", "isodata", "csfl_g"):
                        close(index[i, seed, method]["d2d_MB"], float(r["d2d_bytes"]) / 1e6, r)
                costs = {k: float(r["device_network_s"]) for k, r in sweep.items()}
                require(costs["exhaustive"] <= min(costs.values()) + 1e-8 and
                        costs["msl"] <= costs["isodata"] + 1e-8, costs)
            schedules.extend(policies)
            sensitivity.extend(alternative)
            runs.extend(paired)
            for method in methods:
                rows = [index[i, s, method] for s in SEEDS]
                base = [index[i, s, "isodata"] for s in SEEDS]
                folds.append(dict(dataset=ds, fold=i, method=method, **average(rows, base)))
        require(len(set(worlds.values())) == len(SEEDS), worlds)
        for method in methods:
            rows = [index[i, s, method] for i in range(count) for s in SEEDS]
            base = [index[i, s, "isodata"] for i in range(count) for s in SEEDS]
            summary.append(dict(dataset=ds, method=method, **average(rows, base)))
    for name, rows in (("timing_runs", runs), ("timing_folds", folds), ("timing_summary", summary),
                       ("schedule_runs", schedules), ("calibration_sensitivity", sensitivity)):
        write(root / f"tables/{name}.csv", rows)
        print(name, len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="One fold containing preparation/ and training/")
    source.add_argument("--summary-root", type=Path, help="Verify and summarize a complete two-dataset run")
    parser.add_argument("--dataset", choices=("dsads", "kuhar"))
    parser.add_argument("--fold", type=int)
    parser.add_argument("--phase", choices=("all", "profile", "replay"), default="all")
    parser.add_argument("--stage-source", type=Path, help="Previous fold with matching CPU stage costs")
    parser.add_argument("--wait", type=int, default=0, help="Seconds to wait for training stamps per seed")
    parser.add_argument("--cpu", type=int, default=8)
    parser.add_argument("--monitor", type=int, default=9)
    ctx = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to retain all replay checks")
    if ctx.summary_root is not None:
        return summarize(ctx.summary_root)
    if ctx.dataset is None or ctx.fold is None:
        parser.error("--root requires --dataset and --fold")
    run_fold(ctx)


def run_fold(ctx, *, group_payloads=None):
    """Run a registered panel in a fresh CPU process with isolated paths."""
    ctx.source = ctx.root / "preparation"
    ctx.profiles = ctx.root / "profiles"
    ctx.stages = ctx.profiles / "measurements/client_stages.json"
    ctx.server = ctx.profiles / "measurements/server.json"
    ctx.reports = ctx.profiles / "simulation/client_compute_reports.json"
    ctx.manifest = ctx.profiles / "manifest.json"
    ctx.calibration = ctx.root / "calibration" / f"{ctx.dataset}.json"
    os.environ.update(MSL_OUT=str(ctx.root), MSL_PILOT=str(ctx.root), MSL_PROFILES=str(ctx.profiles),
                      CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    from experiment.har.discover import require_panel, verify_discovery
    from experiment.submission.common import ROOT, SOURCE, PROFILES
    from msl.d2d.measurements.environment import configure_single_thread, pin_current_process

    require((ROOT, SOURCE, PROFILES) == (ctx.root, ctx.source, ctx.profiles), "use a fresh CLI process per fold")
    configure_single_thread()
    pin_current_process(ctx.cpu)
    require_panel(ctx.root, ctx.dataset, ctx.fold)
    verify_discovery(ctx.root, ctx.dataset)
    if ctx.phase != "replay":
        benchmark(ctx, group_payloads)
    if ctx.phase != "profile":
        replay(ctx)


if __name__ == "__main__":
    main()
