"""Replay candidate MSL optimizations against the frozen submission-v1 inputs.

Run from the repository root with python -m experiment.optimized.
Only the three new curves are trained from scratch. Reuse the exact startup,
selection, synchronization and radio conditions of the corresponding control.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path
from statistics import mean, stdev

from experiment.submission.common import (DATA, METHODS, PROFILES, ROOT, SOURCE, curve, digest,
                                          export_json, read_csv, write_csv)
from experiment.submission.sensitivity import FOLDER, setup
from experiment.submission.timing import flow
from msl.d2d.clock import DEFAULT_TRAFFIC_WEIGHT, plan_scheduled_help, _backward_schedule
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import DATASETS, NUM_CLASSES, OPTIMIZED_METHODS, ROUNDS, SEEDS
from msl.split_learning.runner import fast_schedule, MU_SERVER_UPDATES, FAST_WARMUP

WEIGHTS = (0.0, 0.01, DEFAULT_TRAFFIC_WEIGHT, 0.04)
FIELDS = ("accuracy", "macro_f1", "weighted_f1", "accuracy_last5", "cold_s", "warm_s",
          "payload_MB", "d2d_MB", "hit75_s", "hit80_s", "hit85_s", "stable80_s", "hit80_MB")


def solve(selected, stages, world, index, weight):
    counts = dict.fromkeys(selected, DATASETS[world.dataset]["batch_size"])
    start = time.process_time()
    forward, _, plans, _ = plan_scheduled_help(selected, stages, counts, world, index,
                                               traffic_weight=weight)
    elapsed = time.process_time() - start
    backward, rev = _backward_schedule(selected, stages, counts, world, index, plans)
    payload = rev + sum(p.activation_bytes + p.suffix_state_bytes for p in plans)
    chosen = [(p.owner_id, p.helper_id, p.cut) for p in plans]
    return dict(round=index, selected=" ".join(selected), weight=weight, search_s=elapsed,
                device_network_s=forward + backward, d2d_bytes=payload,
                pairs=len(plans), chosen=json.dumps(chosen))


def sweep(dest, dataset, seed, multiplier):
    _, world, stages = setup(dataset, seed)
    source = FOLDER / f"M{multiplier}" / dataset / str(seed)
    meta = json.loads((source / "default.json").read_text())
    if world.digest() != meta["world_hash"]:
        raise ValueError("physical world mismatch")
    events = read_csv(source / "default.csv")
    base = [e for e in events if e["policy"] == "isodata"]
    original = [e for e in events if e["policy"] == "msl"]
    profile = json.loads((PROFILES / "measurements/server.json").read_text())
    server = profile["rows"][dataset][f"M{multiplier}"]["neural"]["mean_seconds"]
    records = []
    for index, (local, old) in enumerate(zip(base, original, strict=True), 1):
        assert index == int(local["round"]) == int(old["round"])
        assert local["selected"] == old["selected"]
        for weight in WEIGHTS:
            row = solve(local["selected"].split(), stages, world, index, weight)
            modeled = row["device_network_s"] + server
            assert modeled <= float(local["modeled_s"]) + 1e-9
            if weight == 0:
                assert math.isclose(modeled, float(old["modeled_s"]), abs_tol=1e-10)
                assert row["d2d_bytes"] == float(old["d2d_bytes"])
                assert json.loads(row["chosen"]) == json.loads(old["chosen"])
            records.append(row)
    if len(records) != ROUNDS * len(WEIGHTS):
        raise ValueError("incomplete timing inputs")
    write_csv(dest / "sweep" / f"M{multiplier}" / dataset / f"{seed}.csv", records)
    standalone = sum(float(e["modeled_s"]) - server for e in base)
    for weight in WEIGHTS:
        rows = [r for r in records if r["weight"] == weight]
        yield dict(dataset=dataset, seed=seed, multiplier=multiplier, weight=weight,
                   standalone_s=standalone, device_network_s=sum(r["device_network_s"] for r in rows),
                   search_s=sum(r["search_s"] for r in rows), pairs=sum(r["pairs"] for r in rows),
                   d2d_MB=sum(r["d2d_bytes"] for r in rows) / 1e6)


def prototype_cost(dataset, world, stages, priming, profile, assignments):
    """Charge a separate reference pass, local reduction, upload and server initialization."""
    refs = {min(cid for cid in assignments if assignments[cid] == g) for g in set(assignments.values())}
    counts = {c["client_id"]: len(c["sample_indices"]) for c in
              json.loads((SOURCE / dataset / "partition.json").read_text())["clients"]}
    assert priming["local_samples"] == {cid: counts[cid] for cid in refs}
    assert priming["upload_bytes"] == dict.fromkeys(refs, NUM_CLASSES[dataset] * 128 * 4)
    # Upper proxy for the class reduction from the full centroid-distance calibration.
    reduction = max(p["centroids"]["cycles"] for p in profile["clients"].values())
    local = max((counts[cid] * sum(s.forward_cycles for s in stages[cid]) + reduction)
                / world.frequency_hz[cid] for cid in refs)
    upload = max(flow(world, 1, priming["upload_bytes"], "uplink").values())
    server = priming["server_updates"] * profile["server"]["isodata"]["seconds"]
    return local + upload + server, sum(priming["upload_bytes"].values())


def signature_delta(dest, dataset, world, assignments, old):
    """Replace latent-forward, centroid, discovery and mask-upload costs only."""
    calibration = json.loads((dest / "calibration" / f"{dataset}.json").read_text())
    if calibration["assignments"] != assignments:
        raise ValueError("only identical partitions may share training curves")
    clients = calibration["clients"]
    k = NUM_CLASSES[dataset]
    original = dict.fromkeys(assignments, math.ceil(k / 8) + 4 * k * (k - 1) // 2)
    # Counts already give the label support, so no separate mask upload.
    signatures = {cid: item["nbytes"] for cid, item in clients.items()}
    radio = (max(flow(world, 1, signatures, "uplink").values())
             - max(flow(world, 1, original, "uplink").values()))
    local = max(row["cycles"] / world.frequency_hz[cid] for cid, row in clients.items())
    delta = local + calibration["discovery"]["seconds"] + radio - float(old["fingerprint_s"]) - float(old["discovery_s"])
    return delta, sum(signatures.values()) - sum(original.values())


def hits(history):
    out = {}
    for name, threshold in (("hit75", 0.75), ("hit80", 0.80), ("hit85", 0.85), ("stable80", 0.80)):
        point = next((p for i, p in enumerate(history) if float(p["accuracy"]) >= threshold and
                      (name != "stable80" or all(float(q["accuracy"]) >= threshold for q in history[i:]))), None)
        for key, src in (("round", "round"), ("s", "cumulative_s"), ("MB", "payload_MB")):
            out[f"{name}_{key}"] = float(point[src]) if point else None
    return out


def replay(dest, dataset, seed, method, old, decisions):
    path = dest / "training/M1" / dataset / method / f"seed_{seed}.csv"
    metrics = validate_formal_csv(path)
    audit = json.loads(path.with_suffix(".json").read_text())
    assignments, world, stages = setup(dataset, seed)
    assert audit["seed"] == seed and audit["method"] == method and audit["dataset"] == dataset
    assert old["world_hash"] == world.digest()
    profile = json.loads((ROOT / "calibration" / f"{dataset}.json").read_text())
    if method == "msl_robust":
        # Equal canonical membership must induce identical training under the same seed.
        assert metrics == validate_formal_csv(path.parents[1] / "msl_fast" / path.name)
    if method != "msl_proto":
        mu = validate_formal_csv(curve(dataset, "mu_splitfed", seed))
        assert [p for p in metrics if int(p["round"]) <= FAST_WARMUP] == [
            p for p in mu if int(p["round"]) <= FAST_WARMUP]
        extra_s, extra_bytes = (signature_delta(dest, dataset, world, assignments, old)
                                if method == "msl_robust" else (0, 0))
    else:
        extra_s, extra_bytes = prototype_cost(dataset, world, stages, audit["priming"], profile, assignments)
    control = read_csv(ROOT / "timing" / dataset / str(seed) / "isodata.csv")
    times = [float(old["init_s"]) + extra_s]
    payloads = [float(old["init_up"]) + float(old["init_down"]) + extra_bytes]
    records = []
    updates = audit.get("priming", {}).get("server_updates", 0)
    for index, (base, decision, event) in enumerate(zip(control, decisions, audit["rounds"], strict=True), 1):
        assert int(base["round"]) == int(decision["round"]) == event["round"] == index
        assert base["selected"] == decision["selected"]
        assert event["selected"] == base["selected"].split() == event["client_updates"]
        tau = fast_schedule(index)[0] if method != "msl_proto" else 1
        assert event["server_updates"] == tau and not event["skipped_no_common_labels"]
        updates += tau
        cost = profile["server"]["mu_splitfed" if tau == MU_SERVER_UPDATES else "isodata"]["seconds"]
        elapsed = (cost + float(decision["device_network_s"]) + float(decision["search_s"])
                   + sum(float(base[k]) for k in ("select_s", "coordinate_s", "sync_s")))
        times.append(times[-1] + elapsed)
        payloads.append(payloads[-1] + float(base["up_bytes"]) + float(base["down_bytes"])
                        + float(decision["d2d_bytes"]))
        records.append({**base, **decision, "server_s": cost, "server_updates": tau,
                        "round_s": elapsed, "cumulative_s": times[-1], "cumulative_bytes": payloads[-1]})
    assert updates == ROUNDS + FAST_WARMUP * (MU_SERVER_UPDATES - 1)
    history = [dict(**p, cumulative_s=times[int(p["round"])], payload_MB=payloads[int(p["round"])] / 1e6)
               for p in metrics]
    folder = dest / "timing" / dataset / str(seed)
    write_csv(folder / f"{method}.csv", records)
    write_csv(folder / f"{method}_curve.csv", history)
    return dict(dataset=dataset, seed=seed, method=method, world_hash=world.digest(), init_s=times[0],
                cold_s=times[-1], warm_s=times[-1] - times[0], payload_MB=payloads[-1] / 1e6,
                d2d_MB=sum(float(r["d2d_bytes"]) for r in records) / 1e6,
                accuracy_last5=100 * mean(float(p["accuracy"]) for p in metrics[-5:]),
                **{k: 100 * float(metrics[-1][k]) for k in ("accuracy", "macro_f1", "weighted_f1")},
                **hits(history))


def compare(dest):
    old = {(r["dataset"], int(r["seed"]), r["method"]): r for r in read_csv(ROOT / "tables/paired_results.csv")}
    records = []
    for ds, seed in itertools.product(DATA, SEEDS):
        decisions = [r for r in read_csv(dest / "sweep/M1" / ds / f"{seed}.csv")
                     if float(r["weight"]) == DEFAULT_TRAFFIC_WEIGHT]
        for method in (*METHODS, "isodata"):
            row = old[ds, seed, method]
            history = read_csv(ROOT / "timing" / ds / str(seed) / f"{method}_curve.csv")
            records.append(dict(dataset=ds, seed=seed, method=method, world_hash=row["world_hash"],
                                **{k: float(row[k]) for k in (*FIELDS[:8], "init_s")}, **hits(history)))
        for method in OPTIMIZED_METHODS:
            records.append(replay(dest, ds, seed, method, old[ds, seed, "isodata"], decisions))
    write_csv(dest / "paired.csv", records)
    summary = []
    for ds, method in itertools.product(DATA, (*METHODS, "isodata", *OPTIMIZED_METHODS)):
        group = [r for r in records if r["dataset"] == ds and r["method"] == method]
        row = dict(dataset=ds, method=method, seeds=len(group))
        for key in FIELDS:
            values = [r[key] for r in group if r[key] is not None]
            row[key + "_n"] = len(values)
            row[key] = mean(values) if len(values) == len(group) else None
            row[key + "_sd"] = stdev(values) if len(values) == len(group) else None
        summary.append(row)
    write_csv(dest / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/optimized-v1"))
    parser.add_argument("--stage", choices=["sweep", "calibrate", "compare", "all"], default="all")
    args = parser.parse_args()
    dest = args.output_root
    if args.stage in ("sweep", "all"):
        results = []
        for m, ds, seed in itertools.product((1, 2), DATA, SEEDS):
            results.extend(sweep(dest, ds, seed, m))
            print("replayed", m, ds, seed, flush=True)
        write_csv(dest / "sweep.csv", results)
    if args.stage in ("calibrate", "all"):
        from experiment.robust_timing import calibrate
        calibrate(dest)
    if args.stage in ("compare", "all"):
        compare(dest)
        from experiment.optimized_checks import check_wins
        check_wins(dest)
        files = [ROOT / "tables/paired_results.csv", ROOT / "tables/calibration_sensitivity.csv",
                 ROOT / "tables/intact_clock_check.csv", PROFILES / "manifest.json", dest / "sweep.csv"]
        for ds in DATA:
            files.extend([SOURCE / ds / "discovery/assignments.csv", ROOT / "calibration" / f"{ds}.json",
                          dest / "calibration" / f"{ds}.json"])
        files.extend(sorted((dest / "training/M1").glob("*/*/seed_*.*")))
        export_json(dest / "inputs.json", {str(p): digest(p) for p in files})


if __name__ == "__main__":
    main()
