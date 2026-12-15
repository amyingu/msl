"""Paired clock replay for prototype variants using the existing robust groups."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import mean

import torch
from threadpoolctl import threadpool_limits

from experiment.optimized import hits
from experiment.prototype_comparison import check_audit
from experiment.submission.calibrate import CPU, bench
from experiment.submission.common import DATA, METHODS, ROOT, SOURCE, groups, read_csv, write_csv, export_json
from experiment.submission.sensitivity import setup
from experiment.submission.timing import flow
from msl.datasets.pipeline import reconstruct_clients
from msl.evaluation.csv import validate_formal_csv
from msl.models.encoders import LATENT_DIM
from msl.models.server import Stage3Server
from msl.protocol import DATASETS, PROTOTYPE_TRIALS, SEEDS, TRAIN_DEFAULTS
from msl.split_learning.common import ClientState
from msl.split_learning.prototypes import class_table, fit_means, ridge_head, stratified_subset
from msl.split_learning.runner import MU_SERVER_UPDATES, FAST_WARMUP, fast_schedule, multi_update_rounds


def measure(dataset):
    """Measure only new work. Encoder forwards are charged separately from the frozen stage catalog."""
    spec = DATASETS[dataset]
    classes = spec["num_classes"]
    payload = torch.load(SOURCE / dataset / "dataset.pt", weights_only=False, map_location="cpu", mmap=True)
    partition = json.loads((SOURCE / dataset / "partition.json").read_text())
    clients = reconstruct_clients(partition, payload)
    mapping = groups(dataset)
    refs = [min(c for c in mapping if mapping[c] == gid) for gid in sorted(set(mapping.values()))]
    result = {}
    torch.manual_seed(42)
    for method in PROTOTYPE_TRIALS:
        multi = method != "msl_proto_split"
        steps = (FAST_WARMUP - multi_update_rounds(method)) * (MU_SERVER_UPDATES - 1)
        rows = {}
        for raw in clients:
            cid = raw["client_id"]
            if not multi and cid not in refs:
                continue
            local = ClientState(cid, raw["samples"], raw["labels"], torch.nn.Identity())
            sample = stratified_subset(local, 42) if multi else local
            # The count is independent of the sampled window IDs in the balanced main splits.
            z = torch.randn(len(sample.labels), LATENT_DIM)
            def reduce_local():
                labels = stratified_subset(local, 42).labels if multi else local.labels
                return class_table(z, labels, classes)
            rows[cid] = dict(samples=len(z), upload_bytes=classes * LATENT_DIM * z.element_size(),
                             **bench(reduce_local, 5, local=True))
        slots = len(refs)
        shape = (classes, slots, len(rows) // slots) if multi else (classes, slots)
        tokens = torch.randn(*shape, LATENT_DIM)
        present = torch.ones(shape, dtype=torch.bool)
        model = Stage3Server(classes, spec["dropout"], num_slots=slots)
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        def prime():
            model.load_state_dict(initial)
            if method == "msl_proto_ridge":
                return ridge_head(model, tokens, present, spec["batch_size"], torch.Generator().manual_seed(42))
            opt = torch.optim.AdamW(model.parameters(), lr=2 * spec["server_lr"],
                                    weight_decay=TRAIN_DEFAULTS["weight_decay"])
            fit_means(model, opt, tokens, present, spec["batch_size"], steps, TRAIN_DEFAULTS["max_grad_norm"],
                      rng=torch.Generator().manual_seed(42) if multi else None)
        result[method] = dict(clients=rows, server=bench(prime, 5), steps=steps)
    return result


def replay(root, reference, ds, seed, method, costs):
    path = root / "training/M1" / ds / method / f"seed_{seed}.csv"
    metrics = validate_formal_csv(path)
    selected, steps = check_audit(path.with_suffix(".json"), ds, method, seed)
    audit = json.loads(path.with_suffix(".json").read_text())
    init = audit["priming"]
    peers = costs["clients"]
    if (steps != costs["steps"] or init["local_samples"] != {c: a["samples"] for c, a in peers.items()}
            or init["upload_bytes"] != {c: a["upload_bytes"] for c, a in peers.items()}):
        raise ValueError(f"prototype sample count or byte mismatch: {path}")
    group_map, world, stages = setup(ds, seed)
    calibration = json.loads((reference / "calibration" / f"{ds}.json").read_text())
    if group_map != calibration["assignments"] or len(set(group_map.values())) != audit["budget"]:
        raise ValueError("incompatible reference groups")
    server = json.loads((ROOT / "calibration" / f"{ds}.json").read_text())["server"]
    base = reference / "timing" / ds / str(seed)
    start = read_csv(base / "msl_robust_curve.csv")[0]
    control = read_csv(base / "msl_robust.csv")
    local_s = max((sum(s.forward_cycles for s in stages[cid]) * row["samples"] + row["cycles"])
                  / world.frequency_hz[cid] for cid, row in peers.items())
    up_s = max(flow(world, 1, init["upload_bytes"], "uplink").values())
    prime_s = local_s + up_s + costs["server"]["seconds"]
    extra = sum(init["upload_bytes"].values())
    times = [float(start["cumulative_s"]) + prime_s]
    payload = [float(start["payload_MB"]) + extra / 1e6]
    records = []
    for i, (old, ids, event) in enumerate(zip(control, selected, audit["rounds"], strict=True), 1):
        tau = fast_schedule(i, method)[0]
        if old["selected"].split() != ids or int(old["round"]) != i or event["server_updates"] != tau:
            raise ValueError(f"round or schedule mismatch: {path}, {i}")
        seconds = server["mu_splitfed" if tau == MU_SERVER_UPDATES else "isodata"]["seconds"]
        elapsed = float(old["round_s"]) - float(old["server_s"]) + seconds
        times.append(times[-1] + elapsed)
        payload.append((float(old["cumulative_bytes"]) + extra) / 1e6)
        records.append(dict(round=i, selected=old["selected"], server_updates=tau, server_s=seconds,
                            round_s=elapsed, cumulative_s=times[-1], payload_MB=payload[-1]))
    history = [dict(**p, cumulative_s=times[int(p["round"])], payload_MB=payload[int(p["round"])])
               for p in metrics]
    folder = root / "timing" / ds / str(seed)
    write_csv(folder / f"{method}.csv", records)
    write_csv(folder / f"{method}_curve.csv", history)
    return dict(dataset=ds, seed=seed, method=method, clients=len(peers), extra_bytes=extra,
                local_s=local_s, upload_s=up_s, priming_s=prime_s, init_s=times[0],
                cold_s=times[-1], payload_MB=payload[-1], **hits(history))


def targets(history):
    """Check whether a time advantage depends on evaluating immediately after initialization."""
    result = {}
    for threshold in (80, 85):
        for skip in (0, 1):
            valid = history[skip:]
            reached = [float(row["accuracy"]) * 100 >= threshold for row in valid]
            for sustained in (False, True):
                key = ("stable" if sustained else "first") + str(threshold)
                key += "_from10_s" if skip else "_from0_s"
                result[key] = next((float(row["cumulative_s"]) for i, row in enumerate(valid)
                                    if reached[i] and (not sustained or all(reached[i:]))), None)
    return result


def check_targets(root, reference):
    rows = []
    for ds in DATA:
        for seed in SEEDS:
            times = {}
            for method in (*METHODS, "msl_proto", "msl_robust", *PROTOTYPE_TRIALS):
                folder = root if method in PROTOTYPE_TRIALS else reference if method in ("msl_proto", "msl_robust") else ROOT
                history = read_csv(folder / "timing" / ds / str(seed) / f"{method}_curve.csv")
                if int(history[0]["round"]) != 0 or int(history[1]["round"]) != 10:
                    raise ValueError("unexpected evaluation schedule")
                times[method] = targets(history)
            for candidate in PROTOTYPE_TRIALS:
                for metric, value in times[candidate].items():
                    baseline = [(times[m][metric], m) for m in METHODS if m != "msl" and times[m][metric] is not None]
                    best, name = min(baseline, default=(None, ""))
                    rows.append(dict(dataset=ds, seed=seed, method=candidate, metric=metric, seconds=value,
                                     msl_proto=times["msl_proto"][metric], msl_robust=times["msl_robust"][metric],
                                     best_baseline=name, best_s=best, reached=len(baseline),
                                     fastest=int(value is not None and (best is None or value < best))))
    write_csv(root / "timing/target_checks.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/prototype-v2"))
    parser.add_argument("--reference-root", type=Path, default=Path("outputs/optimized-v1"))
    parser.add_argument("--stage", choices=["calibrate", "compare", "all"], default="all")
    args = parser.parse_args()
    root = args.output_root
    if args.stage != "compare":
        os.sched_setaffinity(0, {CPU})
        torch.set_num_threads(1)
        with threadpool_limits(1):
            for ds in DATA:
                export_json(root / "calibration" / f"{ds}.json", measure(ds))
                print("calibrated", ds, flush=True)
    if args.stage == "calibrate":
        return
    results, summary = [], []
    for ds in DATA:
        costs = json.loads((root / "calibration" / f"{ds}.json").read_text())
        for method in PROTOTYPE_TRIALS:
            rows = [replay(root, args.reference_root, ds, seed, method, costs[method]) for seed in SEEDS]
            results.extend(rows)
            stats = {k: mean(r[k] for r in rows) if all(r[k] is not None for r in rows) else None
                     for k in rows[0] if k not in ("dataset", "method", "seed")}
            summary.append(dict(dataset=ds, method=method, **stats))
    write_csv(root / "timing/paired.csv", results)
    write_csv(root / "timing/summary.csv", summary)
    check_targets(root, args.reference_root)


if __name__ == "__main__":
    main()
