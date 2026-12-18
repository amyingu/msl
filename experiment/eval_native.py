"""CPU-only IEMOCAP replay from native checkpoints and the frozen device profiles.

Run from the repository root with python -m experiment.eval_native. The clock
starts at checkpoint zero and counts device neural work and radio transfers.
It excludes preprocessing, pretraining, discovery, initialization, sampling,
selection/search, auxiliary COOL scoring, server computations and evaluation.
Dense offloading is a systems replay on the same trained weights and schedule.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for flag in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[flag] = "1"

from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

import torch

from experiment.iemocap_system_timing import cost_inputs, local_cycles
from experiment.paper_loso_discovery import grouped
from experiment.submission.common import digest, read_csv, write_csv
from experiment.submission.timing import flow
from msl.d2d.clock import neural_trace
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world
from msl.datasets.pipeline import read_true_modality
from msl.models.encoders import create_encoder
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, RandomScheduler

SYSTEM = Path("outputs/iemocap-system-v1")
PROFILE = Path("outputs/iemocap-v1/d2d")
PANEL = Path("outputs/paper-loso-v1")
ROOT = Path("outputs/paper-eval-v2/native")
PAPER = Path("paper/evidence")
FED, COOL, MU = "fedavg_lf", "cool_inspired", "mu_splitfed"
ROBUST, CYCLE = "msl_robust", "msl_cycle"
METHODS = {"random": "RandomSL", FED: "FedAvg-LF", COOL: "COOL-inspired",
           MU: "MU-SplitFed", ROBUST: "MSL-R", CYCLE: "MSL-C"}
FOLDS, SEEDS = range(1, 6), (101, 202, 303)
BATCH, CLIENTS, ROUNDS = 32, 3, 200
CHECKPOINTS = list(range(0, ROUNDS + 1, 10))
LEVELS, BUDGETS = (50, 55, 60), (50, 100)
INPUTS = {}


def tracked(path, expected=None):
    key = str(path)
    if key not in INPUTS:
        INPUTS[key] = digest(path)
    if expected is not None and INPUTS[key] != expected:
        raise ValueError(f"source hash mismatch for {path}")
    return path


def load(path, expected=None):
    return json.loads(tracked(path, expected).read_text())


def group_bytes(groups, names, tensors):
    """Mirror aggregate_predicted_clusters, including mixed groups in MU."""
    sizes = Counter()
    for group in sorted(set(groups.values())):
        states = {c: tensors[names[c]] for c, g in groups.items() if g == group}
        for key in sorted(set().union(*states.values())):
            found = {c: state[key] for c, state in states.items() if key in state}
            first = next(iter(found.values()))
            if len(found) >= 2 and first.is_floating_point() and all(
                    x.shape == first.shape and x.dtype == first.dtype for x in found.values()):
                for cid in found:
                    sizes[cid] += first.numel() * first.element_size()
    return dict(sizes)


def panel(fold, cpu, inputs):
    base = Path(f"outputs/iemocap-loso-v1/fold_{fold}/outer")
    prep = base / "preparation/iemocap"
    paper = PANEL / f"fold_{fold}"
    iso = paper / "preparation/iemocap"
    meta = load(paper / "isodata.json", inputs[str(paper / "isodata.json")])
    split = load(base / "split.json", inputs[str(base / "split.json")])
    for key in ("formal_modality.csv", "partition.json", "discovery/assignments.csv"):
        tracked(prep / key, meta["source"][key])
    tracked(iso / "discovery/assignments.csv", meta["files"]["discovery/assignments.csv"])
    part = load(prep / "partition.json", cpu["folds"][str(fold)]["partition_sha256"])
    # split_clients distributes every class via tensor_split across ten clients
    # per stream. Thus RandomSL also has a nonempty label intersection in every round.
    if (split["validation"]["sessions"] != [fold] or part["num_classes"] != 4
            or min(split["train"]["class_counts"]) < part["clients_per_modality"]):
        raise ValueError("unexpected LOSO panel or insufficient class coverage")
    names = {c: v[1] for c, v in read_true_modality(prep / "formal_modality.csv").items()}
    groups = {MU: grouped(iso, "isodata"), ROBUST: grouped(prep, "robust")}
    if (len(names) != 30 or any(g.keys() != names.keys() for g in groups.values())
            or len({(names[c], g) for c, g in groups[ROBUST].items()}) != 3):
        raise ValueError("unmatched clients or modalities")
    states = {}
    for spec in part["modalities"]:
        name = spec["modality_name"]
        state = create_encoder("iemocap", spec["encoder_type"], spec["input_shape"]).state_dict()
        if sum(x.numel() * x.element_size() for x in state.values()) != cpu["encoder_bytes"][name]:
            raise ValueError("encoder byte profile changed")
        states[name] = state
    return names, groups, {m: group_bytes(g, names, states) for m, g in groups.items()}


def trajectory(row, hashes, names, groups, world):
    method, seed = row["method"], int(row["seed"])
    source = Path(row["source"])
    curve = read_csv(tracked(source, hashes[str(source)]))
    if (row["sha256"] != INPUTS[str(source)] or [int(v["round"]) for v in curve] != CHECKPOINTS
            or any(float(row[k]) != float(curve[-1][k]) for k in ("accuracy", "macro_f1", "weighted_f1"))):
        raise ValueError(f"checkpoint mismatch at {source}")
    log = None
    if method != "random":
        path = source.with_suffix(".json")
        log = load(path, hashes[str(path)])
        if ((log["method"], log["seed"], log["budget"], log["batch_size"], len(log["rounds"]))
                != (method, seed, CLIENTS, BATCH, ROUNDS)
                or (method == COOL and log["world_sha256"] != world.digest())):
            raise ValueError(f"log mismatch at {path}")
    if method in ("random", FED):
        scheduler = RandomScheduler(sorted(names), CLIENTS, seed)
    elif method != COOL:
        scheduler = FixedBudgetGroupRoundRobinScheduler(groups[MU if method == MU else ROBUST], CLIENTS, seed)
    schedule = []
    for r in range(1, ROUNDS + 1):
        event = log["rounds"][r - 1] if log else None
        ids = event["selected"] if method == COOL else scheduler.sample_round()
        if (len(ids) != CLIENTS or len(set(ids)) != CLIENTS or not set(ids) <= names.keys()
                or (event and (event["round"] != r or event["selected"] != ids))):
            raise ValueError(f"selection mismatch at {source}, round {r}")
        if method in (MU, ROBUST, CYCLE) and (
                event["skipped_no_common_labels"] or event["client_updates"] != ids
                or event["server_updates"] != (5 if method == MU or r <= 20 else 1)):
            raise ValueError(f"split update mismatch at {source}, round {r}")
        schedule.append(tuple(ids))
    coverage = sum(len({names[c] for c in ids}) == CLIENTS for ids in schedule)
    if coverage != int(row["all_modalities_rounds"]):
        raise ValueError("schedule coverage mismatch")
    return curve, log, schedule


def fed_round(method, ids, world, r, names, costs, cpu, extra, event, sampling, old):
    sizes = {c: cpu["encoder_bytes"][names[c]] + cpu["head_bytes"] for c in ids}
    # COOL sends the 128-float embedding, int64 labels, four float scores and
    # one degree. The server can recover each sample's weight from those values.
    features = BATCH * (512 + 8) if method == COOL else 0
    scores = 5 * 4 if method == COOL else 0
    if (sum(sizes.values()) != event["model_bytes_each_direction"]
            or len(ids) * features != event["feature_label_bytes"]):
        raise ValueError("federated payload mismatch")
    downloads = flow(world, r, sizes, "downlink")
    compute = {c: local_cycles(costs[names[c]], BATCH, extra["head_cycles"]) / world.frequency_hz[c]
               for c in ids}
    ready = {c: downloads[c] + compute[c] for c in ids}
    uploads = {c: size + features + scores for c, size in sizes.items()}
    if old:
        # Restore the legacy sampling term solely to cross-check its clock.
        check = {c: downloads[c] + sampling[names[c]] + compute[c] for c in ids}
        same(max(flow(world, r, uploads, "uplink", check).values()), old["work_s"])
    elapsed = max(flow(world, r, uploads, "uplink", ready).values())
    return dict(work_s=elapsed, sync_s=0., coordinate_s=0., model_bytes=2 * sum(sizes.values()),
                cut_bytes=0, label_bytes=0, d2d_bytes=0, feature_label_bytes=len(ids) * features,
                score_bytes=len(ids) * scores, pairs=0)


def split_round(method, dense, ids, world, r, names, costs, cpu, log, sync, traces):
    key = world.seed, r, ids, dense
    if key not in traces:
        stages = {c: costs[names[c]] for c in ids}
        t = neural_trace(ROBUST if dense else "ours_no_d2d", list(ids), stages,
                         dict.fromkeys(ids, BATCH), world, r, 0., traffic_weight=0.02)
        traces[key] = t["round_s"], int(t["d2d_bytes"]), len(t["plans"])
    work, d2d, pairs = traces[key]
    labels = dict.fromkeys(ids, BATCH * 8)
    coord = max(flow(world, r, labels, "downlink").values())
    sizes = {}
    if method == CYCLE:
        sizes = {c: cpu["encoder_bytes"][names[c]] for c in ids}
        if sum(sizes.values()) != log["active_sync_bytes_per_direction"]:
            raise ValueError("active synchronization size mismatch")
    elif method in (MU, ROBUST) and r % 10 == 0:
        sizes = sync[method]
    elapsed = sum(max(flow(world, r, sizes, d).values()) for d in ("downlink", "uplink")) if sizes else 0.
    return dict(work_s=work, sync_s=elapsed, coordinate_s=coord, model_bytes=2 * sum(sizes.values()),
                cut_bytes=BATCH * 1024 * len(ids), label_bytes=sum(labels.values()), d2d_bytes=d2d,
                feature_label_bytes=0, score_bytes=0, pairs=pairs)


def same(value, expected):
    if not math.isclose(value, float(expected), rel_tol=1e-12, abs_tol=1e-10):
        raise ValueError(f"legacy replay mismatch: {value} vs {expected}")


def replay():
    hashes = load(PANEL / "audit.json")["sha256"]
    inputs = load(PANEL / "inputs.json", hashes[str(PANEL / "inputs.json")])
    runs = read_csv(tracked(PANEL / "tables/runs.csv", hashes[str(PANEL / "tables/runs.csv")]))
    indexed = {(int(x["fold"]), int(x["seed"]), x["method"]): x for x in runs}
    if len(indexed) != len(runs) or set(indexed) != set(product(FOLDS, SEEDS, METHODS)):
        raise ValueError("incomplete native curve panel")
    audit = load(SYSTEM / "timing_audit.json")
    tracked(PROFILE / "profile.json", audit["profile"])
    tracked(PROFILE / "replay.json")
    tracked(SYSTEM / "cpu.json", audit["cpu"])
    tracked(SYSTEM / "overhead.json", audit["overhead"])
    cpu, extra, costs, worlds = cost_inputs(SYSTEM)
    old = {(int(x["fold"]), int(x["seed"]), x["policy"], int(x["round"])): x
           for x in read_csv(tracked(SYSTEM / "tables/rounds.csv"))}
    if worlds != audit["worlds"] or audit["traffic_weight"] != 0.02 or len(old) != 9000:
        raise ValueError("inconsistent hardware records")
    common_names, traces, records, points = None, {}, [], []
    for fold in FOLDS:
        names, groups, sync = panel(fold, cpu, inputs)
        if common_names and common_names != names:
            raise ValueError("nonidentical physical client mappings across folds")
        common_names = names
        for seed in SEEDS:
            world = assign_physical_world(sorted(names), seed, load_config(), dataset="iemocap")
            if world.digest() != worlds[str(seed)]:
                raise ValueError("physical world mismatch")
            for method in METHODS:
                curve, log, schedule = trajectory(indexed[fold, seed, method], hashes, names, groups, world)
                for variant in (("native", "local") if method in (ROBUST, CYCLE) else ("native",)):
                    dense = variant == "native" and method in (ROBUST, CYCLE)
                    policy = ("msl_d2d" if dense else "msl_local") if method == CYCLE else method
                    info = dict(fold=fold, seed=seed, method=method, variant=variant)
                    totals = dict(cumulative_s=0., cumulative_bytes=0, cumulative_pairs=0)
                    for r, ids in enumerate([None, *schedule]):
                        if r:
                            check = old.pop((fold, seed, policy, r)) if method in (FED, CYCLE) else None
                            if method in (FED, COOL):
                                event = fed_round(method, ids, world, r, names, costs, cpu, extra,
                                                  log["rounds"][r - 1], cpu["folds"][str(fold)]["fed_sampling_s"],
                                                  check)
                            else:
                                event = split_round(method, dense, ids, world, r, names, costs, cpu,
                                                    log, sync, traces)
                            if check:
                                for k, value in event.items():
                                    if k in check and not (method == FED and k == "work_s"):
                                        same(value, check[k])
                            seconds = sum(v for k, v in event.items() if k.endswith("_s"))
                            payload = sum(v for k, v in event.items() if k.endswith("_bytes"))
                            if not math.isfinite(seconds) or seconds <= 0 or payload <= 0:
                                raise ValueError("invalid device/network cost")
                            totals["cumulative_s"] += seconds
                            totals["cumulative_bytes"] += payload
                            totals["cumulative_pairs"] += event["pairs"]
                            records.append(dict(**info, round=r, selected=" ".join(ids), **event,
                                                seconds=seconds, payload_bytes=payload, **totals))
                        if r in CHECKPOINTS:
                            metrics = {k: float(curve[r // 10][k]) for k in ("accuracy", "macro_f1", "weighted_f1")}
                            if not all(0 <= v <= 1 for v in metrics.values()):
                                raise ValueError("invalid checkpoint")
                            points.append(dict(**info, round=r, **metrics, **totals))
        print(f"Verified fold {fold}, {len(records)} rounds", flush=True)
    if old:
        raise ValueError("unused legacy rounds")
    write_csv(ROOT / "rounds.csv", records)
    return points


def summarize(points):
    """Equal weight per outer session and seed. Never extrapolate missed hits."""
    traces = {}
    for p in points:
        key = p["fold"], p["seed"], p["method"], p["variant"]
        traces.setdefault(key, []).append(p)
    runs, summary, table = [], [], []
    for method, label in METHODS.items():
        for variant in (("native", "local") if method in (ROBUST, CYCLE) else ("native",)):
            group = []
            for fold, seed in product(FOLDS, SEEDS):
                trace = traces[fold, seed, method, variant]
                cap = traces[fold, seed, FED, "native"][-1]["cumulative_bytes"]
                end = trace[-1]
                row = dict(fold=fold, seed=seed, method=method, variant=variant,
                           t200_h=end["cumulative_s"] / 3600, gb200=end["cumulative_bytes"] / 1e9,
                           pairs=end["cumulative_pairs"], accuracy_pct=100 * end["accuracy"])
                for a in LEVELS:
                    hit = next((p for p in trace if p["accuracy"] >= a / 100), None)
                    row[f"hit{a}_round"] = hit["round"] if hit else None
                    row[f"t{a}_h"] = hit["cumulative_s"] / 3600 if hit else None
                    row[f"hit{a}_bytes"] = hit["cumulative_bytes"] if hit else None
                for b in BUDGETS:
                    budget = cap * b // 100
                    latest = next(p for p in reversed(trace) if p["cumulative_bytes"] <= budget)
                    row[f"budget{b}_bytes"] = budget
                    row[f"budget{b}_round"] = latest["round"]
                    row[f"budget{b}_used"] = latest["cumulative_bytes"]
                    row[f"a{b}_pct"] = 100 * latest["accuracy"]
                group.append(row)
            runs.extend(group)
            stats = dict(method=method, variant=variant, runs=len(group))
            cells = [label]
            for a in LEVELS:
                times = [row[f"t{a}_h"] for row in group if row[f"t{a}_h"] is not None]
                complete = len(times) == len(group)
                stats[f"hits{a}"] = len(times)
                stats[f"t{a}_h"] = mean(times) if complete else None
                cells.append(f"{mean(times):.2f}" if complete else f"({len(times)}/{len(group)})")
            for k in ("t200_h", "gb200", "pairs", "accuracy_pct", "budget50_round", "budget100_round",
                      "a50_pct", "a100_pct"):
                stats[k] = mean(row[k] for row in group)
            summary.append(stats)
            if variant == "native":
                cells.extend([f"{stats['t200_h']:.2f}", f"{stats['gb200']:.3f}",
                              f"{stats['a50_pct']:.2f}", f"{stats['a100_pct']:.2f}"])
                table.append(" & ".join(cells) + r" \\")
    return runs, summary, "\n".join(table) + "\n"


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    points = replay()
    runs, summary, table = summarize(points)
    inputs = [dict(source=k, sha256=v) for k, v in sorted(INPUTS.items())]
    for name, rows in (("points", points), ("runs", runs), ("summary", summary), ("inputs", inputs)):
        write_csv(ROOT / f"{name}.csv", rows)
        write_csv(PAPER / f"new_native_{name}.csv", rows)
    path = Path("paper/generated/new_native.tex")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(table, encoding="utf-8")
    print(table, end="")


if __name__ == "__main__":
    main()
