"""Join paired IEMOCAP trajectories to deployment costs without interpolating checkpoints."""
from __future__ import annotations

import argparse
from itertools import product
import math
from pathlib import Path
from statistics import mean

from experiment.iemocap_system_timing import LOCAL, D2D, POLICIES, SPEEDS
from experiment.iemocap_system_train import (ROOT, METHODS, CYCLE, FED, CHECKPOINTS, SEEDS,
                                             SESSIONS, ROUNDS, THRESHOLDS)
from experiment.submission.common import read_csv, write_csv

PANEL = tuple(product(SESSIONS, SEEDS))
METRICS = ("accuracy", "macro_f1", "uar")
CLOCKS = ("warm_s", "cold_s", "ready_s", "monitored_s")
TRAFFIC = ("warm_bytes", "cold_bytes", "ready_bytes")
START = ("pretrain_s", "init_network_s", "discovery_s", "init_bytes")
TIME_PARTS = ("work_s", "sync_s", "coordinate_s", "search_s", "selection_s", "server_s", "binding_s")
BYTE_PARTS = ("model_bytes", "cut_bytes", "label_bytes", "d2d_bytes")


def indexed(path, methods, indices, fields, *, index="round", calibrated=False):
    block = {}
    for row in read_csv(path):
        if calibrated and row["rule"] != "temperature":
            continue
        key = int(row["fold"]), int(row["seed"]), row["method" if calibrated else "policy"], int(row[index])
        values = {k: float(row[k]) for k in fields}
        if key in block or any(not math.isfinite(v) or v < 0 or (calibrated and v > 1)
                               for v in values.values()):
            raise ValueError(f"duplicate or invalid data at {key} in {path}")
        block[key] = values
    if set(block) != set(product(SESSIONS, SEEDS, methods, indices)):
        raise ValueError(f"incomplete or unexpected panel in {path}")
    return block


def check_equal(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-8):
        raise ValueError(f"cost mismatch: {actual} vs {expected}")


def total_cost(events, points, reference):
    total = dict.fromkeys(TIME_PARTS + BYTE_PARTS + ("pairs",), 0.)
    seconds = payload = 0.
    last = None
    for r in range(ROUNDS + 1):
        if r:
            row = events[r]
            check_equal(row["seconds"], sum(row[k] for k in TIME_PARTS))
            check_equal(row["payload_bytes"], sum(row[k] for k in BYTE_PARTS))
            seconds += row["seconds"]
            payload += row["payload_bytes"]
            for k in total:
                total[k] += row[k]
        if r in CHECKPOINTS:
            t = points[r]
            check_equal(t["warm_s"], seconds)
            check_equal(t["warm_bytes"], payload)
            check_equal(t["cold_s"], seconds + sum(t[k] for k in START if k.endswith("_s")))
            check_equal(t["cold_bytes"], payload + t["init_bytes"])
            check_equal(t["ready_s"], t["cold_s"] + t["calibration_s"])
            if (t["monitored_s"] < t["ready_s"] or t["ready_bytes"] < t["cold_bytes"]
                    or (last and any(last[k] >= t[k] for k in CLOCKS + TRAFFIC))):
                raise ValueError("inconsistent time or traffic at checkpoint")
            last = t
    for k in ("warm_s", "warm_bytes"):
        check_equal(last[k], reference[k])
    check_equal(total["pairs"], reference["pairs"])
    return total


def hits(curve, threshold):
    """First observed hit and first hit followed only by hits through the end."""
    first = sustained = None
    for r, point in sorted(curve.items()):
        if point["accuracy"] >= threshold:
            if first is None:
                first = r
            if sustained is None:
                sustained = r
        else:
            sustained = None
    return first, sustained


def average(rows):
    return {k: mean(row[k] for row in rows) for k in rows[0]}


def targets(policy, runs, avg):
    details, summary = [], []
    fields = CLOCKS + TRAFFIC
    for threshold in THRESHOLDS:
        per_run = {key: hits(run, threshold) for key, run in runs.items()}
        for i, r in enumerate(hits(avg, threshold)):
            info = dict(policy=policy, threshold=threshold, criterion=("first", "sustained")[i])
            count = sum(pair[i] is not None for pair in per_run.values())
            summary.append(dict(**info, hits=count, trials=len(runs), mean_curve_round=r,
                                **{k: avg[r][k] if r is not None else None for k in fields}))
            for (f, s), pair in per_run.items():
                idx = pair[i]
                details.append(dict(**info, fold=f, seed=s, round=idx, reached=idx is not None,
                                    **{k: runs[f, s][idx][k] if idx is not None else None for k in fields}))
    return details, summary


def comparisons(cost, sensitivity):
    for speed in SPEEDS:
        for clock in CLOCKS if speed == 1 else ("warm_s",):
            for baseline in (LOCAL, FED):
                def series(policy, field):
                    if speed == 1:
                        return [cost[f, s, policy, ROUNDS][field] for f, s in PANEL]
                    return [sensitivity[f, s, policy, speed][field] for f, s in PANEL]
                traffic = "ready_bytes" if clock == "monitored_s" else clock.replace("_s", "_bytes")
                ref, new = series(baseline, clock), series(D2D, clock)
                delta = [100 * (1 - d / b) for d, b in zip(new, ref, strict=True)]
                yield dict(device_speed=speed, clock=clock, baseline=baseline,
                           paired_saving_pct=mean(delta), min_pct=min(delta), max_pct=max(delta),
                           faster=sum(d > 0 for d in delta), trials=len(delta), baseline_s=mean(ref),
                           d2d_s=mean(new), baseline_bytes=mean(series(baseline, traffic)),
                           d2d_bytes=mean(series(D2D, traffic)))


def matched_budgets(trajectories, *, cap_traffic=False):
    """Last available calibrated checkpoint at fractions of each paired FedAvg budget."""
    for fraction in (.5, .75, 1.):
        for policy in POLICIES:
            rows = []
            for key in PANEL:
                reference = trajectories[FED][key][ROUNDS]
                budget = fraction * reference["ready_s"]
                limit = fraction * reference["ready_bytes"]
                curve = trajectories[policy][key]
                r = max((r for r, point in curve.items() if point["ready_s"] <= budget
                         and (not cap_traffic or point["ready_bytes"] <= limit)), default=None)
                if r is None:
                    continue
                rows.append(dict(budget_s=budget, round=r, **{k: curve[r][k] for k in
                                 METRICS + ("ready_s", "ready_bytes")}))
            yield dict(constraints="time_and_traffic" if cap_traffic else "time",
                       fed_budget_fraction=fraction, policy=policy, eligible=len(rows), trials=len(PANEL),
                       **(average(rows) if len(rows) == len(PANEL) else
                          dict.fromkeys(("budget_s", "round") + METRICS + ("ready_s", "ready_bytes"))))


def run(root):
    path = root / "tables"
    scores = indexed(path / "curves.csv", METHODS, CHECKPOINTS, METRICS, calibrated=True)
    cost = indexed(path / "timing.csv", POLICIES, CHECKPOINTS, START + CLOCKS + TRAFFIC + ("calibration_s",))
    events = indexed(path / "rounds.csv", POLICIES, range(1, ROUNDS + 1),
                     TIME_PARTS + BYTE_PARTS + ("pairs", "seconds", "payload_bytes"))
    sensitivity = indexed(path / "sensitivity.csv", POLICIES, SPEEDS, ("warm_s", "warm_bytes", "pairs"),
                          index="device_speed")
    summary, joint, details, thresholds, trajectories = [], [], [], [], {}
    for policy in POLICIES:
        method = FED if policy == FED else CYCLE
        totals, runs = [], {}
        for f, s in PANEL:
            curve = {r: dict(**scores[f, s, method, r], **cost[f, s, policy, r]) for r in CHECKPOINTS}
            runs[f, s] = curve
            log = {r: events[f, s, policy, r] for r in range(1, ROUNDS + 1)}
            totals.append(total_cost(log, curve, sensitivity[f, s, policy, 1]))
        trajectories[policy] = runs
        avg = {r: average([run[r] for run in runs.values()]) for r in CHECKPOINTS}
        joint.extend(dict(policy=policy, round=r, **point) for r, point in avg.items())
        summary.append(dict(policy=policy, **avg[ROUNDS], **average(totals)))
        observations, counts = targets(policy, runs, avg)
        details.extend(observations)
        thresholds.extend(counts)
    for name, rows in (("system_summary", summary), ("joint_curve", joint), ("hit_runs", details),
                       ("hits", thresholds), ("paired_cost", list(comparisons(cost, sensitivity))),
                       ("matched_budgets", [row for capped in (False, True)
                                            for row in matched_budgets(trajectories, cap_traffic=capped)])):
        write_csv(path / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
