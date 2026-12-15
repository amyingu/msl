"""Compare byte-constrained and unconstrained routing on the same trained IEMOCAP curves."""
from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

from experiment.iemocap_adaptive import (ADAPTIVE, BATCH, CHECKPOINTS, CONTROL, CYCLE, FIFO, INNER_SEEDS,
                                          PANEL, ROOT, ROUNDS, SEEDS, SESSIONS, STEPS, SYSTEM, VARIANTS, WORLDS)
from experiment.iemocap_system_results import METRICS, average, indexed
from experiment.iemocap_system_timing import LOCAL, D2D, FED, POLICIES, SPEEDS, cost_inputs
from experiment.submission.common import digest, read_csv, write_csv, export_json
from msl.d2d.clock import D2D_STATE_PROTOCOL_BYTES, D2D_REVERSE_PROTOCOL_BYTES

ALL = (LOCAL, D2D, *VARIANTS, FED)
TEST = tuple(product(SESSIONS, SEEDS))
COSTS = ("warm_s", "ready_s", "monitored_s", "ready_bytes")
WIRE = ("saved_bytes", "handoff_bytes", "offload_bytes", "control_bytes")
DELTA = ("delta_s", "delta_bytes", "assists", "codec_s", "handoffs", *WIRE)
ZERO = dict.fromkeys(DELTA, 0)


def replay_index(root):
    protocol = json.loads((root / "protocol.json").read_text())
    if any(digest(Path(p)) != h for p, h in protocol["hashes"].items()):
        raise ValueError("changed inputs, re-run adaptive replay")
    values = {}
    for row in read_csv(root / "tables/replay.csv"):
        key = (int(row["world"]), int(row["speed"]), int(row["fold"]), row["split"],
               int(row["seed"]), row["policy"], int(row["round"]))
        d = {k: float(row[k]) for k in DELTA}
        if (key in values or any(not math.isfinite(v) or (v < 0 and not k.startswith("delta"))
                                 for k, v in d.items())
                or d["delta_bytes"] != d["offload_bytes"] + d["control_bytes"] - d["saved_bytes"]
                or (key[-2] in (ADAPTIVE, FIFO) and d["delta_bytes"] > 0)):
            raise ValueError(f"invalid or duplicate cost record {key}")
        values[key] = d
    expected = {(w, 1, f, split, s, p, r) for w in (*SEEDS, *WORLDS) for f, split, s in PANEL
                if w in WORLDS or split == "inner" or w == s for p in VARIANTS
                for r in (CHECKPOINTS[1:] if w in SEEDS else (ROUNDS,))}
    expected.update((s, speed, f, "outer", s, p, ROUNDS) for speed in SPEEDS[1:]
                    for f, s in TEST for p in VARIANTS)
    if set(values) != expected:
        raise ValueError("incomplete replay grid")
    return values


def audit_decisions(root, index):
    """Reconcile every realized admission with its wire payload and checkpoint ledger."""
    _, _, costs, _ = cost_inputs(SYSTEM)
    lengths = {(int(v["fold"]), v["split"], int(v["seed"]), int(v["round"])): v
               for v in read_csv(root / "tables/lengths.csv")}
    expected = {(w, f, split, s) for w in SEEDS for f, split, s in PANEL if split == "inner" or w == s}
    states = {key: (0, 0, 0, 0, 0, 0) for key in expected}
    for row in read_csv(root / "tables/decisions.csv"):
        w, f, split, s = key = int(row["world"]), int(row["fold"]), row["split"], int(row["seed"])
        last, credit, paid, count, signal, peer = states[key]
        r = int(row["round"])
        sent = int(row["offload_bytes"])
        accepted = int(row["accepted"])
        if (r != last + 1 or int(row["speed"]) != 1 or accepted not in (0, 1)
                or bool(accepted) != (sent > 0) or (accepted and sent != int(row["proposed_bytes"]))):
            raise ValueError("invalid decision")
        if accepted:
            name, cut = row["modality"], int(row["cut"])
            stage = costs[name][cut]
            suffix = costs[name][cut + 1:]
            temporal = stage.name in ("conv", "gru")
            values = (int(lengths[f, split, s, r][name]) * stage.gradient_bytes / STEPS[name]
                      if temporal else BATCH * stage.gradient_bytes)
            state = sum(v.parameter_bytes + v.buffer_bytes for v in suffix)
            expected_bytes = (2 * (values + state) + (BATCH * 8 if temporal else 0)
                              + D2D_STATE_PROTOCOL_BYTES + D2D_REVERSE_PROTOCOL_BYTES)
            if sent != expected_bytes:
                raise ValueError("packed message or return payload mismatch")
        credit += int(row["saved_bytes"])
        paid += sent
        count += accepted
        signal += int(row["control_bytes"])
        peer += int(row["handoff_bytes"])
        if (credit - paid - signal != int(row["balance"]) or credit < paid + signal
                or int(row["control_bytes"]) not in (0, CONTROL)):
            raise ValueError("exceeded prefix budget")
        states[key] = r, credit, paid, count, signal, peer
        if r in CHECKPOINTS:
            check = index[w, 1, f, split, s, ADAPTIVE, r]
            if (credit, paid, count, signal, peer) != tuple(check[k] for k in
                    ("saved_bytes", "offload_bytes", "assists", "control_bytes", "handoff_bytes")):
                raise ValueError("inconsistent decision and cost logs")
    if any(v[0] != ROUNDS for v in states.values()):
        raise ValueError("incomplete decision logs")
    return dict(decisions=len(states) * ROUNDS, admitted=sum(v[3] for v in states.values()))


def join(local, outer, inner):
    """Cancel common startup and evaluation. Apply two inner deltas and one outer delta."""
    if len(inner) != len(INNER_SEEDS):
        raise ValueError("missing calibration trajectory")
    sums = {k: sum(d[k] for d in [outer, *inner]) for k in DELTA}
    total = local["ready_bytes"] + sums["delta_bytes"]
    return dict(warm_s=local["warm_s"] + outer["delta_s"],
                ready_s=local["ready_s"] + sums["delta_s"],
                monitored_s=local["monitored_s"] + sums["delta_s"], ready_bytes=total,
                server_bytes=total - sums["offload_bytes"] - sums["handoff_bytes"],
                **{k: sums[k] for k in WIRE}, assists=outer["assists"], handoffs=outer["handoffs"],
                codec_s=sums["codec_s"])


def estimate(index, w, f, s, p, r, base):
    if p in POLICIES:
        offload = base[p]["ready_bytes"] - base[LOCAL]["ready_bytes"] if p == D2D else 0
        return dict(**base[p], server_bytes=base[p]["ready_bytes"] - offload,
                    saved_bytes=0, handoff_bytes=0, offload_bytes=offload, control_bytes=0,
                    assists=0, handoffs=0, codec_s=0.)
    outer = index[w, 1, f, "outer", s, p, r] if r else ZERO
    inner = [index[w, 1, f, "inner", t, p, r] if r else ZERO for t in INNER_SEEDS]
    return join(base[LOCAL], outer, inner)


def primary(index):
    path = SYSTEM / "tables"
    cost = indexed(path / "timing.csv", POLICIES, CHECKPOINTS, COSTS)
    metrics = indexed(path / "curves.csv", (CYCLE, FED), CHECKPOINTS, METRICS, calibrated=True)
    traces = indexed(path / "rounds.csv", POLICIES, range(1, ROUNDS + 1), ("pairs",))
    curves = {}
    for f, s in TEST:
        for r in CHECKPOINTS:
            base = {p: cost[f, s, p, r] for p in POLICIES}
            for p in ALL:
                result = estimate(index, s, f, s, p, r, base)
                if p == D2D:
                    result["assists"] = sum(traces[f, s, p, i]["pairs"] for i in range(1, r + 1))
                if (result["server_bytes"] <= 0 or (r and any(result[k] <= curves[f, s, p, r - 10][k]
                                                            for k in COSTS))):
                    raise ValueError("inconsistent cumulative cost")
                curves[f, s, p, r] = dict(**result, **metrics[f, s, FED if p == FED else CYCLE, r])
    return curves


def budgets(curves):
    for capped in (False, True):
        for fraction in (.50, .75, 1.):
            for p in ALL:
                rows = []
                for f, s in TEST:
                    base = curves[f, s, FED, ROUNDS]
                    choices = [r for r in CHECKPOINTS if curves[f, s, p, r]["ready_s"] <= fraction * base["ready_s"]
                               and (not capped or curves[f, s, p, r]["ready_bytes"] <= fraction * base["ready_bytes"])]
                    if not choices:
                        raise ValueError("no feasible checkpoint at this budget")
                    r = max(choices)
                    rows.append(dict(round=r, **{k: curves[f, s, p, r][k] for k in METRICS + ("ready_s", "ready_bytes")}))
                yield dict(policy=p, fraction=fraction, constraints="time_and_traffic" if capped else "time",
                           trials=len(rows), **average(rows))


def additional(index):
    reference = {}
    for row in read_csv(SYSTEM / "tables/deployment_worlds.csv"):
        key = int(row["world"]), int(row["fold"]), int(row["seed"])
        base = reference.setdefault(key, {})
        for name, prefix in ((row["baseline"], "baseline_"), (D2D, "d2d_enabled_")):
            val = {k: float(row[prefix + (k if k != "ready_bytes" else "bytes")]) for k in COSTS}
            if base.setdefault(name, val) != val:
                raise ValueError("inconsistent reference")
    if set(reference) != set(product(WORLDS, SESSIONS, SEEDS)):
        raise ValueError("incomplete world reference")
    for w in WORLDS:
        for p in ALL:
            rows = []
            for f, s in TEST:
                base = reference[w, f, s]
                value = estimate(index, w, f, s, p, ROUNDS, base)
                out = {k: value[k] for k in (*COSTS, "server_bytes", "handoff_bytes", "offload_bytes")}
                for b in (*POLICIES, FIFO):
                    ref = estimate(index, w, f, s, b, ROUNDS, base)
                    out[b + "_saving_pct"] = 100 * (1 - value["monitored_s"] / ref["monitored_s"])
                rows.append(out)
            yield dict(world=w, policy=p, **average(rows))


def summarize_worlds(rows):
    for p in ALL:
        selected = [row for row in rows if row["policy"] == p]
        stats = {k: mean(r[k] for r in selected) for k in selected[0] if k not in ("world", "policy")}
        for b in (*POLICIES, FIFO):
            delta = [r[b + "_saving_pct"] for r in selected]
            stats[b + "_wins"] = sum(x > 0 for x in delta)
        yield dict(policy=p, worlds=len(selected), **stats)


def sensitivity(index):
    ref = indexed(SYSTEM / "tables/sensitivity.csv", POLICIES, SPEEDS, ("warm_s", "warm_bytes", "pairs"),
                  index="device_speed")
    for k in SPEEDS:
        for p in ALL:
            rows = []
            for f, s in TEST:
                val = ref[f, s, p if p in POLICIES else LOCAL, k]
                d = ZERO if p in POLICIES else index[s, k, f, "outer", s, p, ROUNDS]
                seconds = val["warm_s"] + d["delta_s"]
                rows.append(dict(warm_s=seconds, warm_bytes=val["warm_bytes"] + d["delta_bytes"],
                                 assists=val["pairs"] + d["assists"],
                                 **{b + "_saving_pct": 100 * (1 - seconds / ref[f, s, b, k]["warm_s"])
                                    for b in POLICIES}))
            yield dict(policy=p, device_speed=k, **average(rows))


def run(root):
    index = replay_index(root)
    audit = audit_decisions(root, index)
    curves = primary(index)
    summary, joint = [], []
    for p in ALL:
        for r in CHECKPOINTS:
            values = average([curves[f, s, p, r] for f, s in TEST])
            joint.append(dict(policy=p, round=r, **values))
            if r == ROUNDS:
                delta = {b + "_saving_pct": mean(100 * (1 - curves[f, s, p, r]["monitored_s"] /
                                                        curves[f, s, b, r]["monitored_s"]) for f, s in TEST)
                         for b in (*POLICIES, FIFO)}
                summary.append(dict(policy=p, **values, **delta))
    worlds = list(additional(index))
    limited = list(budgets(curves))
    old = {(r["policy"], r["constraints"], float(r["fed_budget_fraction"])): r
           for r in read_csv(SYSTEM / "tables/matched_budgets.csv")}
    for r in limited:
        if r["policy"] in POLICIES:
            baseline = old[r["policy"], r["constraints"], r["fraction"]]
            if any(abs(r[k] - float(baseline[k])) > 1e-9 for k in ("round", *METRICS)):
                raise ValueError("budget analysis changed old results")
    for name, block in (("summary", summary), ("joint", joint), ("budgets", limited), ("worlds", worlds),
                        ("world_summary", list(summarize_worlds(worlds))), ("sensitivity", list(sensitivity(index)))):
        write_csv(root / f"tables/{name}.csv", block)
    export_json(root / "audit.json", dict(**audit, replay_points=len(index), checked_old_budgets=len(old),
                primary_curves=len(curves), extra_worlds=len(WORLDS), pairs_per_world=len(TEST)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
