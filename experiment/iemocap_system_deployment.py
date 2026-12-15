"""Cross new devices and channels with all training schedules, including both calibration runs."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from experiment.iemocap_system_timing import (
    CYCLE, FED, D2D, LOCAL, ROOT, POLICIES, CHECKPOINTS, INNER_SEEDS, SEEDS, SESSIONS, ROUNDS,
    checkpoint_cost, cost_inputs, panel, startup, trajectory,
)
from experiment.iemocap_system_worlds import WORLDS
from experiment.submission.common import digest, export_json, read_csv, write_csv
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world

CLOCKS = ("warm_s", "ready_s", "monitored_s")


def replay(panel_data, cpu, extra, costs, world, reference):
    cache, rows = {}, []
    for f, (outer, inner) in panel_data.items():
        names, counts, sub, schedules, n_test = outer
        inner_names, counts_i, sub_i, schedules_i, n_val = inner
        if inner_names != names or names != panel_data[SESSIONS[0]][0][0]:
            raise ValueError("mismatched device mapping")
        results = {}
        for p in POLICIES:
            method = FED if p == FED else CYCLE
            start = startup(p, world, names, counts, sub, costs, cpu, extra, 1)
            initial = startup(p, world, names, counts_i, sub_i, costs, cpu, extra, 1)
            calibration = [trajectory(p, schedules_i[s, method], world, 1, names, costs, cpu,
                                      extra, sub_i, cache)[0] for s in INNER_SEEDS]
            for s in SEEDS:
                points, log = trajectory(p, schedules[s, method], world, 1, names, costs, cpu,
                                         extra, sub, cache)
                if p != FED:
                    previous = reference[world.seed, s]
                    key = ("d2d" if p == D2D else "local") + "_device_network_s"
                    if abs(sum(e["work_s"] for e in log) - float(previous[key])) > 1.e-7:
                        raise ValueError("inconsistent warm device replay")
                    if p == D2D and sum(e["d2d_bytes"] for e in log) != int(previous["d2d_bytes"]):
                        raise ValueError("inconsistent D2D volume")
                forward = extra["inference_s_per_item"]
                results[s, p] = checkpoint_cost(len(CHECKPOINTS) - 1, start, initial, points,
                                                calibration, n_val * forward, n_test * forward,
                                                extra["fit_s"][str(f)][method])
        for s in SEEDS:
            for p in (LOCAL, FED):
                a, b = results[s, p], results[s, D2D]
                row = dict(world=world.seed, fold=f, seed=s, baseline=p, rounds=ROUNDS,
                           baseline_bytes=a["ready_bytes"], d2d_enabled_bytes=b["ready_bytes"])
                for k in CLOCKS:
                    row["baseline_" + k] = a[k]
                    row["d2d_enabled_" + k] = b[k]
                    row[k + "_saving_pct"] = 100 * (1 - b[k] / a[k])
                rows.append(row)
    return rows


def summarize(rows):
    index = {(r["world"], r["fold"], r["seed"], r["baseline"]): r for r in rows}
    expected = {(w, f, s, p) for w in WORLDS for f in SESSIONS for s in SEEDS for p in (LOCAL, FED)}
    if set(index) != expected or len(rows) != len(index):
        raise ValueError("incomplete or duplicated world comparison")
    for p in (LOCAL, FED):
        for k in CLOCKS:
            changes = [mean(index[w, f, s, p][k + "_saving_pct"] for f in SESSIONS for s in SEEDS)
                       for w in WORLDS]
            yield dict(baseline=p, clock=k, worlds=len(changes), faster_worlds=sum(x > 0 for x in changes),
                       mean_pct=mean(changes), min_pct=min(changes), max_pct=max(changes),
                       **{f"p{v:02d}_pct": float(np.percentile(changes, v)) for v in (5, 50, 95)})


def run(root):
    cpu, extra, costs, _ = cost_inputs(root)
    data = {f: (panel(root, f, "outer", cpu), panel(root, f, "inner", cpu)) for f in SESSIONS}
    folder = root / "tables"
    reference = {(int(r["world"]), int(r["seed"])): r for r in read_csv(folder / "worlds.csv")}
    config, rows = load_config(), []
    inputs = [digest(p) for p in (root / "timing_audit.json", folder / "worlds.csv", Path(__file__),
                                   Path(__file__).with_name("iemocap_system_timing.py"))]
    stamp = hashlib.sha256(repr((data, inputs, extra, cpu, costs)).encode()).hexdigest()
    for seed in WORLDS:
        world = assign_physical_world(sorted(data[SESSIONS[0]][0][0]), seed, config, dataset="iemocap")
        out = root / "replay_cache" / f"{seed}.json"
        cache = json.loads(out.read_text()) if out.exists() else {}
        if cache.get("inputs") != stamp or cache.get("world") != world.digest():
            cache = dict(inputs=stamp, world=world.digest(), rows=replay(data, cpu, extra, costs, world, reference))
            export_json(out, cache)
        rows.extend(cache["rows"])
        print("Completed world", seed, flush=True)
    summary = list(summarize(rows))
    write_csv(folder / "deployment_worlds.csv", rows)
    write_csv(folder / "deployment_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
