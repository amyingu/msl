"""Paired wins, alternative device calibration, and startup-free 80% comparisons."""
from __future__ import annotations

from dataclasses import replace
from itertools import product

from experiment.submission.common import DATA, METHODS, ROOT, SOURCE, read_csv, write_csv
from experiment.submission.sensitivity import setup
from msl.d2d.clock import neural_trace
from msl.datasets.pipeline import read_true_modality
from msl.protocol import DATASETS, SEEDS


def corrected_duration(dest, dataset, seed, factors):
    """Follow submission.rescale and change only device compute, recomputing the selected cuts."""
    _, world, stages = setup(dataset, seed)
    truth = read_true_modality(SOURCE / dataset / "formal_modality.csv")
    corrected = {}
    for cid, sequence in stages.items():
        factor = factors[dataset, truth[cid][1]]
        corrected[cid] = [replace(s, forward_cycles=s.forward_cycles * factor,
                                  backward_cycles=s.backward_cycles * factor,
                                  optimizer_cycles=s.optimizer_cycles * factor) for s in sequence]
    folder = dest / "timing" / dataset / str(seed)
    history = read_csv(folder / "msl_robust_curve.csv")
    times = [float(history[0]["cumulative_s"])]
    for r in read_csv(folder / "msl_robust.csv"):
        ids = r["selected"].split()
        trace = neural_trace("msl_robust", ids, corrected, dict.fromkeys(ids, DATASETS[dataset]["batch_size"]),
                             world, int(r["round"]), 0.)
        times.append(times[-1] + float(r["round_s"]) + trace["round_s"] - float(r["device_network_s"]))
    hit = next((int(p["round"]) for p in history if float(p["accuracy"]) >= 0.8), None)
    return times[-1], times[hit] if hit is not None else None


def check_wins(dest):
    key = lambda r: (r["dataset"], int(r["seed"]), r["method"])
    tables = ROOT / "tables"
    original = {key(r): r for r in read_csv(dest / "paired.csv")}
    alt = {key(r): r for r in read_csv(tables / "calibration_sensitivity.csv")}
    factors = {(r["dataset"], r["modality"]): float(r["measured_cycles"]) / float(r["simulated_cycles"])
               for r in read_csv(tables / "intact_clock_check.csv")}
    baselines = [m for m in METHODS if m != "msl"]
    rows = []
    for ds, seed in product(DATA, SEEDS):
        cold, t80 = corrected_duration(dest, ds, seed, factors)
        alt[ds, seed, "msl_robust"] = dict(alternative_s=cold, alternative_hit80_s=t80)
        metrics = {}
        for method in (*baselines, "msl", "msl_robust"):
            ref = original[ds, seed, method]
            other = alt[ds, seed, method]
            cols = ("accuracy", "macro_f1", "cold_s", "payload_MB", "hit80_s", "stable80_s", "hit85_s")
            vals = {k: float(ref[k]) if ref[k] else None for k in cols}
            vals["warm_hit80_s"] = vals["hit80_s"] - float(ref["init_s"]) if ref["hit80_s"] else None
            for k in ("alternative_s", "alternative_hit80_s"):
                vals[k] = float(other[k]) if other[k] else None
            metrics[method] = vals
        for metric, value in metrics["msl_robust"].items():
            bigger = metric in ("accuracy", "macro_f1")
            scores = [(metrics[m][metric], m) for m in baselines if metrics[m][metric] is not None]
            best, name = (max(scores) if bigger else min(scores)) if scores else (None, None)
            def result(target):
                if value is None:
                    return "miss"
                if target is None:
                    return "win"
                if value == target:
                    return "tie"
                return "win" if (value > target) == bigger else "loss"
            rows.append(dict(dataset=ds, seed=seed, metric=metric, msl_robust=value,
                             baseline=name, best_baseline=best, reached=len(scores),
                             versus_best=result(best), msl=metrics["msl"][metric],
                             versus_msl=result(metrics["msl"][metric])))
    write_csv(dest / "checks.csv", rows)
