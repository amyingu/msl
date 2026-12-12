"""Validate paired encoder ablations and summarize the final held-out metrics."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from msl.evaluation.csv import validate_formal_csv
from msl.protocol import SEEDS, dataset_names

METRICS = ("accuracy", "macro_f1", "weighted_f1")
CONTRASTS = {
    "fine_tuning_grouped": ("grouped_trainable", "grouped_frozen"),
    "fine_tuning_uniform": ("uniform_trainable", "uniform_frozen"),
    "grouped_sampling_trainable": ("grouped_trainable", "uniform_trainable"),
    "grouped_sampling_frozen": ("grouped_frozen", "uniform_frozen"),
}


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _stats(values, unit):
    return {
        f"mean_{unit}": statistics.mean(values),
        f"sd_{unit}": statistics.stdev(values) if len(values) > 1 else None,
    }


def _read_seed(root, dataset, seed):
    records, initial = {}, set()
    for sampling in ("grouped", "uniform"):
        path = root / dataset / sampling
        meta = json.loads((path / f"seed_{seed}.json").read_text(encoding="utf-8"))
        rounds = meta["paired_updates"]
        if (meta["dataset"], meta["sampling"], meta["seed"]) != (dataset, sampling, seed):
            raise ValueError(f"Incorrect run metadata in {path} seed {seed}")
        if meta["initial_encoders_sha256"] != meta["final_frozen_sha256"]:
            raise ValueError(f"Frozen parameters or buffers changed in {path} seed {seed}")
        if meta["initial_encoders_sha256"] == meta["final_trainable_sha256"]:
            raise ValueError(f"Trainable encoders did not change in {path} seed {seed}")
        for arm in ("trainable", "frozen"):
            curve = validate_formal_csv(path / arm / f"seed_{seed}.csv", rounds, meta["eval_every"])
            initial.add((meta["initial_encoders_sha256"], meta["initial_server_sha256"],
                         rounds, meta["eval_every"], meta["clients_per_round"], meta["batch_size"],
                         tuple(float(curve[0][m]) for m in METRICS)))
            records[f"{sampling}_{arm}"] = {
                "dataset": dataset, "seed": seed, "sampling": sampling, "encoder": arm,
                "round": rounds, "coverage_pct": 100 * meta["full_cluster_rounds"] / rounds,
                **{f"{m}_pct": 100 * float(curve[-1][m]) for m in METRICS},
            }
    if len(initial) != 1:
        raise ValueError(f"Unmatched initialization or budgets for {dataset} seed {seed}")
    return records


def summarize(root: Path, datasets, seeds, output: Path):
    individual, summary, effects = [], [], []
    for dataset in datasets:
        by_seed = {seed: _read_seed(root, dataset, seed) for seed in seeds}
        for records in by_seed.values():
            individual.extend(records.values())
        if len({row["round"] for records in by_seed.values() for row in records.values()}) != 1:
            raise ValueError(f"Different training horizons for {dataset}")
        for key, first in by_seed[seeds[0]].items():
            row = dict(dataset=dataset, sampling=first["sampling"], encoder=first["encoder"],
                       round=first["round"], seeds=len(by_seed))
            for metric in (*METRICS, "coverage"):
                stats = _stats([run[key][f"{metric}_pct"] for run in by_seed.values()], "pct")
                row.update({f"{metric}_{k}": v for k, v in stats.items()})
            summary.append(row)
        for contrast, (left, right) in CONTRASTS.items():
            for metric in METRICS:
                column = f"{metric}_pct"
                deltas = {f"seed_{s}_pp": r[left][column] - r[right][column] for s, r in by_seed.items()}
                effects.append(dict(dataset=dataset, contrast=contrast, metric=metric, **deltas,
                                    **_stats(list(deltas.values()), "pp")))
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "seed_results.csv", individual)
    _write(output / "summary.csv", summary)
    _write(output / "paired_effects.csv", effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dataset", action="append", choices=dataset_names())
    parser.add_argument("--seed", action="append", type=int, choices=SEEDS)
    args = parser.parse_args()
    names = args.dataset or [name for name in dataset_names() if (args.results_root / name).is_dir()]
    if not names:
        parser.error("no ablation datasets in --results-root")
    summarize(args.results_root, names, args.seed or SEEDS, args.output_root or args.results_root)
