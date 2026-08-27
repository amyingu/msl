"""Dataset-level Stage 3 result aggregation."""

from __future__ import annotations

import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from MSL.config.paths import training_unit_root

TARGET_RATIOS = (0.60, 0.75, 0.90)
TARGET_METRIC = "macro_f1"
TARGET_DEFINITION = "per_unit_oracle_final_ratio"

FORMAL_UNITS = {
    "uci_har": tuple(f"repeat_{index:02d}" for index in range(1, 6)),
    "mhealth": tuple(f"fold_{index:02d}" for index in range(1, 6)),
    "pamap2": tuple(f"fold_{index:02d}" for index in range(1, 9)),
    "iemocap": tuple(f"fold_{index:02d}" for index in range(1, 6)),
}

FINAL_METRIC_FIELDS = [
    "condition", "fusion", "clients_per_round", "n_units",
    "accuracy_mean", "accuracy_std",
    "macro_f1_mean", "macro_f1_std",
    "weighted_f1_mean", "weighted_f1_std",
]
CONVERGENCE_FIELDS = [
    "round", "condition", "fusion", "clients_per_round", "n_units",
    "accuracy_mean", "accuracy_std",
    "macro_f1_mean", "macro_f1_std",
    "weighted_f1_mean", "weighted_f1_std",
    "training_time_mean", "training_time_std",
]
TARGET_PER_UNIT_FIELDS = [
    "unit", "condition", "fusion", "clients_per_round", "target_ratio",
    "oracle_final_macro_f1", "target_value", "target_reached",
    "first_round", "training_time_seconds",
]
TARGET_SUMMARY_FIELDS = [
    "condition", "fusion", "clients_per_round", "target_ratio",
    "n_units", "n_reached", "reach_rate",
    "round_mean", "round_std", "round_median",
    "training_time_mean", "training_time_std", "training_time_median",
]
COVERAGE_FIELDS = [
    "condition", "fusion", "clients_per_round", "n_units",
    "mean_true_modality_coverage_mean", "mean_true_modality_coverage_std",
    "full_true_modality_coverage_rate_mean", "full_true_modality_coverage_rate_std",
    "mean_scheduler_group_coverage_mean", "mean_scheduler_group_coverage_std",
    "successful_steps_mean", "successful_steps_std",
    "skipped_steps_mean", "skipped_steps_std",
]


def aggregate_final_metrics(paths: list[str | Path]) -> dict:
    rows = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    out = {"n_units": len(rows)}
    for metric in ("accuracy", "macro_f1", "weighted_f1"):
        values = [float(row[metric]) for row in rows if row.get(metric) is not None]
        out[f"{metric}_mean"] = None if not values else float(statistics.mean(values))
        out[f"{metric}_std"] = None if not values else float(statistics.pstdev(values))
    return out


def aggregate_dataset_results(
    *,
    dataset: str,
    clients_per_modality: int,
    fusion: str,
    clients_per_round: int,
    results_root: str | Path = "results",
    conditions: list[str] | None = None,
    experiment_name: str | None = None,
    allow_incomplete: bool = False,
) -> dict:
    dataset = str(dataset)
    expected_units = list(FORMAL_UNITS[dataset])
    conditions = list(conditions or ["random", "ours_isodata", "oracle"])
    experiment_name = experiment_name or f"scheduler_comparison_{fusion}_B{int(clients_per_round)}"
    out_dir = Path(results_root) / "training" / dataset / f"clients_per_modality_{int(clients_per_modality)}" / "_aggregate" / experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = _collect_runs(
        dataset=dataset,
        clients_per_modality=clients_per_modality,
        fusion=fusion,
        clients_per_round=clients_per_round,
        results_root=results_root,
        conditions=conditions,
        expected_units=expected_units,
        allow_incomplete=allow_incomplete,
    )
    final_rows = _final_metric_rows(runs, fusion, clients_per_round, conditions)
    convergence_rows = _convergence_rows(runs, fusion, clients_per_round, conditions)
    target_rows = _target_per_unit_rows(runs, fusion, clients_per_round, conditions)
    target_summary_rows = _target_summary_rows(target_rows, fusion, clients_per_round, conditions)
    coverage_rows = _coverage_rows(runs, fusion, clients_per_round, conditions)
    manifest = {
        "dataset": dataset,
        "clients_per_modality": int(clients_per_modality),
        "fusion": str(fusion),
        "clients_per_round": int(clients_per_round),
        "conditions": conditions,
        "expected_units": expected_units,
        "found_units": sorted({run["unit"] for run in runs}),
        "missing_units": _missing_units(runs, expected_units, conditions),
        "target_ratios": [float(value) for value in TARGET_RATIOS],
        "target_metric": TARGET_METRIC,
        "target_definition": TARGET_DEFINITION,
        "aggregation_timestamp": datetime.now(timezone.utc).isoformat(),
    }

    _write_csv(out_dir / "final_metrics_summary.csv", final_rows, FINAL_METRIC_FIELDS)
    _write_csv(out_dir / "convergence_summary.csv", convergence_rows, CONVERGENCE_FIELDS)
    _write_csv(out_dir / "target_per_unit.csv", target_rows, TARGET_PER_UNIT_FIELDS)
    _write_csv(out_dir / "target_summary.csv", target_summary_rows, TARGET_SUMMARY_FIELDS)
    _write_csv(out_dir / "coverage_summary.csv", coverage_rows, COVERAGE_FIELDS)
    (out_dir / "aggregate_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return {"output_dir": str(out_dir), "manifest": manifest}


def _collect_runs(*, dataset, clients_per_modality, fusion, clients_per_round, results_root, conditions, expected_units, allow_incomplete):
    runs = []
    missing = []
    for unit in expected_units:
        for condition in conditions:
            root = training_unit_root(results_root, dataset, clients_per_modality, unit) / condition / str(fusion) / "seed_101"
            required = [root / "metrics_final.json", root / "convergence.csv", root / "run_summary.json", root / "posthoc_coverage.csv"]
            absent = [str(path) for path in required if not path.exists()]
            if absent:
                missing.append({"unit": unit, "condition": condition, "missing": absent})
                continue
            final = json.loads((root / "metrics_final.json").read_text(encoding="utf-8"))
            if int(final.get("round", -1)) != 200 or final.get("training_completed") is not True:
                raise ValueError(f"formal aggregation requires round=200 and training_completed=true: {root / 'metrics_final.json'}")
            if int(final.get("clients_per_round")) != int(clients_per_round):
                raise ValueError(f"clients_per_round mismatch: {root / 'metrics_final.json'}")
            runs.append({
                "unit": unit,
                "condition": condition,
                "root": root,
                "final": final,
                "summary": json.loads((root / "run_summary.json").read_text(encoding="utf-8")),
                "curve": _read_csv(root / "convergence.csv"),
                "coverage": _read_csv(root / "posthoc_coverage.csv"),
            })
    if missing and not allow_incomplete:
        raise FileNotFoundError(f"missing formal Stage3 units: {missing[:3]}")
    return runs


def _missing_units(runs, expected_units, conditions):
    found = {(run["unit"], run["condition"]) for run in runs}
    return [{"unit": unit, "condition": condition} for unit in expected_units for condition in conditions if (unit, condition) not in found]


def _final_metric_rows(runs, fusion, clients_per_round, conditions):
    rows = []
    for condition in conditions:
        group = [run for run in runs if run["condition"] == condition]
        row = {"condition": condition, "fusion": fusion, "clients_per_round": int(clients_per_round), "n_units": len(group)}
        for metric in ("accuracy", "macro_f1", "weighted_f1"):
            values = [float(run["final"][metric]) for run in group]
            row[f"{metric}_mean"] = _mean(values)
            row[f"{metric}_std"] = _std(values)
        rows.append(row)
    return rows


def _convergence_rows(runs, fusion, clients_per_round, conditions):
    rows = []
    for condition in conditions:
        group = [run for run in runs if run["condition"] == condition]
        rounds = sorted({int(row["round"]) for run in group for row in run["curve"]})
        for round_index in rounds:
            at_round = [row for run in group for row in run["curve"] if int(row["round"]) == round_index]
            out = {"round": round_index, "condition": condition, "fusion": fusion, "clients_per_round": int(clients_per_round), "n_units": len(at_round)}
            for metric in ("accuracy", "macro_f1", "weighted_f1"):
                values = [float(row[metric]) for row in at_round]
                out[f"{metric}_mean"] = _mean(values)
                out[f"{metric}_std"] = _std(values)
            times = [float(row["cumulative_training_seconds"]) for row in at_round]
            out["training_time_mean"] = _mean(times)
            out["training_time_std"] = _std(times)
            rows.append(out)
    return rows


def _target_per_unit_rows(runs, fusion, clients_per_round, conditions):
    rows = []
    by_unit_condition = {(run["unit"], run["condition"]): run for run in runs}
    for unit in sorted({run["unit"] for run in runs}):
        oracle = by_unit_condition.get((unit, "oracle"))
        if oracle is None:
            continue
        oracle_final = float(oracle["final"]["macro_f1"])
        for condition in conditions:
            run = by_unit_condition.get((unit, condition))
            if run is None:
                continue
            ordered = sorted(run["curve"], key=lambda row: int(row["round"]))
            for ratio in TARGET_RATIOS:
                target = float(ratio) * oracle_final
                hit = next((row for row in ordered if float(row["macro_f1"]) >= target), None)
                rows.append({
                    "unit": unit,
                    "condition": condition,
                    "fusion": fusion,
                    "clients_per_round": int(clients_per_round),
                    "target_ratio": float(ratio),
                    "oracle_final_macro_f1": oracle_final,
                    "target_value": target,
                    "target_reached": hit is not None,
                    "first_round": None if hit is None else int(hit["round"]),
                    "training_time_seconds": None if hit is None else float(hit["cumulative_training_seconds"]),
                })
    return rows


def _target_summary_rows(target_rows, fusion, clients_per_round, conditions):
    rows = []
    for condition in conditions:
        for ratio in TARGET_RATIOS:
            group = [row for row in target_rows if row["condition"] == condition and float(row["target_ratio"]) == float(ratio)]
            reached = [row for row in group if row["target_reached"] is True or str(row["target_reached"]).lower() == "true"]
            rounds = [float(row["first_round"]) for row in reached]
            times = [float(row["training_time_seconds"]) for row in reached]
            rows.append({
                "condition": condition,
                "fusion": fusion,
                "clients_per_round": int(clients_per_round),
                "target_ratio": float(ratio),
                "n_units": len(group),
                "n_reached": len(reached),
                "reach_rate": None if not group else len(reached) / len(group),
                "round_mean": _mean(rounds),
                "round_std": _std(rounds),
                "round_median": _median(rounds),
                "training_time_mean": _mean(times),
                "training_time_std": _std(times),
                "training_time_median": _median(times),
            })
    return rows


def _coverage_rows(runs, fusion, clients_per_round, conditions):
    rows = []
    for condition in conditions:
        group = [run for run in runs if run["condition"] == condition]
        out = {"condition": condition, "fusion": fusion, "clients_per_round": int(clients_per_round), "n_units": len(group)}
        metrics = (
            ("mean_true_modality_coverage", "mean_true_modality_coverage"),
            ("full_true_modality_coverage_rate", "full_true_modality_coverage_rate"),
            ("mean_scheduler_group_coverage", "mean_scheduler_group_coverage"),
            ("successful_steps", "successful_training_steps"),
            ("skipped_steps", "skipped_training_steps"),
        )
        for prefix, key in metrics:
            values = [float(run["summary"].get(key, 0.0)) for run in group]
            out[f"{prefix}_mean"] = _mean(values)
            out[f"{prefix}_std"] = _std(values)
        rows.append(out)
    return rows


def _read_csv(path: str | Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: str | Path, rows: list[dict], fields: list[str]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _mean(values):
    return None if not values else float(statistics.mean(values))


def _std(values):
    return None if not values else float(statistics.pstdev(values))


def _median(values):
    return None if not values else float(statistics.median(values))
