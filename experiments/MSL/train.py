"""Active MSL training CLI wrapper with Phase 1 formal method choices."""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.training.config import FORMAL_TRAINING_METHODS
from MSL.partition.results import DATASETS, PROTOCOL_VERSION, TRAINING_POPULATIONS, discovery_method_root, training_leaf_root
from MSL.partition.utils import partition_result_root

FORMAL_METHODS = FORMAL_TRAINING_METHODS
METHOD_MAP = {
    "kmeans_2": "kmeans2",
    "kmeans_3": "kmeans3",
    "kmeans_4": "kmeans4",
    "kmeans_5": "kmeans5",
}
compatibility_source = None


def _discovery_source(dataset: str, method: str, results_root: str) -> str | None:
    if method == "randomsl":
        return None
    discovery_method = "isodata" if method == "ours" else method
    return str(discovery_method_root(dataset, discovery_method, results_root))


def dry_run_provenance(method: str, datasets: list[str], population: str, results_root: str) -> dict:
    paths = {}
    for dataset in datasets:
        partition_source = str(partition_result_root(dataset, results_root))
        paths[dataset] = {
            "partition_source": partition_source,
            "discovery_source": _discovery_source(dataset, method, results_root),
            "training_output_root": str(training_leaf_root(dataset, population, method, "fold_00", "seed_42", results_root)),
            "manifest": {
                "dataset": dataset,
                "stage": "training",
                "method": method,
                "population": population,
                "protocol_version": PROTOCOL_VERSION,
                "partition_source": partition_source,
                "discovery_source": _discovery_source(dataset, method, results_root),
            },
        }
    return {
        "status": "dry_run_passed",
        "method": method,
        "population": population,
        "results_root": results_root,
        "paths": paths,
    }


def _metric(record: dict, name: str):
    if name in record and record.get(name) is not None:
        return record.get(name)
    metrics = record.get("metrics") or {}
    if name == "accuracy":
        return metrics.get("test_accuracy")
    if name == "macro_f1":
        return metrics.get("test_macro_f1")
    if name == "final_loss":
        return metrics.get("test_loss")
    return metrics.get(name)


def _flat_values(rows, name: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(name)
        if isinstance(value, list):
            values.extend(float(item) for item in value if item is not None)
        elif value is not None:
            values.append(float(value))
    return values


def aggregate(records: list[dict]) -> dict:
    groups = {}
    for record in records:
        key = (record.get("dataset"), record.get("method"))
        groups.setdefault(key, []).append(record)
    out = {}
    for (dataset, method), rows in groups.items():
        success = [row for row in rows if row.get("status") == "success"]
        item = {"count": len(success), "failed": len(rows) - len(success)}
        for metric in ["accuracy", "macro_f1", "final_loss", "loss_std"]:
            values = [float(_metric(row, metric)) for row in success if _metric(row, metric) is not None]
            item[f"{metric}_mean"] = float(statistics.mean(values)) if values else None
            item[f"{metric}_std"] = float(statistics.pstdev(values)) if len(values) > 1 else 0.0
        for metric in [
            "modality_coverage_per_round",
            "full_modality_coverage_per_round",
            "normalized_pseudo_yield_per_round",
        ]:
            values = _flat_values(success, metric)
            stem = {
                "modality_coverage_per_round": "modality_coverage",
                "full_modality_coverage_per_round": "modality_full_coverage",
                "normalized_pseudo_yield_per_round": "pseudo_yield",
            }[metric]
            item[f"{stem}_mean"] = float(statistics.mean(values)) if values else None
            item[f"{stem}_std"] = float(statistics.pstdev(values)) if len(values) > 1 else 0.0
        for out_metric, source_metric in {
            "FMC": "modality_full_coverage_rate",
            "EUR": "local_step_binding_success_rate",
        }.items():
            values = [
                float(_metric(row, source_metric))
                for row in success
                if _metric(row, source_metric) is not None
            ]
            item[f"{out_metric}_mean"] = float(statistics.mean(values)) if values else None
            item[f"{out_metric}_std"] = float(statistics.pstdev(values)) if len(values) > 1 else 0.0
        item["repair_rate"] = float(
            sum(1 for row in success if row.get("feasibility_repair_applied") is True) / max(1, len(success))
        )
        out[f"{dataset}_{method}"] = item
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--method", choices=FORMAL_METHODS, required=True)
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument("--population-setting", choices=TRAINING_POPULATIONS, default="clients_per_modality_10")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--dry-run", action="store_true")
    known, rest = parser.parse_known_args(argv)
    method = METHOD_MAP.get(known.method, known.method)
    if known.dry_run:
        datasets = list(known.dataset or DATASETS)
        return {
            **dry_run_provenance(known.method, datasets, known.population_setting, known.results_root),
            "runtime_method": method,
            "remaining_args": rest,
        }
    raise SystemExit("Phase 2 train.py is a normalized entrypoint skeleton; formal training is not run in cleanup.")


if __name__ == "__main__":
    main()
