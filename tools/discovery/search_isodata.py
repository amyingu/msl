"""Development-only ISODATA threshold search runner."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from MSL.config.paths import discovery_unit_root, partition_unit_root
from MSL.discovery.fingerprints import read_fingerprint_csv
from MSL.discovery.search.isodata import search_isodata_thresholds

FORMAL_UNITS = {
    "uci_har": tuple(f"repeat_{i:02d}" for i in range(1, 6)),
    "mhealth": tuple(f"fold_{i:02d}" for i in range(1, 6)),
    "pamap2": tuple(f"fold_{i:02d}" for i in range(1, 9)),
    "iemocap": tuple(f"fold_{i:02d}" for i in range(1, 6)),
}


def formal_units(dataset: str) -> tuple[str, ...]:
    try:
        return FORMAL_UNITS[str(dataset)]
    except KeyError as exc:
        raise ValueError(f"Unsupported dataset: {dataset}") from exc


def _check_unique(values: list[str], label: str) -> None:
    duplicates = sorted({value for value in values if values.count(value) > 1})
    if duplicates:
        raise ValueError(f"Duplicate {label}: {duplicates}")


def _load_hidden_truth(partition_root: Path) -> dict[str, int]:
    path = partition_root / "true-modality.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage-1 truth artifact: {path}")
    truth: dict[str, int] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or set(rows[0]) != {"client_id", "true_modality_id", "true_modality_name"}:
        raise ValueError(f"true-modality.csv must have exactly client_id,true_modality_id,true_modality_name columns: {path}")
    for row in rows:
        client_id = str(row["client_id"])
        if client_id in truth:
            raise ValueError(f"Duplicate Stage-1 client_id in {path}: {client_id}")
        truth[client_id] = int(row["true_modality_id"])
    return truth


def load_search_inputs(dataset: str, clients_per_modality: int, results_root: str | Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    missing_units = []
    loaded: list[tuple[str, list[str], np.ndarray]] = []
    for unit in formal_units(dataset):
        fp_path = (
            discovery_unit_root(results_root, dataset, clients_per_modality, unit)
            / "fingerprints"
            / "standardized.csv"
        )
        if not fp_path.exists():
            missing_units.append(unit)
            continue
        client_ids, matrix, _ = read_fingerprint_csv(fp_path)
        _check_unique(client_ids, f"fingerprint client_id in {fp_path}")
        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"Non-finite standardized fingerprint values in {fp_path}")
        loaded.append((unit, client_ids, matrix))
    if missing_units:
        raise FileNotFoundError(
            "Missing standardized fingerprints for formal units: "
            + ", ".join(missing_units)
        )

    unit_matrices = []
    unit_hidden_labels = []
    for unit, client_ids, matrix in loaded:
        partition_root = partition_unit_root(results_root, dataset, clients_per_modality, unit)
        truth = _load_hidden_truth(partition_root)
        fingerprint_set = set(client_ids)
        truth_set = set(truth)
        if fingerprint_set != truth_set:
            missing_truth = sorted(fingerprint_set - truth_set)
            missing_fingerprints = sorted(truth_set - fingerprint_set)
            raise ValueError(
                f"Client ID mismatch for {dataset} {unit}: "
                f"missing_truth={missing_truth}, missing_fingerprints={missing_fingerprints}"
            )
        unit_matrices.append(matrix)
        unit_hidden_labels.append(np.asarray([truth[client_id] for client_id in client_ids], dtype=int))
    return unit_matrices, unit_hidden_labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run development-only ISODATA threshold search.")
    parser.add_argument("--dataset", required=True, choices=sorted(FORMAL_UNITS))
    parser.add_argument("--clients-per-modality", required=True, type=int)
    parser.add_argument("--results-root", default="results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    unit_matrices, unit_hidden_labels = load_search_inputs(
        dataset=args.dataset,
        clients_per_modality=args.clients_per_modality,
        results_root=args.results_root,
    )
    selected = search_isodata_thresholds(
        dataset=args.dataset,
        unit_matrices=unit_matrices,
        unit_hidden_labels=unit_hidden_labels,
        clients_per_modality=args.clients_per_modality,
        development_units=formal_units(args.dataset),
    )
    print(
        "Development-only ISODATA search complete: "
        f"output=local/development/discovery_search/{args.dataset} "
        f"split={selected['split_std_threshold']} "
        f"merge={selected['merge_center_distance_threshold']} "
        f"gamma={selected['split_gamma']}"
    )


if __name__ == "__main__":
    main()
