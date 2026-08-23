# Dataset-specific nested calibration for canonical-style C1 ISODATA.
import argparse
import csv
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.discovery import standardize_features  # noqa: E402
from MSL.discovery.isodata import (  # noqa: E402
    FINGERPRINT_NAME,
    CanonicalISODATAParams,
    canonical_isodata,
    canonical_semantics,
)
from MSL.discovery.metrics import discovery_metrics  # noqa: E402
from MSL.partition.protocol import DATASET_PROTOCOLS, FORMAL_SEEDS  # noqa: E402
from MSL.partition.results import PROTOCOL_VERSION, discovery_calibration_root, discovery_fingerprint_root  # noqa: E402


DEFAULT_SOURCE_ROOT = ROOT / "results"
DEFAULT_OUTPUT_ROOT = ROOT / "results"
DATASETS = ("uci_har", "mhealth", "pamap2", "iemocap")
DEFAULT_GRID_SIZE = 9
AUTO_KMEANS_EXACT = 21 / 23
SIMPLIFIED_NESTED_EXACT = 18 / 23


def formal_run_grid(dataset: str) -> list[tuple[int | None, int]]:
    protocol = DATASET_PROTOCOLS[str(dataset)]
    fold_count = protocol.get("fold_count")
    if fold_count is None:
        return [(None, int(seed)) for seed in FORMAL_SEEDS]
    return [(fold, 42) for fold in range(1, int(fold_count) + 1)]


@dataclass(frozen=True)
class Unit:
    dataset: str
    fold: int | None
    seed: int
    fp_path: Path
    x: np.ndarray
    true: np.ndarray

    @property
    def fold_name(self) -> str:
        return "fold_00" if self.fold is None else f"fold_{int(self.fold):02d}"

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.fold_name}/seed_{int(self.seed)}"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_id_from_fingerprint(path: Path) -> tuple[str, int | None, int]:
    seed = int(path.parent.name.split("_")[1])
    fold_name = path.parent.parent.name
    fold = None if fold_name == "fold_00" else int(fold_name.split("_")[1])
    dataset = path.parent.parent.parent.name
    return dataset, fold, seed


def fold_text(fold: int | None) -> str:
    return "" if fold is None else str(int(fold))


def load_client_ids(fp_path: Path) -> list[str]:
    with fp_path.with_name("fingerprint_meta.json").open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    if meta.get("fingerprint_name") != FINGERPRINT_NAME:
        raise ValueError(f"Unexpected fingerprint_name in {fp_path.with_name('fingerprint_meta.json')}: {meta.get('fingerprint_name')!r}")
    return [str(value) for value in meta["client_ids"]]


def client_meta_path(source_root: Path, dataset: str, fold: int | None, seed: int) -> Path:
    dataset_root = source_root / "clients_cache" / dataset
    pattern = f"*seed{int(seed)}" if fold is None else f"*fold{int(fold)}"
    for path in sorted(dataset_root.glob(pattern)):
        meta = path / "client_meta.csv"
        if meta.exists():
            return meta
    raise FileNotFoundError(f"Cannot locate client_meta.csv for dataset={dataset} fold={fold} seed={seed}")


def true_labels_posthoc(source_root: Path, dataset: str, fold: int | None, seed: int, client_ids: list[str]) -> np.ndarray:
    with client_meta_path(source_root, dataset, fold, seed).open("r", newline="", encoding="utf-8") as handle:
        rows = {row["client_id"]: int(row["hidden_modality_id"]) for row in csv.DictReader(handle)}
    return np.asarray([rows[client_id] for client_id in client_ids], dtype=int)


def load_units(source_root: Path, dataset: str) -> list[Unit]:
    units = []
    for fp_path in sorted(discovery_fingerprint_root(dataset, source_root).glob(f"*/*/{FINGERPRINT_NAME}.npy")):
        ds, fold, seed = run_id_from_fingerprint(fp_path)
        raw = np.load(fp_path).astype(np.float32)
        x = standardize_features(raw).astype(np.float32)
        true = true_labels_posthoc(source_root, ds, fold, seed, load_client_ids(fp_path))
        units.append(Unit(ds, fold, seed, fp_path, x, true))
    expected = len(formal_run_grid(dataset))
    if len(units) != expected:
        raise RuntimeError(f"{dataset} expected {expected} frozen units, found {len(units)}")
    return units


def load_fingerprint_only_units(source_root: Path, dataset: str) -> list[Unit]:
    units = []
    for fp_path in sorted(discovery_fingerprint_root(dataset, source_root).glob(f"*/*/{FINGERPRINT_NAME}.npy")):
        ds, fold, seed = run_id_from_fingerprint(fp_path)
        raw = np.load(fp_path).astype(np.float32)
        x = standardize_features(raw).astype(np.float32)
        units.append(Unit(ds, fold, seed, fp_path, x, np.zeros(int(x.shape[0]), dtype=int)))
    expected = len(formal_run_grid(dataset))
    if len(units) != expected:
        raise RuntimeError(f"{dataset} expected {expected} frozen units, found {len(units)}")
    return units


def pairwise_distances(x: np.ndarray) -> np.ndarray:
    if len(x) < 2:
        return np.asarray([], dtype=float)
    diff = x[:, None, :] - x[None, :, :]
    mat = np.linalg.norm(diff, axis=-1)
    return mat[np.triu_indices(len(x), k=1)].astype(float)


def build_parameter_grid(units: list[Unit], grid_size: int) -> tuple[list[dict], dict]:
    if int(grid_size) < 2:
        raise ValueError("grid_size must be >= 2")
    feature_stds = np.concatenate([unit.x.std(axis=0).astype(float) for unit in units])
    distances = np.concatenate([pairwise_distances(unit.x) for unit in units])
    split_low = max(0.02, float(np.percentile(feature_stds, 5)) * 0.5)
    split_high = max(split_low + 1e-6, float(np.percentile(feature_stds, 95)) * 1.5)
    merge_low = max(0.0, float(np.percentile(distances, 5)) * 0.25)
    merge_high = max(merge_low + 1e-6, float(np.percentile(distances, 75)) * 1.25)
    split_values = np.linspace(split_low, split_high, int(grid_size))
    merge_values = np.linspace(merge_low, merge_high, int(grid_size))
    grid = [
        {
            "grid_i": int(i),
            "grid_j": int(j),
            "split_std_threshold": float(split),
            "merge_center_distance_threshold": float(merge),
        }
        for i, split in enumerate(split_values)
        for j, merge in enumerate(merge_values)
    ]
    definition = {
        "grid_size": int(grid_size),
        "grid_points": int(len(grid)),
        "construction_rule": "regular linear grid from development-only unlabeled standardized fingerprint geometry",
        "labels_used_for_grid_construction": False,
        "split_std_threshold": {
            "low": split_low,
            "high": split_high,
            "basis": "0.5*p05 to 1.5*p95 of per-feature std values across development units",
            "values": [float(v) for v in split_values],
        },
        "merge_center_distance_threshold": {
            "low": merge_low,
            "high": merge_high,
            "basis": "0.25*p05 to 1.25*p75 of pairwise client distances across development units",
            "values": [float(v) for v in merge_values],
        },
    }
    return grid, definition


def frozen_params(split: float, merge: float) -> CanonicalISODATAParams:
    defaults = CanonicalISODATAParams()
    return CanonicalISODATAParams(
        initial_clusters=1,
        min_cluster_size=2,
        max_iter=20,
        q_max=8,
        split_std_threshold=float(split),
        merge_center_distance_threshold=float(merge),
        split_gamma=float(defaults.split_gamma),
        p_max=int(defaults.p_max),
        schedule=str(defaults.schedule),
        bootstrap_min_clusters=2,
        random_state=int(defaults.random_state),
    )


def structural_parameter_metadata() -> dict:
    params = frozen_params(0.0, 0.0)
    return {
        "initial_clusters": int(params.initial_clusters),
        "bootstrap_min_clusters": int(params.bootstrap_min_clusters),
        "bootstrap_is_true_q_hint": False,
        "bootstrap_is_universal_multimodal_lower_bound": True,
        "q_max": int(params.q_max),
        "min_cluster_size": int(params.min_cluster_size),
        "max_iter": int(params.max_iter),
        "p_max": int(params.p_max),
        "split_gamma": float(params.split_gamma),
        "schedule": str(params.schedule),
        "q_max_role": "safety_cap_only",
        "calibrated_parameters": ["split_std_threshold", "merge_center_distance_threshold"],
    }


def exact_partition(metrics: dict) -> bool:
    return bool(
        int(metrics["estimated_Q"]) == int(metrics["true_Q"])
        and abs(float(metrics["ARI"]) - 1.0) < 1e-12
        and abs(float(metrics["NMI"]) - 1.0) < 1e-12
        and abs(float(metrics["hungarian_ACC"]) - 1.0) < 1e-12
    )


def split_merge_history(meta: dict) -> tuple[str, str]:
    split_history = []
    merge_history = []
    for step in meta.get("trace", []):
        if step.get("split", {}).get("accepted"):
            split_history.append(
                {
                    "iteration": int(step["iteration"]),
                    "estimated_Q": int(step["estimated_Q"]),
                    "chosen": step["split"].get("chosen"),
                }
            )
        if step.get("merge", {}).get("accepted"):
            merge_history.append(
                {
                    "iteration": int(step["iteration"]),
                    "estimated_Q": int(step["estimated_Q"]),
                    "accepted_merges": step["merge"].get("accepted_merges", []),
                }
            )
    return json.dumps(split_history, sort_keys=True), json.dumps(merge_history, sort_keys=True)


def evaluate_unit(unit: Unit, split: float, merge: float) -> dict:
    pred, meta = canonical_isodata(unit.x, frozen_params(split, merge))
    metrics = discovery_metrics(unit.true, pred)
    exact = exact_partition(metrics)
    split_history, merge_history = split_merge_history(meta)
    return {
        "Q_hat": int(metrics["estimated_Q"]),
        "heldout_Q_hat": int(metrics["estimated_Q"]),
        "true_Q_posthoc": int(metrics["true_Q"]),
        "heldout_true_Q_posthoc": int(metrics["true_Q"]),
        "abs_Q_error": int(metrics["abs_Q_error"]),
        "ARI": float(metrics["ARI"]),
        "heldout_ARI": float(metrics["ARI"]),
        "NMI": float(metrics["NMI"]),
        "heldout_NMI": float(metrics["NMI"]),
        "Hungarian_ACC": float(metrics["hungarian_ACC"]),
        "heldout_Hungarian_ACC": float(metrics["hungarian_ACC"]),
        "exact_partition": exact,
        "heldout_exact_partition": exact,
        "iterations": int(meta["iterations"]),
        "final_cluster_sizes": json.dumps(meta["final_cluster_sizes"], sort_keys=True),
        "hit_q_max": bool(meta["hit_q_max"]),
        "hit_max_iter": bool(meta["hit_max_iter"]),
        "split_history": split_history,
        "merge_history": merge_history,
    }


def neighborhood_stability(rows: list[dict]) -> dict[tuple[int, int], float]:
    by_coord = {(int(row["grid_i"]), int(row["grid_j"])): row for row in rows}
    out = {}
    for (i, j), row in by_coord.items():
        neighbors = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                other = by_coord.get((i + di, j + dj))
                if other is not None:
                    neighbors.append(float(other["mean_exact_partition"]))
        out[(i, j)] = float(np.mean(neighbors)) if neighbors else 0.0
    return out


def select_parameter(dev_rows: list[dict]) -> dict:
    stability = neighborhood_stability(dev_rows)
    enriched = []
    for row in dev_rows:
        item = dict(row)
        item["local_grid_neighborhood_stability"] = stability[(int(row["grid_i"]), int(row["grid_j"]))]
        enriched.append(item)
    return max(
        enriched,
        key=lambda row: (
            float(row["mean_exact_partition"]),
            float(row["mean_q_accuracy"]),
            float(row["mean_ARI"]),
            float(row["local_grid_neighborhood_stability"]),
            -float(row["split_std_threshold"]),
            -float(row["merge_center_distance_threshold"]),
        ),
    )


def outer_splits(units: list[Unit]) -> list[tuple[Unit, list[Unit], str]]:
    splits = []
    for heldout in units:
        dev = [unit for unit in units if unit.key != heldout.key]
        protocol = (
            "UCI-HAR official-training-subject-only calibration over repeated formal training-side seeds"
            if heldout.fold is None
            else "leave-one-formal-fold-out nested calibration"
        )
        splits.append((heldout, dev, protocol))
    return splits


def calibration_basis(dataset: str) -> dict:
    if dataset == "uci_har":
        return {
            "calibration_basis": "official-training-side client fingerprints from repeated formal seeds",
            "official_test_subjects_used_for_parameter_selection": False,
        }
    return {
        "calibration_basis": "fold-excluded formal development folds",
        "official_test_subjects_used_for_parameter_selection": False,
    }


def run_dataset(dataset: str, source_root: Path, output_root: Path, grid_size: int, dry_run: bool = False) -> dict:
    start = time.perf_counter()
    units = load_fingerprint_only_units(source_root, dataset) if dry_run else load_units(source_root, dataset)
    grid_preview, preview_definition = build_parameter_grid(units[:-1] or units, grid_size)
    if dry_run:
        payload = {
            "dataset": dataset,
            "status": "dry_run_passed",
            "formal_units": [unit.key for unit in units],
            "grid_points": int(len(grid_preview)),
            "example_grid_definition": preview_definition,
            "frozen_structural_parameters": structural_parameter_metadata(),
            "canonical_semantics": canonical_semantics(),
            "calibration_protocol": outer_splits(units)[0][2],
            "heldout_labels_used_for_calibration": False,
            **calibration_basis(dataset),
        }
        write_json(discovery_calibration_root(dataset, output_root) / "dry_run.json", payload)
        return payload

    landscapes = []
    selected_rows = []
    heldout_rows = []
    grid_definitions = {}
    leakage_rows = []
    for heldout, dev_units, protocol in outer_splits(units):
        grid, grid_definition = build_parameter_grid(dev_units, grid_size)
        grid_definitions[heldout.key] = grid_definition
        dev_summary_rows = []
        for param in grid:
            per_dev = []
            for dev in dev_units:
                result = evaluate_unit(dev, param["split_std_threshold"], param["merge_center_distance_threshold"])
                per_dev.append(result)
                landscapes.append(
                    {
                        "dataset": dataset,
                        "heldout_unit": heldout.key,
                        "development_unit": dev.key,
                        **param,
                        "Q_hat": result["Q_hat"],
                        "true_Q_posthoc": result["true_Q_posthoc"],
                        "abs_Q_error": result["abs_Q_error"],
                        "ARI": result["ARI"],
                        "NMI": result["NMI"],
                        "Hungarian_ACC": result["Hungarian_ACC"],
                        "exact_partition": result["exact_partition"],
                        "iterations": result["iterations"],
                        "hit_q_max": result["hit_q_max"],
                        "hit_max_iter": result["hit_max_iter"],
                        "final_cluster_sizes": result["final_cluster_sizes"],
                    }
                )
            dev_summary_rows.append(
                {
                    **param,
                    "development_units": int(len(dev_units)),
                    "mean_exact_partition": float(np.mean([row["exact_partition"] for row in per_dev])),
                    "mean_q_accuracy": float(np.mean([int(row["abs_Q_error"]) == 0 for row in per_dev])),
                    "mean_ARI": float(np.mean([float(row["ARI"]) for row in per_dev])),
                    "mean_NMI": float(np.mean([float(row["NMI"]) for row in per_dev])),
                    "mean_Hungarian_ACC": float(np.mean([float(row["Hungarian_ACC"]) for row in per_dev])),
                }
            )
        selected = select_parameter(dev_summary_rows)
        heldout_result = evaluate_unit(heldout, selected["split_std_threshold"], selected["merge_center_distance_threshold"])
        selected_rows.append(
            {
                "dataset": dataset,
                "heldout_fold": fold_text(heldout.fold),
                "heldout_seed": int(heldout.seed),
                "heldout_unit": heldout.key,
                "development_units": json.dumps([unit.key for unit in dev_units], sort_keys=True),
                "selected_split_threshold": float(selected["split_std_threshold"]),
                "selected_merge_threshold": float(selected["merge_center_distance_threshold"]),
                "development_exact_rate": float(selected["mean_exact_partition"]),
                "development_Q_accuracy": float(selected["mean_q_accuracy"]),
                "development_ARI": float(selected["mean_ARI"]),
                "local_grid_neighborhood_stability": float(selected["local_grid_neighborhood_stability"]),
                "calibration_protocol": protocol,
                **calibration_basis(dataset),
            }
        )
        heldout_rows.append(
            {
                "dataset": dataset,
                "outer_fold": fold_text(heldout.fold),
                "outer_unit": heldout.key,
                "seed": int(heldout.seed),
                "selected_split_threshold": float(selected["split_std_threshold"]),
                "selected_merge_threshold": float(selected["merge_center_distance_threshold"]),
                "development_exact_rate": float(selected["mean_exact_partition"]),
                "development_Q_accuracy": float(selected["mean_q_accuracy"]),
                "development_ARI": float(selected["mean_ARI"]),
                **heldout_result,
            }
        )
        leakage_rows.append(
            {
                "dataset": dataset,
                "heldout_unit": heldout.key,
                "heldout_excluded_from_development": heldout.key not in {unit.key for unit in dev_units},
                "heldout_labels_used_for_calibration": False,
                "development_units": json.dumps([unit.key for unit in dev_units], sort_keys=True),
                "true_labels_usage": "development labels only score grid candidates; held-out labels only after clustering predictions are fixed",
                "bootstrap_is_true_q_hint": False,
                "bootstrap_is_universal_multimodal_lower_bound": True,
                **calibration_basis(dataset),
            }
        )

    summary = summarize_dataset(dataset, heldout_rows, selected_rows, landscapes, time.perf_counter() - start)
    write_dataset_artifacts(discovery_calibration_root(dataset, output_root), summary, grid_definitions, selected_rows, landscapes, heldout_rows, leakage_rows)
    return summary


def summarize_dataset(dataset: str, heldout_rows: list[dict], selected_rows: list[dict], landscapes: list[dict], runtime: float) -> dict:
    split_values = [float(row["selected_split_threshold"]) for row in selected_rows]
    merge_values = [float(row["selected_merge_threshold"]) for row in selected_rows]
    exact_values = [bool(row["heldout_exact_partition"]) for row in heldout_rows]
    q_values = [int(row["abs_Q_error"]) == 0 for row in heldout_rows]
    stable = bool(
        split_values
        and merge_values
        and (max(split_values) - min(split_values)) <= max(1e-12, 0.5 * np.median(split_values))
        and (max(merge_values) - min(merge_values)) <= max(1e-12, 0.5 * np.median(merge_values))
    )
    high_region = Counter()
    for row in landscapes:
        if bool(row["exact_partition"]):
            high_region[(float(row["split_std_threshold"]), float(row["merge_center_distance_threshold"]))] += 1
    return {
        "dataset": dataset,
        "outer_units": int(len(heldout_rows)),
        "Q Accuracy": float(np.mean(q_values)) if q_values else None,
        "ARI": float(np.mean([float(row["heldout_ARI"]) for row in heldout_rows])) if heldout_rows else None,
        "NMI": float(np.mean([float(row["heldout_NMI"]) for row in heldout_rows])) if heldout_rows else None,
        "Hungarian ACC": float(np.mean([float(row["heldout_Hungarian_ACC"]) for row in heldout_rows])) if heldout_rows else None,
        "Exact Partition Rate": float(np.mean(exact_values)) if exact_values else None,
        "split_threshold_min": min(split_values) if split_values else None,
        "split_threshold_max": max(split_values) if split_values else None,
        "split_threshold_median": float(np.median(split_values)) if split_values else None,
        "split_threshold_std": float(np.std(split_values)) if split_values else None,
        "merge_threshold_min": min(merge_values) if merge_values else None,
        "merge_threshold_max": max(merge_values) if merge_values else None,
        "merge_threshold_median": float(np.median(merge_values)) if merge_values else None,
        "merge_threshold_std": float(np.std(merge_values)) if merge_values else None,
        "parameters_are_stable_within_dataset": stable,
        "high_performance_region_unique_parameter_count": int(len(high_region)),
        "runtime_seconds": float(runtime),
        **calibration_basis(dataset),
    }


def write_dataset_artifacts(
    output_dir: Path,
    summary: dict,
    grid_definitions: dict,
    selected_rows: list[dict],
    landscapes: list[dict],
    heldout_rows: list[dict],
    leakage_rows: list[dict],
) -> None:
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "grid_definition.json", grid_definitions)
    write_csv(output_dir / "outer_fold_selected_parameters.csv", selected_rows, list(selected_rows[0].keys()))
    write_csv(output_dir / "development_landscape.csv", landscapes, list(landscapes[0].keys()))
    write_csv(output_dir / "heldout_results.csv", heldout_rows, list(heldout_rows[0].keys()))
    write_csv(output_dir / "leakage_audit.csv", leakage_rows, list(leakage_rows[0].keys()))


def comparison_rows(heldout_rows: list[dict]) -> list[dict]:
    q_accuracy = float(np.mean([int(row["abs_Q_error"]) == 0 for row in heldout_rows]))
    exact_rate = float(np.mean([str(row["heldout_exact_partition"]) == "True" for row in heldout_rows]))
    return [
        {
            "Method": "Canonical-style ISODATA nested",
            "Q Accuracy": q_accuracy,
            "Exact Partition Rate": exact_rate,
            "ARI": float(np.mean([float(row["heldout_ARI"]) for row in heldout_rows])),
            "NMI": float(np.mean([float(row["heldout_NMI"]) for row in heldout_rows])),
            "Hungarian ACC": float(np.mean([float(row["heldout_Hungarian_ACC"]) for row in heldout_rows])),
            "semantics": "canonical_style_isodata",
        },
        {
            "Method": "Vanilla Auto-KMeans K=1..8",
            "Q Accuracy": AUTO_KMEANS_EXACT,
            "Exact Partition Rate": AUTO_KMEANS_EXACT,
            "ARI": "",
            "NMI": "",
            "Hungarian ACC": "",
            "semantics": "historical_unknown_q_baseline",
        },
        {
            "Method": "Nested calibrated simplified ISODATA",
            "Q Accuracy": SIMPLIFIED_NESTED_EXACT,
            "Exact Partition Rate": SIMPLIFIED_NESTED_EXACT,
            "ARI": "",
            "NMI": "",
            "Hungarian ACC": "",
            "semantics": "historical_simplified_heuristic",
        },
        {
            "Method": "Known-Q KMeans",
            "Q Accuracy": 1.0,
            "Exact Partition Rate": 1.0,
            "ARI": "",
            "NMI": "",
            "Hungarian ACC": "",
            "semantics": "given_q_diagnostic_upper_bound",
        },
    ]


def aggregate_outputs(output_root: Path) -> dict:
    dataset_summaries = []
    selected_rows = []
    heldout_rows = []
    landscapes = []
    leakage_rows = []
    grid_defs = {}
    for dataset in DATASETS:
        ds_dir = discovery_calibration_root(dataset, output_root)
        summary_path = ds_dir / "summary.json"
        if not summary_path.exists():
            continue
        dataset_summaries.append(json.loads(summary_path.read_text()))
        selected_rows.extend(read_csv(ds_dir / "outer_fold_selected_parameters.csv"))
        heldout_rows.extend(read_csv(ds_dir / "heldout_results.csv"))
        landscapes.extend(read_csv(ds_dir / "development_landscape.csv"))
        leakage_rows.extend(read_csv(ds_dir / "leakage_audit.csv"))
        grid_defs[dataset] = json.loads((ds_dir / "grid_definition.json").read_text())
    if not dataset_summaries:
        raise FileNotFoundError(f"No dataset summaries found under {output_root}")

    parameter_stability = [
        {
            "dataset": row["dataset"],
            "split_threshold_min": row["split_threshold_min"],
            "split_threshold_max": row["split_threshold_max"],
            "split_threshold_median": row["split_threshold_median"],
            "split_threshold_std": row["split_threshold_std"],
            "merge_threshold_min": row["merge_threshold_min"],
            "merge_threshold_max": row["merge_threshold_max"],
            "merge_threshold_median": row["merge_threshold_median"],
            "merge_threshold_std": row["merge_threshold_std"],
            "parameters_are_stable_within_dataset": row["parameters_are_stable_within_dataset"],
            "high_performance_region_unique_parameter_count": row["high_performance_region_unique_parameter_count"],
        }
        for row in dataset_summaries
    ]
    q_accuracy = float(np.mean([int(row["abs_Q_error"]) == 0 for row in heldout_rows]))
    exact_rate = float(np.mean([str(row["heldout_exact_partition"]) == "True" for row in heldout_rows]))
    iemocap04 = next((row for row in heldout_rows if row["dataset"] == "iemocap" and row["outer_fold"] == "4"), None)
    iemocap05 = next((row for row in heldout_rows if row["dataset"] == "iemocap" and row["outer_fold"] == "5"), None)
    leakage_ok = all(str(row["heldout_excluded_from_development"]) == "True" for row in leakage_rows) and all(
        str(row["heldout_labels_used_for_calibration"]) == "False" for row in leakage_rows
    )
    completed_all_datasets = len({row["dataset"] for row in dataset_summaries}) == len(DATASETS)
    stable = all(str(row["parameters_are_stable_within_dataset"]) == "True" for row in parameter_stability)
    comparison = comparison_rows(heldout_rows)
    verdict = {
        "canonical_semantics_used": True,
        "dataset_specific_thresholds": True,
        "heldout_labels_used_for_calibration": False,
        "nested_protocol_valid": bool(leakage_ok and completed_all_datasets),
        "q_accuracy": q_accuracy,
        "exact_partition_rate": exact_rate,
        "beats_simplified_nested_isodata": bool(exact_rate > SIMPLIFIED_NESTED_EXACT),
        "matches_or_beats_auto_kmeans": bool(exact_rate >= AUTO_KMEANS_EXACT),
        "iemocap_fold04_exact": None if iemocap04 is None else str(iemocap04["heldout_exact_partition"]) == "True",
        "iemocap_fold05_exact": None if iemocap05 is None else str(iemocap05["heldout_exact_partition"]) == "True",
        "parameter_regions_stable": bool(stable),
        "canonical_isodata_supported_as_primary_c1_solver": bool(leakage_ok and exact_rate > SIMPLIFIED_NESTED_EXACT and exact_rate >= AUTO_KMEANS_EXACT and stable),
    }
    summary = {
        "experiment": "C1 CANONICAL-STYLE ISODATA DATASET-SPECIFIC NESTED CALIBRATION",
        "machine_verdict": verdict,
        "frozen_structural_parameters": structural_parameter_metadata(),
        "canonical_semantics": canonical_semantics(),
        "datasets": dataset_summaries,
    }
    write_json(output_root / "summary.json", summary)
    write_json(output_root / "grid_definition.json", grid_defs)
    write_csv(output_root / "outer_fold_selected_parameters.csv", selected_rows, list(selected_rows[0].keys()))
    write_csv(output_root / "development_landscape.csv", landscapes, list(landscapes[0].keys()))
    write_csv(output_root / "heldout_results.csv", heldout_rows, list(heldout_rows[0].keys()))
    write_csv(output_root / "dataset_summary.csv", dataset_summaries, list(dataset_summaries[0].keys()))
    write_csv(output_root / "parameter_stability.csv", parameter_stability, list(parameter_stability[0].keys()))
    write_csv(output_root / "comparison.csv", comparison, list(comparison[0].keys()))
    write_json(output_root / "leakage_audit.json", {"status": "passed" if leakage_ok else "failed", "rows": leakage_rows})
    (output_root / "README.md").write_text(
        "# C1 Canonical-style ISODATA Dataset-specific Nested Calibration\n\n"
        "This runner uses only `MSL.discovery.isodata` and frozen `class_centroid_distance` "
        "fingerprints with feature-wise standardization. Only `split_std_threshold` and "
        "`merge_center_distance_threshold` are calibrated. Held-out labels are used only after clustering for "
        "post-hoc metrics.\n\n"
        f"- Q Accuracy: {q_accuracy}\n"
        f"- Exact Partition Rate: {exact_rate}\n"
        f"- Matches or beats Auto-KMeans: {verdict['matches_or_beats_auto_kmeans']}\n",
        encoding="utf-8",
    )
    return summary


def write_dry_run_aggregate(output_root: Path, payloads: list[dict]) -> dict:
    summary = {
        "status": "dry_run_passed",
        "datasets": payloads,
        "frozen_structural_parameters": structural_parameter_metadata(),
        "canonical_semantics": canonical_semantics(),
        "formal_grid_not_executed": True,
    }
    aggregate_root = Path(output_root) / "paper" / "discovery" / "isodata_calibration_dry_run"
    write_json(aggregate_root / "summary.json", summary)
    write_json(aggregate_root / "grid_definition.json", {row["dataset"]: row["example_grid_definition"] for row in payloads})
    write_json(
        aggregate_root / "leakage_audit.json",
        {
            "status": "passed",
            "heldout_labels_used_for_calibration": False,
            "bootstrap_is_true_q_hint": False,
            "bootstrap_is_universal_multimodal_lower_bound": True,
            "dry_run_only": True,
        },
    )
    (aggregate_root / "README.md").write_text(
        "# C1 Canonical-style ISODATA Nested Calibration Dry Run\n\n"
        "Implementation and CLI validation only. Formal dataset-specific grids were not executed.\n",
        encoding="utf-8",
    )
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Dataset-specific nested calibration for canonical-style ISODATA.")
    parser.add_argument("--source-root", default=str(DEFAULT_SOURCE_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    source_root = Path(args.source_root)
    if not source_root.is_absolute():
        source_root = ROOT / source_root
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    if args.aggregate_only:
        summary = aggregate_outputs(output_root)
        print(f"C1 canonical ISODATA aggregate complete: output={output_root}")
        return summary
    summaries = []
    for dataset in args.datasets:
        summaries.append(run_dataset(dataset, source_root, output_root, int(args.grid_size), bool(args.dry_run)))
    if args.dry_run:
        write_dry_run_aggregate(output_root, summaries)
    print(f"C1 canonical ISODATA nested calibration complete: datasets={','.join(args.datasets)} output={output_root}")
    return summaries


if __name__ == "__main__":
    main()
