"""Output writers for Stage 3 runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path


TRAINING_FIELDS = [
    "round", "steps_per_round", "successful_steps_in_round", "skipped_steps_in_round",
    "train_loss", "optimization_performed", "skip_reason",
    "selected_client_ids_json", "num_selected_clients",
    "scheduler_group_source", "scheduler_group_counts_json",
    "num_scheduler_groups_selected", "scheduler_group_coverage",
    "common_labels_json", "per_label_counts_json", "num_common_labels",
    "participating_client_ids_json", "num_participating_clients",
    "local_batch_size_per_client", "num_weak_sets", "weak_set_cardinality",
    "round_training_time_seconds",
]
SYSTEM_FIELDS = [
    "round",
    "execution_mode",
    "selected_client_ids_json",
    "participating_client_ids_json",
    "client_forward_seconds_json",
    "client_backward_seconds_json",
    "barrier_forward_seconds",
    "barrier_backward_seconds",
    "server_compute_seconds",
    "logical_round_seconds",
    "sequential_round_seconds",
    "straggler_ratio",
    "update_owner_json",
    "d2d_transfer_count",
]

POSTHOC_FIELDS = [
    "round", "selected_client_ids_json", "true_modality_ids_json",
    "num_true_modalities_selected", "total_true_modalities",
    "true_modality_coverage", "full_true_modality_coverage",
    "per_true_modality_selected_json",
]
CONVERGENCE_FIELDS = [
    "round", "successful_steps", "cumulative_training_seconds", "elapsed_wall_seconds",
    "accuracy", "macro_f1", "weighted_f1",
    "num_panels", "full_coverage_panel_fraction", "mean_num_true_modalities",
]


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: str | Path, rows: list[dict], fields: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def assert_run_dir_available(path: str | Path) -> None:
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty Stage3 run directory: {path}")
