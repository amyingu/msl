"""Output writers for Stage 3 runs."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path


TRAINING_FIELDS = [
    "round", "train_loss", "optimization_performed", "skip_reason",
    "selected_client_ids_json", "num_selected_clients",
    "scheduler_group_source", "scheduler_group_counts_json",
    "num_scheduler_groups_selected", "scheduler_group_coverage",
    "common_labels_json", "per_label_counts_json", "num_common_labels",
    "participating_client_ids_json", "num_participating_clients",
    "local_batch_size_per_client", "num_weak_sets", "weak_set_cardinality",
    "binding_success", "skipped_no_common_labels",
    "round_wall_time_seconds", "client_forward_time_seconds",
    "server_forward_backward_time_seconds", "client_backward_time_seconds", "num_cut_activations",
    "cut_activation_bytes",
]

POSTHOC_FIELDS = [
    "round", "selected_client_ids_json", "true_modality_ids_json",
    "num_true_modalities_selected", "total_true_modalities",
    "true_modality_coverage", "full_true_modality_coverage",
    "per_true_modality_selected_json",
]
CONVERGENCE_FIELDS = ["round", "successful_steps", "cumulative_training_seconds", "elapsed_wall_seconds", "accuracy", "macro_f1", "weighted_f1"]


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


def write_convergence_plots(out_dir: str | Path, rows: list[dict]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    rounds = [int(row["round"]) for row in rows]
    for metric, filename in (
        ("macro_f1", "convergence_macro_f1.png"),
        ("accuracy", "convergence_accuracy.png"),
        ("weighted_f1", "convergence_weighted_f1.png"),
    ):
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(rounds, [float(row[metric]) for row in rows], marker="o")
        ax.set_xlabel("round")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=150)
        plt.close(fig)
