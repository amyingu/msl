"""Frozen Stage 3 No-D2D formal training configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from MSL.config.paths import discovery_unit_root, partition_unit_root, training_unit_root
from MSL.discovery import FORMAL_METHODS

DATASETS = ("uci_har", "mhealth", "pamap2", "iemocap")
SCHEDULERS = ("random", "ours", "oracle")
# Legacy modules remain importable for regression tests. Formal Stage3 defaults to
# hierarchical group attention; group_attention_global restores the previous
# global-client + hierarchical-group fusion structure.
FUSIONS = ("mean", "attention", "deepsets", "set_transformer", "group_attention", "group_attention_global")
FORMAL_FUSION = "group_attention"
GLOBAL_CLIENT_ATTENTION_FUSION = "group_attention_global"
PROTOCOL_VERSION = "stage3_no_d2d_formal_v1"
BINDING_PROTOCOL = "all_scheduled_clients_common_label_multi_label"
BATCH_SEMANTICS = "total_local_samples_per_selected_client_per_optimization_step"
LABEL_ALLOCATION = "balanced_all_common_labels_rotating_remainder"
LATENT_DIMENSION = 128
PROJECTION_DIMENSION = 128
CONVERGENCE_EVAL_PANELS = 1
FINAL_EVAL_PANELS = 5
FORMAL_BUDGETS = {
    "uci_har": (2, 3, 4),
    "mhealth": (4, 5, 8),
    "pamap2": (3, 4, 6),
    "iemocap": (3, 4, 6),
}

# Stage3 common-label batches are already class-balanced. Formal Stage3 therefore uses unweighted CE.
DATASET_TRAINING_DEFAULTS = {
    "uci_har": {"batch_size": 64, "client_lr": 2e-4, "server_lr": 2e-4, "class_weighting": "none", "dropout": 0.2},
    "mhealth": {"batch_size": 64, "client_lr": 2e-4, "server_lr": 2e-4, "class_weighting": "none", "dropout": 0.15},
    "pamap2": {"batch_size": 64, "client_lr": 1e-4, "server_lr": 1e-4, "class_weighting": "none", "dropout": 0.2},
    "iemocap": {"batch_size": 32, "client_lr": 1e-4, "server_lr": 1e-4, "class_weighting": "none", "dropout": 0.3},
}


@dataclass(frozen=True)
class Stage3Config:
    dataset: str
    clients_per_modality: int
    unit: str
    scheduler: str
    discovery_method: str | None
    fusion: str
    clients_per_round: int = 8
    seed: int = 101
    eval_every: int = 5
    global_rounds: int = 200
    steps_per_round: int = 1
    batch_size: int = 64
    client_lr: float = 2e-4
    server_lr: float = 2e-4
    weight_decay: float = 1e-4
    max_grad_norm: float = 5.0
    class_weighting: str = "none"
    dropout: float = 0.2
    results_root: str = "results"
    output_root: str = "results"
    requested_device: str = "auto"
    resolved_device: str = "cpu"
    stage1_dir: str = ""
    pretrained_encoder_dir: str = ""
    assignment_path: str | None = None
    output_dir: str = ""
    git_commit: str | None = None
    save_checkpoint: bool = False
    protocol_version: str = PROTOCOL_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def condition_name(scheduler: str, discovery_method: str | None) -> str:
    if scheduler == "ours":
        if discovery_method is None:
            raise ValueError("scheduler=ours requires discovery_method.")
        return f"ours_{discovery_method}"
    if discovery_method is not None:
        raise ValueError(f"scheduler={scheduler} must not use discovery_method.")
    return scheduler


def output_run_dir(output_root: str | Path, dataset: str, clients_per_modality: int, clients_per_round: int, unit: str, scheduler: str, discovery_method: str | None, fusion: str, seed: int) -> Path:
    return training_unit_root(output_root, dataset, clients_per_modality, clients_per_round, unit) / condition_name(scheduler, discovery_method) / str(fusion) / f"seed_{int(seed)}"


def build_stage3_config(
    *,
    dataset: str,
    clients_per_modality: int,
    unit: str,
    scheduler: str,
    discovery_method: str | None,
    fusion: str = FORMAL_FUSION,
    clients_per_round: int = 8,
    seed: int = 101,
    eval_every: int = 5,
    results_root: str | Path = "results",
    output_root: str | Path | None = None,
    requested_device: str = "auto",
    resolved_device: str = "cpu",
    git_commit: str | None = None,
    global_rounds: int = 200,
    steps_per_round: int = 1,
    save_checkpoint: bool = False,
) -> Stage3Config:
    dataset = str(dataset)
    scheduler = str(scheduler)
    fusion = str(fusion)
    if dataset not in DATASETS:
        raise ValueError(f"unsupported dataset={dataset!r}")
    if scheduler not in SCHEDULERS:
        raise ValueError(f"unsupported scheduler={scheduler!r}")
    if fusion not in FUSIONS:
        raise ValueError(f"unsupported fusion={fusion!r}")
    if discovery_method is not None and discovery_method not in FORMAL_METHODS:
        raise ValueError(f"unsupported discovery_method={discovery_method!r}")
    condition_name(scheduler, discovery_method)
    if int(clients_per_round) <= 0:
        raise ValueError("clients_per_round must be positive.")
    if int(eval_every) < 0:
        raise ValueError("eval_every must be non-negative.")
    if int(global_rounds) <= 0:
        raise ValueError("global_rounds must be positive.")
    if int(steps_per_round) <= 0:
        raise ValueError("steps_per_round must be positive.")
    defaults = DATASET_TRAINING_DEFAULTS[dataset]
    resolved_output_root = Path(results_root) if output_root is None else Path(output_root)
    stage1_dir = partition_unit_root(results_root, dataset, clients_per_modality, unit)
    discovery_dir = discovery_unit_root(results_root, dataset, clients_per_modality, unit)
    pretrained_encoder_dir = discovery_dir / "fingerprints" / "client_encoders"
    assignment = None if scheduler != "ours" else discovery_dir / "methods" / str(discovery_method) / "assignments.csv"
    return Stage3Config(
        dataset=dataset,
        clients_per_modality=int(clients_per_modality),
        unit=str(unit),
        scheduler=scheduler,
        discovery_method=discovery_method,
        fusion=fusion,
        clients_per_round=int(clients_per_round),
        seed=int(seed),
        eval_every=int(eval_every),
        global_rounds=int(global_rounds),
        steps_per_round=int(steps_per_round),
        batch_size=int(defaults["batch_size"]),
        client_lr=float(defaults["client_lr"]),
        server_lr=float(defaults["server_lr"]),
        weight_decay=1e-4,
        max_grad_norm=5.0,
        class_weighting=str(defaults["class_weighting"]),
        dropout=float(defaults["dropout"]),
        results_root=str(results_root),
        output_root=str(resolved_output_root),
        requested_device=str(requested_device),
        resolved_device=str(resolved_device),
        stage1_dir=str(stage1_dir),
        pretrained_encoder_dir=str(pretrained_encoder_dir),
        assignment_path=None if assignment is None else str(assignment),
        output_dir=str(output_run_dir(resolved_output_root, dataset, clients_per_modality, clients_per_round, unit, scheduler, discovery_method, fusion, seed)),
        git_commit=git_commit,
        save_checkpoint=bool(save_checkpoint),
    )
