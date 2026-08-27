"""Stage 3 loaders for frozen Stage1 and Stage2 artifacts."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from MSL.models.encoders import LATENT_DIM, create_encoder, encoder_spec
from MSL.training.config import Stage3Config


@dataclass
class ClientState:
    client_id: str
    samples: torch.Tensor
    labels: torch.Tensor
    encoder_type: str
    input_shape: list[int]
    encoder: torch.nn.Module
    optimizer: torch.optim.Optimizer | None = None
    sequence_lengths: torch.Tensor | None = None
    pred_cluster: int | None = None
    hidden_modality_id: int | None = None
    hidden_modality_name: str | None = None

    def to_device(self, device: torch.device) -> None:
        self.samples = self.samples.to(device)
        self.labels = self.labels.to(device)
        if self.sequence_lengths is not None:
            self.sequence_lengths = self.sequence_lengths.to(device)
        self.encoder.to(device)


@dataclass(frozen=True)
class Stage3Artifacts:
    clients: list[ClientState]
    num_classes: int
    modality_names: list[str]
    assignment_path: Path | None
    client_meta_rows: list[dict]


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing JSON artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_client_meta(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"missing client_meta.csv: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_assignments(path: Path, expected_client_ids: set[str]) -> dict[str, int]:
    if not path.exists():
        raise FileNotFoundError(f"missing Stage2 assignments.csv: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or set(rows[0]) != {"client_id", "pred_cluster"}:
        raise ValueError(f"assignments.csv must have exactly client_id,pred_cluster columns: {path}")
    assignments = {}
    for row_index, row in enumerate(rows, start=2):
        client_id = str(row.get("client_id", "")).strip()
        cluster = str(row.get("pred_cluster", "")).strip()
        if not client_id:
            raise ValueError(f"blank client_id in assignments.csv at line {row_index}: {path}")
        if not cluster:
            raise ValueError(f"blank pred_cluster in assignments.csv for {client_id}: {path}")
        if client_id in assignments:
            raise ValueError(f"duplicate client_id in assignments.csv: {client_id}")
        assignments[client_id] = int(cluster)
    if set(assignments) != set(expected_client_ids):
        missing = sorted(set(expected_client_ids) - set(assignments))
        extra = sorted(set(assignments) - set(expected_client_ids))
        raise ValueError(f"assignment/client mismatch at {path}: missing={missing[:5]}, extra={extra[:5]}")
    return assignments


def _load_encoder_checkpoint(dataset: str, client_payload: dict, checkpoint_dir: Path, device: torch.device) -> torch.nn.Module:
    client_id = str(client_payload["client_id"])
    path = checkpoint_dir / f"{client_id}.pt"
    if not path.exists():
        raise FileNotFoundError(f"missing pretrained encoder checkpoint for {client_id}: {path}")
    payload = torch.load(path, map_location=device)
    for key in ("client_id", "encoder_type", "input_shape", "hidden_dim", "state_dict"):
        if key not in payload:
            raise ValueError(f"encoder checkpoint missing {key!r} for {client_id}: {path}")
    if str(payload["client_id"]) != client_id:
        raise ValueError(f"encoder checkpoint client_id mismatch for {client_id}: {path}")
    expected_type = encoder_spec(dataset, str(client_payload["encoder_type"])).encoder_type
    if str(payload["encoder_type"]) != str(expected_type):
        raise ValueError(f"encoder checkpoint encoder_type mismatch for {client_id}: {path}")
    if [int(v) for v in payload["input_shape"]] != [int(v) for v in client_payload["input_shape"]]:
        raise ValueError(f"encoder checkpoint input_shape mismatch for {client_id}: {path}")
    if int(payload["hidden_dim"]) != LATENT_DIM:
        raise ValueError(f"encoder checkpoint hidden_dim mismatch for {client_id}: {path}")
    encoder = create_encoder(dataset, str(payload["encoder_type"]), list(payload["input_shape"]))
    encoder.load_state_dict(payload["state_dict"])
    return encoder.to(device)


def load_stage3_artifacts(cfg: Stage3Config, device: torch.device) -> Stage3Artifacts:
    stage1 = Path(cfg.stage1_dir)
    metadata = read_json(stage1 / "dataset_partition.json")
    if str(metadata.get("dataset")) != cfg.dataset or str(metadata.get("unit")) != cfg.unit:
        raise ValueError(f"dataset/unit mismatch in {stage1 / 'dataset_partition.json'}")
    client_paths = sorted((stage1 / "train_clients").glob("client_*.pt"))
    if not client_paths:
        raise FileNotFoundError(f"no Stage1 clients found: {stage1 / 'train_clients'}")
    raw_clients = [torch.load(path, map_location="cpu") for path in client_paths]
    client_ids = {str(client["client_id"]) for client in raw_clients}
    if len(client_ids) != len(raw_clients):
        raise ValueError(f"duplicate client_id under {stage1 / 'train_clients'}")
    assignments = None
    assignment_path = None
    if cfg.scheduler == "ours":
        assignment_path = Path(str(cfg.assignment_path))
        assignments = read_assignments(assignment_path, client_ids)
    clients: list[ClientState] = []
    for payload in sorted(raw_clients, key=lambda item: str(item["client_id"])):
        encoder = _load_encoder_checkpoint(cfg.dataset, payload, Path(cfg.pretrained_encoder_dir), device)
        labels = payload["labels"].long()
        samples = payload["samples"].float()
        lengths = payload.get("sequence_lengths")
        client = ClientState(
            client_id=str(payload["client_id"]),
            samples=samples,
            labels=labels,
            encoder_type=str(payload["encoder_type"]),
            input_shape=[int(v) for v in payload["input_shape"]],
            encoder=encoder,
            sequence_lengths=None if lengths is None else lengths.long(),
            pred_cluster=None if assignments is None else int(assignments[str(payload["client_id"])]),
            hidden_modality_id=int(payload["hidden_modality_id"]),
            hidden_modality_name=str(payload["hidden_modality_name"]),
        )
        client.optimizer = torch.optim.AdamW(client.encoder.parameters(), lr=cfg.client_lr, weight_decay=cfg.weight_decay)
        clients.append(client)
    return Stage3Artifacts(
        clients=clients,
        num_classes=int(metadata["num_classes"]),
        modality_names=[str(item["modality_name"]) for item in metadata["modalities"]],
        assignment_path=assignment_path,
        client_meta_rows=read_client_meta(stage1 / "client_meta.csv"),
    )


def class_weights_from_training_labels(clients: list[ClientState], num_classes: int, mode: str, device: torch.device) -> torch.Tensor | None:
    if mode == "none":
        return None
    if mode != "inverse_sqrt":
        raise ValueError(f"unsupported class_weighting={mode!r}")
    counts = torch.zeros(int(num_classes), dtype=torch.float32, device=device)
    for client in clients:
        counts += torch.bincount(client.labels.long(), minlength=int(num_classes)).float().to(device)
    weights = torch.zeros_like(counts)
    present = counts > 0
    weights[present] = counts[present].rsqrt()
    weights[present] = weights[present] / weights[present].mean()
    return weights


def evaluation_banks_from_client_meta(rows: list[dict]) -> dict[str, list[str]]:
    banks: dict[str, list[str]] = {}
    for row in rows:
        banks.setdefault(str(row["hidden_modality_name"]), []).append(str(row["client_id"]))
    return {name: sorted(ids) for name, ids in banks.items()}
