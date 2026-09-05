"""Stage 3 loaders for manifest-only Stage1 artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from MSL.models.encoders import LATENT_DIM, create_encoder, encoder_spec
from MSL.partition.runtime import read_partition, reconstruct_client_payloads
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
    standardized_fingerprints: dict[str, torch.Tensor]
    fingerprint_dim: int


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing JSON artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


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


def read_standardized_fingerprints(path: Path, expected_client_ids: set[str], device: torch.device) -> tuple[dict[str, torch.Tensor], int]:
    if not path.exists():
        raise FileNotFoundError(f"missing standardized fingerprint artifact: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    if not rows or not fields or fields[0] != "client_id" or len(fields) < 2:
        raise ValueError(f"malformed standardized fingerprint CSV: {path}")
    feature_fields = fields[1:]
    fingerprints: dict[str, torch.Tensor] = {}
    for row in rows:
        client_id = str(row["client_id"]).strip()
        if not client_id or client_id in fingerprints:
            raise ValueError(f"invalid or duplicate client_id in standardized fingerprints: {client_id!r}")
        vector = torch.tensor([float(row[field]) for field in feature_fields], dtype=torch.float32, device=device)
        fingerprints[client_id] = vector
    if set(fingerprints) != set(expected_client_ids):
        missing = sorted(set(expected_client_ids) - set(fingerprints))
        extra = sorted(set(fingerprints) - set(expected_client_ids))
        raise ValueError(f"fingerprint/client mismatch at {path}: missing={missing[:5]}, extra={extra[:5]}")
    return fingerprints, len(feature_fields)


def group_prototypes_from_assignments(
    fingerprints: dict[str, torch.Tensor],
    groups: dict[str, int],
) -> dict[int, torch.Tensor]:
    """Return fixed group centroids in standardized Stage2 fingerprint space."""
    buckets: dict[int, list[torch.Tensor]] = {}
    for client_id, group in groups.items():
        if client_id not in fingerprints:
            raise ValueError(f"missing fingerprint for prototype client {client_id!r}")
        buckets.setdefault(int(group), []).append(fingerprints[client_id])
    if not buckets:
        raise ValueError("cannot build prototypes from empty grouping")
    return {group: torch.stack(vectors, dim=0).mean(dim=0) for group, vectors in buckets.items()}


def stable_seed(*parts) -> int:
    text = "\n".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big") % (2**31)


def seed_all(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_encoder_checkpoint(dataset: str, client_payload: dict, checkpoint_dir: str | Path, device: torch.device) -> torch.nn.Module:
    client_id = str(client_payload["client_id"])
    path = Path(checkpoint_dir) / f"{client_id}.pt"
    if not path.exists():
        raise FileNotFoundError(f"missing Stage2 client encoder checkpoint: {path}")
    payload = torch.load(path, map_location=device, weights_only=True)
    for key in ["client_id", "encoder_type", "input_shape", "hidden_dim", "state_dict"]:
        if key not in payload:
            raise ValueError(f"malformed client encoder checkpoint missing {key!r}: {path}")
    if str(payload["client_id"]) != client_id:
        raise ValueError(f"client_id mismatch in checkpoint {path}: expected {client_id}, got {payload['client_id']}")
    expected_type = encoder_spec(dataset, str(client_payload["encoder_type"])).encoder_type
    if str(payload["encoder_type"]) != expected_type:
        raise ValueError(f"encoder_type mismatch in checkpoint {path}: expected {expected_type}, got {payload['encoder_type']}")
    expected_shape = [int(value) for value in client_payload["input_shape"]]
    if [int(value) for value in payload["input_shape"]] != expected_shape:
        raise ValueError(f"input_shape mismatch in checkpoint {path}: expected {expected_shape}, got {payload['input_shape']}")
    if int(payload["hidden_dim"]) != LATENT_DIM:
        raise ValueError(f"hidden_dim mismatch in checkpoint {path}: expected {LATENT_DIM}, got {payload['hidden_dim']}")
    encoder = create_encoder(dataset, str(payload["encoder_type"]), expected_shape)
    encoder.load_state_dict(payload["state_dict"])
    return encoder.to(device)


def load_stage3_artifacts(cfg: Stage3Config, device: torch.device) -> Stage3Artifacts:
    stage1 = Path(cfg.stage1_dir)
    metadata = read_partition(stage1 / "partition.json")
    if str(metadata.get("dataset")) != cfg.dataset or str(metadata.get("unit")) != cfg.unit:
        raise ValueError(f"dataset/unit mismatch in {stage1 / 'partition.json'}")
    raw_clients = reconstruct_client_payloads(stage1, Path.cwd())
    client_ids = {str(client["client_id"]) for client in raw_clients}
    if len(client_ids) != len(raw_clients):
        raise ValueError(f"duplicate client_id in {stage1 / 'partition.json'}")

    fingerprints: dict[str, torch.Tensor] = {}
    fingerprint_dim = 0
    if cfg.fusion in {"group_attention", "group_attention_global"}:
        fingerprints_path = Path(cfg.pretrained_encoder_dir).parent / "standardized.csv"
        fingerprints, fingerprint_dim = read_standardized_fingerprints(fingerprints_path, client_ids, device)

    assignments = None
    assignment_path = None
    if cfg.scheduler == "ours":
        assignment_path = Path(str(cfg.assignment_path))
        assignments = read_assignments(assignment_path, client_ids)
    clients: list[ClientState] = []
    for payload in sorted(raw_clients, key=lambda item: str(item["client_id"])):
        client_id = str(payload["client_id"])
        encoder = _load_encoder_checkpoint(cfg.dataset, payload, cfg.pretrained_encoder_dir, device)
        labels = payload["labels"].long()
        samples = payload["samples"].float()
        lengths = payload.get("sequence_lengths")
        client = ClientState(
            client_id=client_id,
            samples=samples,
            labels=labels,
            encoder_type=str(payload["encoder_type"]),
            input_shape=[int(v) for v in payload["input_shape"]],
            encoder=encoder,
            sequence_lengths=None if lengths is None else lengths.long(),
            pred_cluster=None if assignments is None else int(assignments[client_id]),
        )
        client.optimizer = torch.optim.AdamW(client.encoder.parameters(), lr=cfg.client_lr, weight_decay=cfg.weight_decay)
        clients.append(client)
    return Stage3Artifacts(
        clients=clients,
        num_classes=int(metadata["num_classes"]),
        modality_names=[str(item["modality_name"]) for item in metadata["modalities"]],
        assignment_path=assignment_path,
        standardized_fingerprints=fingerprints,
        fingerprint_dim=int(fingerprint_dim),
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


def evaluation_banks_from_truth(rows: dict[str, tuple[int, str]]) -> dict[str, list[str]]:
    banks: dict[str, list[str]] = {}
    for client_id, (_, modality_name) in rows.items():
        banks.setdefault(str(modality_name), []).append(str(client_id))
    return {name: sorted(ids) for name, ids in banks.items()}
