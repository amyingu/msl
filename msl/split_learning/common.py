"""Stage 3 split-learning trainer for the frozen hold-out protocol."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from msl.datasets.pipeline import read_true_modality, reconstruct_clients, test_payload
from msl.models.encoders import create_encoder
from msl.protocol import (
    DATASETS,
    TRAIN_DEFAULTS,
    scheduling_multipliers,
)
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler

DYNAMIC_SERVER_INIT_TAG = "dynamic_group_slot_concat_v1"


@dataclass
class ClientState:
    client_id: str
    samples: torch.Tensor
    labels: torch.Tensor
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


def stable_seed(*parts) -> int:
    text = "\n".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big") % (2**31)


def clustered_server_seed(seed: int, dataset: str, slot_count: int) -> int:
    """Method-label-invariant RNG seed for all clustered formal methods.

    The predicted partition controls scheduling and fusion slots; a method name
    must not inject unrelated server-initialization or Dropout variation when
    two methods induce the same canonical partition.
    """
    return stable_seed(int(seed), "formal_clustered_server", str(dataset), int(slot_count))


def seed_all(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _load_assignments(path: Path, method: str) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            row["client_id"]: int(row["pred_cluster"])
            for row in csv.DictReader(handle)
            if row["method"] == method
        }


def _load_clients(dataset: str, dest: Path, method: str, device: torch.device, spec: dict) -> list[ClientState]:
    partition = json.loads((dest / "partition.json").read_text())
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False,
                         **({"mmap": True} if spec.get("host_inputs") else {}))
    raw = reconstruct_clients(partition, payload)
    assignments = None if method == "random" else _load_assignments(dest / "discovery" / "assignments.csv", method)
    clients = []
    for item in raw:
        ckpt = torch.load(dest / "encoders" / f"{item['client_id']}.pt", map_location=device, weights_only=False)
        encoder = create_encoder(dataset, str(item["encoder_type"]), item["input_shape"])
        encoder.load_state_dict(ckpt["state_dict"])
        encoder.to(device)
        opt = torch.optim.AdamW(encoder.parameters(), lr=spec["client_lr"], weight_decay=TRAIN_DEFAULTS["weight_decay"])
        client = ClientState(
            client_id=item["client_id"],
            samples=item["samples"],
            labels=item["labels"].long(),
            encoder=encoder,
            optimizer=opt,
            sequence_lengths=item.get("sequence_lengths"),
            pred_cluster=None if assignments is None else assignments[item["client_id"]],
        )
        # The encoder is already on the target device. Multi-GB inputs can
        # stay on the host until the binder selects the current mini-batch.
        if not spec.get("host_inputs"):
            client.to_device(device)
        clients.append(client)
    return clients


def fusion_slot_count(condition: str, budget: int, groups: dict[str, int]) -> int:
    """Return the physical slot count implied by the method's logical groups."""
    if condition == "random":
        if int(budget) <= 0:
            raise ValueError("random fusion requires a positive budget")
        return int(budget)
    group_ids = sorted({int(value) for value in groups.values()})
    if group_ids != list(range(len(group_ids))):
        raise ValueError("fusion groups must be canonical contiguous slot ids")
    if not group_ids:
        raise ValueError("clustered fusion requires at least one discovered group")
    return len(group_ids)


def scheduling_plan(
    condition: str,
    multiplier: int,
    groups: dict[str, int],
    random_reference_groups: dict[str, int] | None = None,
) -> tuple[int, int]:
    """Return (q_hat, B) for a clients-per-discovered-group multiplier."""
    multiplier = int(multiplier)
    if multiplier not in scheduling_multipliers():
        raise ValueError(f"multiplier={multiplier} is not in {scheduling_multipliers()}")
    source = random_reference_groups if condition == "random" else groups
    if not source:
        raise ValueError("scheduling plan requires discovered groups")
    group_ids = sorted({int(value) for value in source.values()})
    if group_ids != list(range(len(group_ids))):
        raise ValueError("scheduling groups must be canonical contiguous ids")
    q_hat = len(group_ids)
    return q_hat, multiplier * q_hat


def evaluation_panels(
    condition: str,
    client_ids: list[str],
    groups: dict[str, int],
    budget: int,
    seed: int,
) -> list[list[str]]:
    """Build a deterministic deployment-style panel cycle covering every client."""
    if condition == "random":
        ordered = sorted(client_ids)
        random.Random(int(seed)).shuffle(ordered)
        panels = []
        for start in range(0, len(ordered), int(budget)):
            panel = ordered[start : start + int(budget)]
            if len(panel) < int(budget):
                panel.extend(client_id for client_id in ordered if client_id not in panel)
                panel = panel[: int(budget)]
            panels.append(panel)
        return panels
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
    unseen = set(client_ids)
    panels: list[list[str]] = []
    max_panels = max(100, len(client_ids) * 100)
    while unseen and len(panels) < max_panels:
        panel = scheduler.sample_round()
        panels.append(panel)
        unseen.difference_update(panel)
    if unseen:
        raise RuntimeError(f"evaluation scheduler failed to cover {len(unseen)} clients")
    return panels
