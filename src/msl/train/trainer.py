"""Stage 3 split-learning trainer for the frozen hold-out protocol."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from msl.data.pipeline import read_true_modality, reconstruct_clients, test_payload
from msl.device import resolve_device
from msl.encoders import create_encoder
from msl.protocol import (
    DATASETS,
    EVAL_EVERY,
    FUSION_PROTOCOL,
    NUM_CLASSES,
    ROUNDS,
    TRAIN_DEFAULTS,
    scheduling_multipliers,
)
from msl.train.binding import CommonLabelBinder
from msl.train.evaluation import evaluate_panel
from msl.train.models import Stage3Server
from msl.train.scheduling import FixedBudgetGroupRoundRobinScheduler, RandomScheduler, canonicalize_groups
from msl.train.split_learning import split_learning_step

SERVER_INIT_TAG = "group_slot_concat"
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


def seed_all(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _load_assignments(path: Path) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["client_id"]: int(row["pred_cluster"]) for row in csv.DictReader(handle)}


def _load_clients(dataset: str, dest: Path, method: str, device: torch.device, spec: dict) -> list[ClientState]:
    partition = json.loads((dest / "partition" / "partition.json").read_text())
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    raw = reconstruct_clients(partition, payload)
    assignments = None if method == "random" else _load_assignments(dest / "discovery" / method / "assignments.csv")
    clients = []
    for item in raw:
        ckpt = torch.load(dest / "fingerprints" / "client_encoders" / f"{item['client_id']}.pt", map_location=device, weights_only=False)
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


def train_one(
    dataset: str,
    condition: str,
    seed: int,
    output_root: Path,
    device: str = "auto",
    multiplier: int = 1,
) -> dict:
    spec = DATASETS[dataset]
    dest = Path(output_root) / dataset / spec["unit"]
    method = "isodata" if condition == "random" else condition
    multiplier = int(multiplier)
    out = dest / "training" / f"M{multiplier}" / f"seed_{seed}" / condition
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    device_t = resolve_device(device)
    clients_list = _load_clients(dataset, dest, method, device_t, spec)
    clients = {c.client_id: c for c in clients_list}
    truth = read_true_modality(dest / "partition" / "true-modality.csv")
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    loaded_groups = canonicalize_groups({c.client_id: int(c.pred_cluster) for c in clients_list})
    groups = loaded_groups if condition != "random" else {}
    if condition != "random":
        fusion_name = "ours"
        fusion_groups = groups
    else:
        fusion_name = "random"
        fusion_groups = {}
    q_hat, budget = scheduling_plan(
        condition,
        multiplier,
        groups,
        random_reference_groups=loaded_groups if condition == "random" else None,
    )
    if budget > len(clients):
        raise ValueError(f"B={budget} exceeds {len(clients)} clients for {dataset} {condition} M={multiplier}")
    scheduler = (
        RandomScheduler(sorted(clients), budget, seed)
        if condition == "random"
        else FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
    )
    num_slots = fusion_slot_count(condition, budget, fusion_groups)
    panels = evaluation_panels(
        condition,
        sorted(clients),
        fusion_groups,
        budget,
        int(TRAIN_DEFAULTS["panel_seed"]),
    )
    binder = CommonLabelBinder(spec["batch_size"], seed)
    seed_all(
        stable_seed(seed, "server", dataset, spec["unit"], DYNAMIC_SERVER_INIT_TAG, multiplier, budget, num_slots)
    )
    server = Stage3Server(NUM_CLASSES[dataset], spec["dropout"], num_slots=num_slots).to(device_t)
    optimizer = torch.optim.AdamW(server.parameters(), lr=spec["server_lr"], weight_decay=TRAIN_DEFAULTS["weight_decay"])
    test = test_payload(payload)
    out.mkdir(parents=True)
    steps, curves = [], []
    training_seconds, updates = 0.0, 0

    def evaluate(round_index: int) -> None:
        metrics = [
            evaluate_panel(
                server=server,
                clients_by_id=clients,
                panel_client_ids=panel,
                true_modality=truth,
                fusion_name=fusion_name,
                fusion_groups=fusion_groups,
                test_payload=test,
                batch_size=spec["batch_size"],
                device=device_t,
            )
            for panel in panels
        ]
        row = {
            "round": round_index,
            "updates": updates,
            "training_seconds": training_seconds,
            "accuracy": statistics.mean(m["accuracy"] for m in metrics),
            "macro_f1": statistics.mean(m["macro_f1"] for m in metrics),
            "weighted_f1": statistics.mean(m["weighted_f1"] for m in metrics),
        }
        curves.append(row)
        print(
            f"{dataset} M{multiplier} B{budget} {condition} seed={seed} "
            f"round={round_index}: acc={row['accuracy']:.4f}",
            flush=True,
        )

    evaluate(0)
    true_q = len({v[0] for v in truth.values()})
    for round_index in range(1, ROUNDS + 1):
        if device_t.type == "cuda":
            torch.cuda.synchronize(device_t)
        started = time.perf_counter()
        ids = scheduler.sample_round()
        weak = binder.bind([clients[c] for c in ids])
        if fusion_name == "random":
            gids = torch.arange(len(ids), device=device_t)
        else:
            gids = torch.tensor([fusion_groups[c] for c in ids], device=device_t)
        step = split_learning_step(server, optimizer, clients, weak, None, TRAIN_DEFAULTS["max_grad_norm"], group_ids=gids)
        if device_t.type == "cuda":
            torch.cuda.synchronize(device_t)
        elapsed = time.perf_counter() - started
        training_seconds += elapsed
        updates += int(step is not None)
        covered = len({truth[c][0] for c in ids})
        steps.append({"round": round_index, "full_modality_coverage": int(covered == true_q), "updates": int(step is not None)})
        if round_index % EVAL_EVERY == 0 or round_index == ROUNDS:
            evaluate(round_index)
    final = {
        **curves[-1],
        "condition": condition,
        "dataset": dataset,
        "seed": seed,
        "budget": budget,
        "multiplier": multiplier,
        "q_hat": q_hat,
        "fusion_protocol": FUSION_PROTOCOL,
        "fusion_slots": num_slots,
        "slot_source": "scheduled_positions" if condition == "random" else "discovered_groups",
        "evaluation_panel_source": "random" if condition == "random" else "discovered_groups",
        "evaluation_panels": len(panels),
        "evaluation_client_coverage": len({client_id for panel in panels for client_id in panel}) / len(clients),
        "full_modality_coverage_rate": statistics.mean(r["full_modality_coverage"] for r in steps),
        "completed": True,
    }
    (out / "metrics_final.json").write_text(json.dumps(final, indent=2) + "\n")
    (out / "convergence.json").write_text(json.dumps(curves, indent=2) + "\n")
    (out / "rounds.json").write_text(json.dumps(steps, indent=2) + "\n")
    torch.save(
        {
            "server": server.state_dict(),
            "protocol": {
                "condition": condition,
                "seed": seed,
                "budget": budget,
                "multiplier": multiplier,
                "q_hat": q_hat,
                "fusion_protocol": FUSION_PROTOCOL,
                "fusion_slots": num_slots,
                "slot_source": "scheduled_positions" if condition == "random" else "discovered_groups",
            },
        },
        out / "checkpoint_final.pt",
    )
    return final
