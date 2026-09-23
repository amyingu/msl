"""Stage 3 split-learning trainer for the frozen hold-out protocol."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from msl.data.pipeline import read_true_modality, reconstruct_clients, test_payload
from msl.device import resolve_device
from msl.encoders import create_encoder
from msl.protocol import DATASETS, EVAL_EVERY, NUM_CLASSES, ROUNDS, TRAIN_DEFAULTS, budgets_for
from msl.train.binding import CommonLabelBinder
from msl.train.evaluation import evaluate_panel
from msl.train.models import Stage3Server
from msl.train.scheduling import FixedBudgetGroupRoundRobinScheduler, RandomScheduler, canonicalize_groups
from msl.train.split_learning import split_learning_step

SERVER_INIT_TAG = "group_slot_concat"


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


def _common_panels(truth: dict, budget: int, seed: int = 90210) -> list[list[str]]:
    groups = {c: int(v[0]) for c, v in truth.items()}
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
    n = max(Counter(groups.values()).values())
    return [scheduler.sample_round() for _ in range(n)]


def train_one(dataset: str, condition: str, seed: int, output_root: Path, device: str = "auto", budget: int | None = None) -> dict:
    spec = DATASETS[dataset]
    dest = Path(output_root) / dataset / spec["unit"]
    method = "isodata" if condition == "random" else condition
    budget = int(spec["budget"] if budget is None else budget)
    if budget not in budgets_for(dataset):
        raise ValueError(f"budget={budget} is not in {budgets_for(dataset)} for {dataset}")
    out = dest / "training" / f"B{budget}" / f"seed_{seed}" / condition
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    device_t = resolve_device(device)
    clients_list = _load_clients(dataset, dest, method, device_t, spec)
    clients = {c.client_id: c for c in clients_list}
    truth = read_true_modality(dest / "partition" / "true-modality.csv")
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    groups = {c.client_id: int(c.pred_cluster) for c in clients_list} if condition != "random" else {}
    if condition != "random":
        groups = canonicalize_groups(groups)
        scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
        fusion_name = "ours"
        fusion_groups = groups
    else:
        scheduler = RandomScheduler(sorted(clients), budget, seed)
        fusion_name = "random"
        fusion_groups = {}
    panels = _common_panels(truth, budget)
    binder = CommonLabelBinder(spec["batch_size"], seed)
    seed_all(stable_seed(seed, "server", dataset, spec["unit"], SERVER_INIT_TAG, budget))
    server = Stage3Server(NUM_CLASSES[dataset], spec["dropout"]).to(device_t)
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
        print(f"{dataset} B{budget} {condition} seed={seed} round={round_index}: acc={row['accuracy']:.4f}", flush=True)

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
        "full_modality_coverage_rate": statistics.mean(r["full_modality_coverage"] for r in steps),
        "completed": True,
    }
    (out / "metrics_final.json").write_text(json.dumps(final, indent=2) + "\n")
    (out / "convergence.json").write_text(json.dumps(curves, indent=2) + "\n")
    (out / "rounds.json").write_text(json.dumps(steps, indent=2) + "\n")
    torch.save({"server": server.state_dict(), "protocol": {"condition": condition, "seed": seed, "budget": budget}}, out / "checkpoint_final.pt")
    return final
