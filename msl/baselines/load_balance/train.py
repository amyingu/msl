"""Load-balancing neural baseline: prefix n_k and sample-count aggregation."""

from __future__ import annotations

import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

from msl.baselines.load_balance.binding import InterleavedCommonLabelBinder, apply_prefix_workload
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world
from msl.baselines.load_balance.step import ragged_split_learning_step
from msl.baselines.load_balance.allocation import assign_n_k, n_min_for_dataset, token_coverage
from msl.datasets.pipeline import read_true_modality, test_payload
from msl.device import resolve_device
from msl.protocol import DATASETS, EVAL_EVERY, FUSION_PROTOCOL, NUM_CLASSES, ROUNDS, TRAIN_DEFAULTS
from msl.evaluation.model import evaluate_complete_model
from msl.evaluation.csv import existing_complete, write_formal_csv_atomic
from msl.split_learning.aggregation import initialize_reference_encoders
from msl.models.server import Stage3Server
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups
from msl.split_learning.common import (
    clustered_server_seed,
    _load_clients,
    scheduling_plan,
    seed_all,
)


def aggregate_by_encoded_samples(clients_by_id, assignments, encoded_counts: dict[str, int]) -> dict:
    """Average compatible float tensors by samples encoded since the last sync.

    A client with no encoded samples is left untouched, including its optimizer
    state. Clients whose parameters are replaced drop their optimizer state.
    """
    buckets = defaultdict(list)
    for client_id, cluster in assignments.items():
        buckets[int(cluster)].append(str(client_id))
    stats = {"aggregated": [], "skipped": [], "updated_clients": []}
    with torch.no_grad():
        for cluster, member_ids in sorted(buckets.items()):
            active = [client_id for client_id in member_ids if int(encoded_counts.get(client_id, 0)) > 0]
            if len(active) < 2:
                stats["skipped"].append(cluster)
                continue
            members = [clients_by_id[client_id] for client_id in active]
            weights = [float(encoded_counts[client_id]) for client_id in active]
            states = [member.encoder.state_dict() for member in members]
            parameter_names = set().union(*(set(dict(member.encoder.named_parameters())) for member in members))
            changed = set()
            for key in sorted(set().union(*(set(state) for state in states))):
                compatible = [(index, state[key]) for index, state in enumerate(states) if key in state]
                values = [value for _, value in compatible]
                if (
                    len(values) < 2
                    or not all(value.shape == values[0].shape and value.dtype == values[0].dtype for value in values[1:])
                    or not torch.is_floating_point(values[0])
                ):
                    continue
                weight = torch.tensor(
                    [weights[index] for index, _ in compatible],
                    dtype=torch.float64,
                    device=values[0].device,
                )
                if float(weight.sum()) <= 0.0 or bool((weight <= 0).any()):
                    raise RuntimeError(f"aggregation weight must be positive for cluster {cluster}")
                stacked = torch.stack([value.to(dtype=torch.float64) for value in values])
                view = weight.view(-1, *([1] * (stacked.ndim - 1)))
                mean = (stacked * view).sum(dim=0) / weight.sum()
                for index, value in compatible:
                    if int(encoded_counts[active[index]]) <= 0:
                        raise RuntimeError("refusing to overwrite a client that encoded no samples")
                    value.copy_(mean.to(dtype=value.dtype, device=value.device))
                    if key in parameter_names:
                        changed.add(index)
            for index in sorted(changed):
                optimizer = members[index].optimizer
                if optimizer is not None:
                    optimizer.state.clear()
                stats["updated_clients"].append(active[index])
            (stats["aggregated"] if changed else stats["skipped"]).append(cluster)
    return stats

def train_lb(
    dataset: str,
    seed: int,
    source_root: Path,
    device: str = "auto",
    multiplier: int = 1,
    results_root: Path | None = None,
    rounds: int = ROUNDS,
    eval_every: int = EVAL_EVERY,
) -> dict:
    spec = DATASETS[dataset]
    dest = Path(source_root) / dataset
    multiplier = int(multiplier)
    cfg = load_config()
    device_t = resolve_device(device)
    clients_list = _load_clients(dataset, dest, "isodata", device_t, spec)
    clients = {c.client_id: c for c in clients_list}
    truth = read_true_modality(dest / "formal_modality.csv")
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    groups = canonicalize_groups({c.client_id: int(c.pred_cluster) for c in clients_list})
    q_hat, budget = scheduling_plan("isodata", multiplier, groups)
    formal_csv = None if results_root is None else Path(results_root) / dataset / "load_balance" / f"seed_{seed}.csv"
    if formal_csv is not None and formal_csv.exists():
        if existing_complete(formal_csv, int(rounds), int(eval_every)):
            return {"csv": str(formal_csv), "completed": True}
        raise ValueError(f"incomplete or invalid result exists: {formal_csv}")
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
    fusion_groups = groups
    names = list(test_payload(payload)["modality_names"])
    representatives = [min(cid for cid in clients if truth[cid][1] == name) for name in names]
    # HAR M=64, IEMOCAP M=32 from protocol spec; labels interleaved only in this binder.
    binder = InterleavedCommonLabelBinder(spec["batch_size"], seed)
    freq = assign_physical_world(
        sorted(clients), seed, cfg, dataset=dataset
    ).frequency_hz
    n_min = n_min_for_dataset(dataset)
    # Clustered policies with equivalent canonical groups share this server and
    # Dropout RNG rule. LB changes only its n_k workload allocation.
    seed_all(clustered_server_seed(seed, dataset, q_hat))
    server = Stage3Server(NUM_CLASSES[dataset], spec["dropout"], num_slots=q_hat).to(device_t)
    optimizer = torch.optim.AdamW(server.parameters(), lr=spec["server_lr"], weight_decay=TRAIN_DEFAULTS["weight_decay"])
    initialize_reference_encoders(clients, groups)
    test = test_payload(payload)
    steps, curves = [], []
    training_seconds, updates = 0.0, 0
    coverages = []
    encoded_counts = {str(client_id): 0 for client_id in clients}

    def evaluate(round_index: int) -> None:
        metrics = [evaluate_complete_model(server=server, clients_by_id=clients,
                  representative_ids=representatives, test_payload=test, group_map=groups,
                  batch_size=spec["batch_size"], device=device_t)]
        row = {
            "round": round_index,
            "updates": updates,
            "training_seconds": training_seconds,
            "accuracy": metrics[0]["accuracy"], "macro_f1": metrics[0]["macro_f1"], "weighted_f1": metrics[0]["weighted_f1"],
        }
        curves.append(row)
        print(
            f"lb {dataset} M{multiplier} B{budget} isodata seed={seed} "
            f"round={round_index}: acc={row['accuracy']:.4f}",
            flush=True,
        )

    evaluate(0)
    true_q = len({v[0] for v in truth.values()})
    batch = int(spec["batch_size"])
    for round_index in range(1, int(rounds) + 1):
        if device_t.type == "cuda":
            torch.cuda.synchronize(device_t)
        started = time.perf_counter()
        ids = scheduler.sample_round()
        n_of = assign_n_k(freq, ids, batch, n_min)
        if max(int(value) for value in n_of.values()) != batch:
            raise RuntimeError("fastest scheduled client must encode the full batch")
        weak = binder.bind([clients[c] for c in ids])
        weak = apply_prefix_workload(weak, n_of)
        gids = torch.tensor([fusion_groups[c] for c in ids], device=device_t)
        step = ragged_split_learning_step(server, optimizer, clients, weak, TRAIN_DEFAULTS["max_grad_norm"], group_ids=gids)
        if device_t.type == "cuda":
            torch.cuda.synchronize(device_t)
        training_seconds += time.perf_counter() - started
        updates += int(step is not None)
        if step is not None:
            for client_id, sample in zip(weak.client_ids, weak.samples):
                encoded_counts[str(client_id)] += int(sample.shape[0])
        coverages.append(token_coverage(batch, n_of))
        covered = len({truth[c][0] for c in ids})
        steps.append(
            {
                "round": round_index,
                "full_modality_coverage": int(covered == true_q),
                "updates": int(step is not None),
                "n_k": n_of,
                "token_coverage": coverages[-1],
                "loss": None if step is None else float(step.loss),
            }
        )
        if round_index % int(eval_every) == 0:
            aggregate_by_encoded_samples(clients, groups, encoded_counts)
            for client_id in encoded_counts:
                encoded_counts[client_id] = 0
            evaluate(round_index)
    final = {
        **curves[-1],
        "condition": "isodata",
        "dataset": dataset,
        "seed": seed,
        "budget": budget,
        "multiplier": multiplier,
        "q_hat": q_hat,
        "protocol": "load_balance_prefix_sample_weighted_v1",
        "fusion_protocol": FUSION_PROTOCOL,
        "fusion_slots": q_hat,
        "slot_source": "discovered_groups",
        "evaluation_panel_source": "discovered_groups",
        "evaluation_panels": 1,
        "evaluation_client_coverage": len(representatives) / len(clients),
        "batch_size": batch,
        "n_min": n_min,
        "mean_token_coverage": statistics.mean(coverages) if coverages else 0.0,
        "full_modality_coverage_rate": statistics.mean(r["full_modality_coverage"] for r in steps),
        "completed": True,
    }
    if formal_csv is not None:
        write_formal_csv_atomic(
            formal_csv,
            [{key: row[key] for key in ("round", "accuracy", "macro_f1", "weighted_f1")} for row in curves],
            int(rounds),
            int(eval_every),
        )
        final["csv"] = str(formal_csv)
    return final
