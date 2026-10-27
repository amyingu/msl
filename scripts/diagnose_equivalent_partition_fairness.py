#!/usr/bin/env python3
"""Read/write development regression for equivalent clustered partitions only."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.data.pipeline import read_true_modality, test_payload
from msl.device import resolve_device
from msl.protocol import DATASETS, NUM_CLASSES, TRAIN_DEFAULTS
from msl.train.aggregation import aggregate_predicted_clusters, initialize_reference_encoders
from msl.train.binding import CommonLabelBinder
from msl.train.formal_evaluation import evaluate_complete_model
from msl.train.models import Stage3Server
from msl.train.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups
from msl.train.split_learning import split_learning_step
from msl.train.trainer import _load_clients, clustered_server_seed, seed_all


def _tensor_hash(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _state_difference(left, right) -> float:
    maximum = 0.0
    for key in left:
        if key not in right or left[key].shape != right[key].shape or left[key].dtype != right[key].dtype:
            return float("inf")
        if torch.is_floating_point(left[key]):
            maximum = max(maximum, float((left[key].detach().cpu() - right[key].detach().cpu()).abs().max()))
        elif not torch.equal(left[key].detach().cpu(), right[key].detach().cpu()):
            return float("inf")
    return maximum


def _all_client_difference(left: dict[str, dict], right: dict[str, dict]) -> float:
    if set(left) != set(right):
        return float("inf")
    return max(_state_difference(left[client_id], right[client_id]) for client_id in left)


def _client_states(clients):
    return {client_id: {key: value.detach().cpu().clone() for key, value in client.encoder.state_dict().items()}
            for client_id, client in clients.items()}


def _run(method, args):
    spec = DATASETS["pamap2"]
    device = resolve_device(args.device)
    dest = args.source_root / "pamap2"
    clients = {client.client_id: client for client in _load_clients("pamap2", dest, method, device, spec)}
    groups = canonicalize_groups({client_id: int(client.pred_cluster) for client_id, client in clients.items()})
    seed_all(clustered_server_seed(args.seed, "pamap2", len(set(groups.values()))))
    server = Stage3Server(NUM_CLASSES["pamap2"], spec["dropout"], num_slots=len(set(groups.values()))).to(device)
    optimizer = torch.optim.AdamW(server.parameters(), lr=spec["server_lr"], weight_decay=TRAIN_DEFAULTS["weight_decay"])
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, len(set(groups.values())), args.seed)
    binder = CommonLabelBinder(spec["batch_size"], args.seed)
    init = initialize_reference_encoders(clients, groups)
    truth = read_true_modality(dest / "partition" / "true-modality.csv")
    test = test_payload(torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False))
    representatives = [min(client_id for client_id in clients if truth[client_id][1] == name) for name in test["modality_names"]]
    trace = {"method": method, "groups": groups, "initialization": init,
             "initial_server": {key: value.detach().cpu().clone() for key, value in server.state_dict().items()},
             "initial_clients": _client_states(clients),
             "losses": [], "schedule": [], "batch_hashes": [], "metrics": []}

    def measure(round_index):
        trace["metrics"].append({"round": round_index, **evaluate_complete_model(
            server=server, clients_by_id=clients, representative_ids=representatives,
            test_payload=test, group_map=groups, batch_size=spec["batch_size"], device=device)})

    measure(0)
    for round_index in range(1, args.rounds + 1):
        ids = scheduler.sample_round(); weak = binder.bind([clients[client_id] for client_id in ids])
        trace["schedule"].append(ids)
        trace["batch_hashes"].append({"labels": _tensor_hash(weak.labels),
                                      "samples": [_tensor_hash(value) for value in weak.samples]})
        step = split_learning_step(server, optimizer, clients, weak, None, TRAIN_DEFAULTS["max_grad_norm"],
                                   group_ids=torch.tensor([groups[client_id] for client_id in ids], device=device))
        if step is None or not math.isfinite(step.loss): raise RuntimeError(f"invalid step {round_index} for {method}")
        trace["losses"].append(step.loss)
    aggregate_predicted_clusters(clients, groups)
    measure(args.rounds)
    trace["final_server"] = {key: value.detach().cpu().clone() for key, value in server.state_dict().items()}
    trace["final_clients"] = _client_states(clients)
    return trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    iso, kmeans = _run("isodata", args), _run("kmeans_3", args)
    report = {
        "dataset": "pamap2", "seed": args.seed, "rounds": args.rounds,
        "groups_equal": iso["groups"] == kmeans["groups"],
        "reference_equal": sorted(entry["reference_client_id"] for entry in iso["initialization"]["clusters"].values()) == sorted(entry["reference_client_id"] for entry in kmeans["initialization"]["clusters"].values()),
        "initial_server_max_abs_diff": _state_difference(iso["initial_server"], kmeans["initial_server"]),
        "initial_client_max_abs_diff": _all_client_difference(iso["initial_clients"], kmeans["initial_clients"]),
        "schedule_equal": iso["schedule"] == kmeans["schedule"], "batch_hashes_equal": iso["batch_hashes"] == kmeans["batch_hashes"],
        "losses_isodata": iso["losses"], "losses_kmeans_3": kmeans["losses"],
        "loss_max_abs_diff": max(abs(a-b) for a,b in zip(iso["losses"], kmeans["losses"])),
        "metrics_isodata": iso["metrics"], "metrics_kmeans_3": kmeans["metrics"],
        "final_server_max_abs_diff": _state_difference(iso["final_server"], kmeans["final_server"]),
        "final_client_max_abs_diff": _all_client_difference(iso["final_clients"], kmeans["final_clients"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__": main()
