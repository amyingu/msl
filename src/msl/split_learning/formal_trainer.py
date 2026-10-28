"""Formal MSL training: discovered groups, ten-round aggregation, paired testing."""
from __future__ import annotations
from pathlib import Path
import torch
import json

from msl.protocol import DATASETS, NUM_CLASSES, ROUNDS, TRAIN_DEFAULTS
from msl.device import resolve_device
from msl.datasets.pipeline import read_true_modality, test_payload
from msl.split_learning.common import _load_assignments, _load_clients, clustered_server_seed, stable_seed, seed_all, scheduling_plan
from msl.split_learning.scheduling import RandomScheduler, FixedBudgetGroupRoundRobinScheduler, canonicalize_groups
from msl.split_learning.binding import CommonLabelBinder
from msl.models.server import Stage3Server
from msl.split_learning.split_learning import split_learning_step
from msl.split_learning.aggregation import aggregate_predicted_clusters, initialize_reference_encoders
from msl.evaluation.model import evaluate_complete_model
from msl.evaluation.csv import existing_complete, write_formal_csv_atomic

EVAL_EVERY = 10
FIELDS = ("round", "accuracy", "macro_f1", "weighted_f1")

def train_formal(dataset: str, condition: str, seed: int, source_root: Path,
                 results_root: Path, device: str = "auto", *, rounds: int = ROUNDS,
                 eval_every: int = EVAL_EVERY) -> Path:
    if int(rounds) < 0 or int(rounds) % int(eval_every):
        raise ValueError("rounds must be a non-negative multiple of eval_every")
    spec = DATASETS[dataset]
    dest = Path(source_root) / dataset
    output = Path(results_root) / dataset / condition / f"seed_{seed}.csv"
    if output.exists():
        if existing_complete(output, int(rounds), int(eval_every)):
            return output
        raise ValueError(f"incomplete or invalid result exists: {output}")
    device_t = resolve_device(device)
    method = "random" if condition == "random" else condition
    clients_list = _load_clients(dataset, dest, method, device_t, spec)
    clients = {c.client_id: c for c in clients_list}
    truth = read_true_modality(dest / "partition" / "true-modality.csv")
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    test = test_payload(payload)
    names = list(test["modality_names"])
    # Truth is used solely to select the fixed test-input representative.
    representative_ids = []
    for name in names:
        matching = sorted(cid for cid in clients if str(truth[cid][1]) == str(name))
        if not matching:
            raise RuntimeError(f"No test representative for {name}")
        representative_ids.append(matching[0])
    discovered = None if condition == "random" else canonicalize_groups(
        {client.client_id: int(client.pred_cluster) for client in clients_list}
    )
    if condition == "random":
        # ISODATA provides only the scalar B budget, never a client-to-cluster
        # mapping. Random uses slot-free uniform mean fusion.
        isodata_assignments = _load_assignments(dest / "clustering" / "assignments.csv", "isodata")
        budget = len(set(isodata_assignments.values()))
        if budget <= 0:
            raise RuntimeError("ISODATA produced no scheduling budget")
        groups = None
        slot_count = 0
        scheduler = RandomScheduler(sorted(clients), budget, seed)
    else:
        groups = discovered
        _, budget = scheduling_plan(condition, 1, groups)
        slot_count = len(set(groups.values()))
        scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
    # Random retains its separately defined protocol. Clustered methods share
    # a method-label-invariant server/Dropout seed when dataset, seed and K match.
    seed_all(stable_seed(seed, "formal", dataset, condition, slot_count)
             if condition == "random" else clustered_server_seed(seed, dataset, slot_count))
    server = Stage3Server(NUM_CLASSES[dataset], spec["dropout"], num_slots=slot_count,
                          fusion_mode="uniform_mean" if condition == "random" else "group_slots").to(device_t)
    optimizer = torch.optim.AdamW(server.parameters(), lr=spec["server_lr"],
                                 weight_decay=TRAIN_DEFAULTS["weight_decay"])
    binder = CommonLabelBinder(spec["batch_size"], seed)
    initialization_audit = None if condition == "random" else initialize_reference_encoders(clients, groups)

    def measure(index):
        values = evaluate_complete_model(server=server, clients_by_id=clients,
                                         representative_ids=representative_ids,
                                         test_payload=test, group_map=groups,
                                         batch_size=spec["batch_size"], device=device_t)
        return {"round": index, **values}

    rows, aggregation_audit = [measure(0)], []
    for round_index in range(1, int(rounds) + 1):
        ids = scheduler.sample_round()
        weak = binder.bind([clients[cid] for cid in ids])
        gids = None if groups is None else torch.tensor([groups[cid] for cid in ids], device=device_t, dtype=torch.long)
        split_learning_step(server, optimizer, clients, weak, None,
                            TRAIN_DEFAULTS["max_grad_norm"], group_ids=gids)
        if round_index % int(eval_every) == 0:
            if condition != "random":
                aggregation_audit.append({"round": round_index, **aggregate_predicted_clusters(clients, groups)})
            rows.append(measure(round_index))
    result = write_formal_csv_atomic(output, rows, int(rounds), int(eval_every))
    if condition != "random":
        audit_path = output.with_suffix(".aggregation.json")
        audit_path.write_text(json.dumps(aggregation_audit, indent=2) + "\n", encoding="utf-8")
        output.with_suffix(".initialization.json").write_text(
            json.dumps(initialization_audit, indent=2) + "\n", encoding="utf-8"
        )
    return result
