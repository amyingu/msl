"""Formal MSL training: discovered groups, ten-round aggregation, paired testing."""
from __future__ import annotations
from pathlib import Path
import torch

from msl.baselines.audit import save_audit
from msl.protocol import DATASETS, NUM_CLASSES, ROUNDS, TRAIN_DEFAULTS, scheduling_multipliers
from msl.device import resolve_device
from msl.datasets.pipeline import read_true_modality, test_payload
from msl.split_learning.common import _load_assignments, _load_clients, clustered_server_seed, stable_seed, seed_all, scheduling_plan
from msl.split_learning.scheduling import RandomScheduler, FixedBudgetGroupRoundRobinScheduler, canonicalize_groups
from msl.split_learning.binding import CommonLabelBinder
from msl.split_learning.fusion import UniformMeanFusion
from msl.models.server import Stage3Server
from msl.split_learning.step import split_learning_step
from msl.split_learning.aggregation import aggregate_predicted_clusters, initialize_reference_encoders
from msl.evaluation.model import evaluate_complete_model
from msl.evaluation.csv import existing_complete, write_formal_csv_atomic

EVAL_EVERY = 10
MU_SERVER_UPDATES = 5
FIELDS = ("round", "accuracy", "macro_f1", "weighted_f1")

def train_formal(dataset: str, condition: str, seed: int, source_root: Path,
                 results_root: Path, device: str = "auto", *, rounds: int = ROUNDS,
                 eval_every: int = EVAL_EVERY, multiplier: int = 1) -> Path:
    if int(rounds) < 0 or int(rounds) % int(eval_every):
        raise ValueError("rounds must be a non-negative multiple of eval_every")
    spec = DATASETS[dataset]
    multiplier = int(multiplier)
    if multiplier not in scheduling_multipliers():
        raise ValueError(f"unsupported clients-per-cluster multiplier: {multiplier}")
    dest = Path(source_root) / dataset
    output = Path(results_root) / dataset / condition / f"seed_{seed}.csv"
    if output.exists():
        if existing_complete(output, int(rounds), int(eval_every)):
            return output
        raise ValueError(f"incomplete or invalid result exists: {output}")
    device_t = resolve_device(device)
    method = "isodata" if condition in ("mu_splitfed", "isodata_mean") else condition
    updates = MU_SERVER_UPDATES if condition == "mu_splitfed" else 1
    clients_list = _load_clients(dataset, dest, method, device_t, spec)
    clients = {c.client_id: c for c in clients_list}
    truth = read_true_modality(dest / "formal_modality.csv")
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
        isodata_assignments = _load_assignments(dest / "discovery" / "assignments.csv", "isodata")
        budget = multiplier * len(set(isodata_assignments.values()))
        if budget <= 0:
            raise RuntimeError("ISODATA produced no scheduling budget")
        groups = None
        slot_count = 0
        scheduler = RandomScheduler(sorted(clients), budget, seed)
    else:
        groups = discovered
        _, budget = scheduling_plan(condition, multiplier, groups)
        slot_count = len(set(groups.values()))
        scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
    # Random retains its separately defined protocol. Clustered methods share
    # a method-label-invariant server/Dropout seed when dataset, seed and K match.
    seed_all(stable_seed(seed, "formal", dataset, condition, slot_count)
             if condition == "random" else clustered_server_seed(seed, dataset, slot_count))
    server = Stage3Server(NUM_CLASSES[dataset], spec["dropout"], num_slots=slot_count,
                          fusion_mode="uniform_mean" if condition == "random" else "group_slots").to(device_t)
    if condition == "isodata_mean":
        # Initialize the identical shared backbone and consume the identical RNG stream first.
        server.fusion = UniformMeanFusion()
        server.fusion_mode = "uniform_mean"
    optimizer = torch.optim.AdamW(server.parameters(), lr=spec["server_lr"],
                                 weight_decay=TRAIN_DEFAULTS["weight_decay"])
    binder = CommonLabelBinder(spec["batch_size"], seed)
    if condition != "random":
        initialize_reference_encoders(clients, groups)

    def measure(index):
        values = evaluate_complete_model(server=server, clients_by_id=clients,
                                         representative_ids=representative_ids,
                                         test_payload=test, group_map=groups,
                                         batch_size=spec["batch_size"], device=device_t)
        return {"round": index, **values}

    rows = [measure(0)]
    events = []
    for round_index in range(1, int(rounds) + 1):
        ids = scheduler.sample_round()
        weak = binder.bind([clients[cid] for cid in ids])
        gids = None if groups is None else torch.tensor([groups[cid] for cid in ids], device=device_t, dtype=torch.long)
        step = split_learning_step(server, optimizer, clients, weak, None,
                                   TRAIN_DEFAULTS["max_grad_norm"], group_ids=gids, server_updates=updates)
        if condition == "mu_splitfed":
            events.append(dict(round=round_index, selected=ids, server_updates=updates if step else 0,
                               client_updates=step.updated_client_ids if step else [],
                               server_compute_s=step.server_compute_seconds if step else 0.0,
                               skipped_no_common_labels=weak.skipped_no_common_labels))
        if round_index % int(eval_every) == 0:
            if condition != "random":
                aggregate_predicted_clusters(clients, groups)
            rows.append(measure(round_index))
    if condition == "mu_splitfed":
        save_audit(output, dict(dataset=dataset, method=condition, seed=seed, budget=budget,
                                batch_size=spec["batch_size"], tau=updates, rounds=events))
    result = write_formal_csv_atomic(output, rows, int(rounds), int(eval_every))
    return result
