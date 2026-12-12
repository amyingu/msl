"""Paired M1 ablation of client fine-tuning and cross-cluster scheduling."""
from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from msl.datasets.pipeline import read_true_modality, test_payload
from msl.device import resolve_device
from msl.evaluation.csv import expected_rounds, validate_formal_csv, write_formal_csv_atomic
from msl.evaluation.model import evaluate_complete_model
from msl.models.server import Stage3Server
from msl.protocol import DATASETS, NUM_CLASSES, TRAIN_DEFAULTS
from msl.split_learning.aggregation import aggregate_predicted_clusters, initialize_reference_encoders
from msl.split_learning.binding import CommonLabelBinder
from msl.split_learning.common import _load_clients, clustered_server_seed, seed_all
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, RandomScheduler, canonicalize_groups
from msl.split_learning.step import split_learning_step


def _digest(modules):
    """Include BatchNorm statistics and counters as well as trainable tensors."""
    digest = hashlib.sha256()
    for name, module in sorted(modules.items()):
        for key, value in module.state_dict().items():
            digest.update(f"{name}/{key}/{value.dtype}/{tuple(value.shape)}".encode())
            digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def _encoders(clients):
    return _digest({cid: client.encoder for cid, client in clients.items()})


@torch.no_grad()
def _fixed_features(clients, batch):
    return torch.stack([
        clients[cid].encoder(x, lengths)
        for cid, x, lengths in zip(batch.client_ids, batch.samples, batch.sequence_lengths)
    ], dim=1)


def _frozen_step(server, optimizer, features, mask, gids, labels):
    optimizer.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(server(features, mask, gids), labels)
    loss.backward()
    nn.utils.clip_grad_norm_(server.parameters(), TRAIN_DEFAULTS["max_grad_norm"], error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def train_encoder_pair(dataset: str, seed: int, sampling: str, source: Path, destination: Path,
                       device: str, rounds: int, eval_every: int) -> None:
    """Use one binder and one batch for the two arms. Only the live arm aggregates."""
    if sampling not in ("grouped", "uniform") or rounds < 1:
        raise ValueError("Expected grouped or uniform sampling and positive rounds")
    checkpoints = expected_rounds(rounds, eval_every)
    out = destination / dataset / sampling
    paths = {arm: out / arm / f"seed_{seed}.csv" for arm in ("trainable", "frozen")}
    audit = out / f"seed_{seed}.json"
    if audit.exists():
        for path in paths.values():
            validate_formal_csv(path, rounds, eval_every)
        print(f"Already complete: {dataset} {sampling} seed={seed}", flush=True)
        return

    dev = resolve_device(device)
    spec = DATASETS[dataset]
    root = source / dataset
    clients = {c.client_id: c for c in _load_clients(dataset, root, "isodata", dev, spec)}
    groups = canonicalize_groups({cid: c.pred_cluster for cid, c in clients.items()})
    budget = len(set(groups.values()))
    scheduler = (FixedBudgetGroupRoundRobinScheduler(groups, budget, seed) if sampling == "grouped"
                 else RandomScheduler(sorted(clients), budget, seed))
    binder = CommonLabelBinder(spec["batch_size"], seed)
    # As in train_formal, true modality names only select paired holdout inputs.
    truth = read_true_modality(root / "formal_modality.csv")
    test = test_payload(torch.load(root / "dataset.pt", map_location="cpu", weights_only=False))
    representatives = [min(cid for cid in clients if truth[cid][1] == name)
                       for name in test["modality_names"]]
    seed_all(clustered_server_seed(seed, dataset, budget))
    server = Stage3Server(NUM_CLASSES[dataset], spec["dropout"], num_slots=budget).to(dev)
    fixed_server = deepcopy(server)
    optimizer, fixed_optimizer = [
        torch.optim.AdamW(model.parameters(), lr=spec["server_lr"], weight_decay=TRAIN_DEFAULTS["weight_decay"])
        for model in (server, fixed_server)
    ]
    initialize_reference_encoders(clients, groups)
    frozen = {cid: replace(c, encoder=deepcopy(c.encoder).eval().requires_grad_(False), optimizer=None)
              for cid, c in clients.items()}
    for client in frozen.values():
        for module in client.encoder.modules():
            if isinstance(module, nn.GRU):
                module.flatten_parameters()
    initial_encoders = _encoders(clients)
    initial_server = _digest({"server": server})
    if initial_encoders != _encoders(frozen) or initial_server != _digest({"server": fixed_server}):
        raise RuntimeError("Mismatched initial states")

    def evaluate(model, participants, index):
        metrics = evaluate_complete_model(server=model, clients_by_id=participants,
                                          representative_ids=representatives, test_payload=test,
                                          group_map=groups, batch_size=spec["batch_size"], device=dev)
        return {"round": index, **metrics}

    # Record the RNG state just before each live server forward. Delay replay
    # until the live run finishes: resetting CUDA state can affect cuDNN GRU
    # dropout even when restoring the generator's original state afterwards.
    cuda = dev.type == "cuda"
    server_rng = []
    replay = []

    def capture_rng(module, inputs):
        if module.training:
            server_rng.append(torch.cuda.get_rng_state(dev) if cuda else torch.get_rng_state())

    hook = server.register_forward_pre_hook(capture_rng)
    live_rows = [evaluate(server, clients, 0)]
    coverage = 0
    schedule = hashlib.sha256()
    for index in range(1, rounds + 1):
        ids = scheduler.sample_round()
        schedule.update((",".join(ids) + "\n").encode())
        batch = binder.bind([clients[cid] for cid in ids])
        selected = [groups[cid] for cid in ids]
        coverage += len(set(selected)) == budget
        gids = torch.tensor(selected, dtype=torch.long, device=dev)
        result = split_learning_step(server, optimizer, clients, batch, None, TRAIN_DEFAULTS["max_grad_norm"],
                                     group_ids=gids, verify_client_updates=index == 1)
        if result is None or result.updated_client_ids != ids or not math.isfinite(result.loss):
            raise RuntimeError(f"Failed client update at round {index}")
        replay.append((_fixed_features(frozen, batch), batch.mask, gids, batch.labels))
        if index in checkpoints:
            aggregate_predicted_clusters(clients, groups)
            live_rows.append(evaluate(server, clients, index))
    hook.remove()
    fixed_rows = [evaluate(fixed_server, frozen, 0)]
    if live_rows[0] != fixed_rows[0]:
        raise RuntimeError("Mismatched round-zero evaluation")
    for index, (rng, data) in enumerate(zip(server_rng, replay, strict=True), start=1):
        if cuda:
            torch.cuda.set_rng_state(rng, dev)
        else:
            torch.set_rng_state(rng)
        loss = _frozen_step(fixed_server, fixed_optimizer, *data)
        if not math.isfinite(loss):
            raise RuntimeError(f"Nonfinite frozen loss at round {index}")
        if index in checkpoints:
            fixed_rows.append(evaluate(fixed_server, frozen, index))
    final_frozen = _encoders(frozen)
    final_live = _encoders(clients)
    if final_frozen != initial_encoders or final_live == initial_encoders:
        raise RuntimeError("Encoder state check failed")
    if any(_digest({"server": model}) == initial_server for model in (server, fixed_server)):
        raise RuntimeError("Server did not update")
    if sampling == "grouped" and coverage != rounds:
        raise RuntimeError("Grouped scheduler missed a predicted cluster")
    for name, rows in (("trainable", live_rows), ("frozen", fixed_rows)):
        write_formal_csv_atomic(paths[name], rows, rounds, eval_every)
    record = dict(dataset=dataset, seed=seed, sampling=sampling, paired_updates=rounds,
                  eval_every=eval_every, batch_size=spec["batch_size"], clients_per_round=budget,
                  full_cluster_rounds=coverage, schedule_sha256=schedule.hexdigest(),
                  initial_server_sha256=initial_server, initial_encoders_sha256=initial_encoders,
                  final_frozen_sha256=final_frozen, final_trainable_sha256=final_live,
                  device=torch.cuda.get_device_name(dev) if cuda else str(dev), torch=torch.__version__)
    tmp = audit.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    tmp.replace(audit)
    print(f"{dataset} {sampling} seed={seed} R{rounds} trainable={live_rows[-1]['accuracy']:.4f} "
          f"frozen={fixed_rows[-1]['accuracy']:.4f} coverage={coverage}/{rounds}", flush=True)
