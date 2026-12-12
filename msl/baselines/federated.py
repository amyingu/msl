"""Known-modality FedAvg with late fusion or COOL-inspired client selection and fusion."""
from __future__ import annotations

import copy
from collections import defaultdict
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from msl.baselines.audit import save_audit
from msl.baselines.cool.fusion import CrossModalFusion, resample_features
from msl.baselines.cool.mocs import MOCS
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world
from msl.datasets.pipeline import read_true_modality, test_payload
from msl.device import resolve_device
from msl.evaluation.csv import existing_complete, expected_rounds, write_formal_csv_atomic
from msl.models.encoders import LATENT_DIM
from msl.protocol import DATASETS, EVAL_EVERY, FEDERATED_METHODS, NUM_CLASSES, ROUNDS, TRAIN_DEFAULTS
from msl.split_learning.common import _load_assignments, _load_clients, seed_all, stable_seed
from msl.split_learning.scheduling import RandomScheduler


@torch.no_grad()
def average_states(states, weights):
    """Aggregate one modality. Integer counters must agree after the same local step."""
    if not states or len(weights) != len(states) or min(weights) <= 0:
        raise ValueError("each local state needs a positive weight")
    total = sum(weights)
    averaged = {}
    for key, first in states[0].items():
        if first.is_floating_point():
            value = torch.zeros_like(first)
            for state, weight in zip(states, weights):
                value.add_(state[key], alpha=weight / total)
        else:
            if any(not torch.equal(first, state[key]) for state in states[1:]):
                raise ValueError(f"inconsistent counter: {key}")
            value = first.clone()
        averaged[key] = value
    return averaged


def late_fusion(logits):
    return torch.stack([value.softmax(dim=-1) for value in logits]).mean(dim=0)


def _metrics(target, predictions):
    return dict(accuracy=float(accuracy_score(target, predictions)),
                macro_f1=float(f1_score(target, predictions, average="macro", zero_division=0)),
                weighted_f1=float(f1_score(target, predictions, average="weighted", zero_division=0)))


@torch.no_grad()
def _evaluate(models, test, batch, device, fusion, projection):
    predictions = []
    single = {name: [] for name in models}
    for model in models.values():
        model.eval()
    if fusion is not None:
        fusion.eval()
    target = test["label"].long().tolist()
    lengths = test.get("modality_lengths")
    for offset in range(0, len(target), batch):
        window = slice(offset, offset + batch)
        features, logits = {}, []
        for name, model in models.items():
            x = test["modalities"][name][window].to(device)
            size = lengths[name][window].to(device) if lengths is not None else None
            h = model["encoder"](x, size)
            scores = model["head"](h)
            single[name].extend(scores.argmax(1).tolist())
            logits.append(scores)
            if fusion is not None:
                features[name] = h @ projection
        output = late_fusion(logits) if fusion is None else fusion(features)
        if not torch.isfinite(output).all():
            raise FloatingPointError("nonfinite federated prediction")
        predictions.extend(output.argmax(1).tolist())
    return _metrics(target, predictions), {name: _metrics(target, pred) for name, pred in single.items()}


def _local_update(client, global_model, spec, generator):
    # Every selected client starts from the *same* round-start group state.
    model = copy.deepcopy(global_model).train()
    for module in model.modules():
        if isinstance(module, nn.GRU):
            module.flatten_parameters()
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["client_lr"],
                                  weight_decay=TRAIN_DEFAULTS["weight_decay"])
    n, batch = len(client.labels), spec["batch_size"]
    indices = (torch.randperm(n, generator=generator)[:batch] if n >= batch else
               torch.randint(n, (batch,), generator=generator)).to(client.labels.device)
    lengths = None if client.sequence_lengths is None else client.sequence_lengths[indices]
    y = client.labels[indices]
    hidden = model["encoder"](client.samples[indices], lengths)
    loss = nn.functional.cross_entropy(model["head"](hidden), y)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite federated local loss")
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), TRAIN_DEFAULTS["max_grad_norm"])
    optimizer.step()
    return model, hidden.detach(), y


@torch.no_grad()
def _observe(mocs, cid, index, local, reference, hidden, labels, projection):
    changes = [(a - b).square().sum() for a, b in zip(local["encoder"].parameters(),
                                                      reference["encoder"].parameters())]
    degree = float(torch.stack(changes).sum().sqrt()) / sum(p.numel() for p in local["encoder"].parameters())
    expertise = local["head"].weight.grad.norm(dim=1).softmax(0).cpu()
    mocs.observe(cid, index, degree, expertise.tolist())
    labels = labels.cpu()
    weights = expertise[labels].clamp_min(1e-8) * max(mocs.degree[cid], 1e-8)
    return hidden @ projection, labels, weights


def train_federated(dataset: str, method: str, seed: int, source_root: Path, results_root: Path,
                    device="auto", *, rounds=ROUNDS, eval_every=EVAL_EVERY, multiplier=1) -> Path:
    if method not in FEDERATED_METHODS:
        raise ValueError(f"unknown federated method: {method}")
    expected_rounds(rounds, eval_every)
    output = Path(results_root) / dataset / method / f"seed_{seed}.csv"
    if existing_complete(output, rounds, eval_every):
        return output
    device = resolve_device(device)
    root, spec = Path(source_root) / dataset, DATASETS[dataset]
    # Only the scalar budget comes from discovery. Neither baseline uses predicted memberships.
    assignments = _load_assignments(root / "discovery" / "assignments.csv", "isodata")
    budget = multiplier * len(set(assignments.values()))
    clients = {c.client_id: c for c in _load_clients(dataset, root, "random", device, spec)}
    truth = read_true_modality(root / "formal_modality.csv")
    test = test_payload(torch.load(root / "dataset.pt", map_location="cpu", weights_only=False))
    names = list(test["modality_names"])
    groups = {name: sorted(cid for cid in clients if truth[cid][1] == name) for name in names}
    if any(not ids for ids in groups.values()) or sum(map(len, groups.values())) != len(clients):
        raise ValueError("every client and test modality must have a known group")
    seed_all(stable_seed(seed, dataset, "unimodal_heads"))
    models = {name: nn.ModuleDict(dict(encoder=clients[ids[0]].encoder,
                                       head=nn.Linear(LATENT_DIM, NUM_CLASSES[dataset]).to(device)))
              for name, ids in groups.items()}
    state_bytes = {name: sum(v.numel() * v.element_size() for v in model.state_dict().values())
                   for name, model in models.items()}
    uniform = RandomScheduler(sorted(clients), budget, seed)
    mocs = fusion = projection = None
    rng = torch.Generator().manual_seed(seed)
    audit = dict(method=method, dataset=dataset, seed=seed, budget=budget, batch_size=spec["batch_size"],
                 group_references={name: ids[0] for name, ids in groups.items()}, rounds=[], unimodal=[])
    if method == "cool_inspired":
        world = assign_physical_world(sorted(clients), seed, load_config(), dataset=dataset)
        audit["world_sha256"] = world.digest()
        volumes = {name: sum(p.numel() for p in model["encoder"].parameters()) for name, model in models.items()}
        mocs = MOCS(groups, volumes, world.frequency_hz, budget)
        fusion = CrossModalFusion(names, NUM_CLASSES[dataset]).to(device)
        fusion_opt = torch.optim.AdamW(fusion.parameters(), lr=spec["server_lr"],
                                       weight_decay=TRAIN_DEFAULTS["weight_decay"])
        projection = nn.functional.normalize(torch.randn(LATENT_DIM, LATENT_DIM, generator=rng), dim=0).to(device)

    rows = []

    def evaluate(index):
        metrics, single = _evaluate(models, test, spec["batch_size"], device, fusion, projection)
        rows.append(dict(round=index, **metrics))
        audit["unimodal"].append(dict(round=index, metrics=single))

    evaluate(0)
    for index in range(1, rounds + 1):
        selected = uniform.sample_round() if mocs is None else mocs.select(index)
        pools, weights, observations = defaultdict(list), defaultdict(list), defaultdict(list)
        model_bytes = feature_bytes = 0
        for cid in selected:
            client, name = clients[cid], truth[cid][1]
            sampler = torch.Generator().manual_seed(stable_seed(seed, dataset, index, cid))
            local, hidden, labels = _local_update(client, models[name], spec, sampler)
            pools[name].append(local.state_dict())
            weights[name].append(len(client.labels) if mocs is None else 1)
            model_bytes += state_bytes[name]
            if mocs is not None:
                observations[name].append(_observe(mocs, cid, index, local, models[name], hidden, labels, projection))
                feature_bytes += hidden.numel() * hidden.element_size() + labels.numel() * labels.element_size()
        for name, states in pools.items():
            models[name].load_state_dict(average_states(states, weights[name]))
        synthetic = resample_features(names, observations, rng) if fusion is not None else None
        count, reason = 0, None
        if synthetic is not None:
            features, labels = synthetic
            count = len(labels)
            fusion.train()
            fusion_opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(fusion(features), labels.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite COOL fusion loss")
            loss.backward()
            nn.utils.clip_grad_norm_(fusion.parameters(), TRAIN_DEFAULTS["max_grad_norm"])
            fusion_opt.step()
        elif mocs is not None:
            reason = "missing_modality" if len(pools) < len(names) else "no_common_label"
        audit["rounds"].append(dict(round=index, selected=selected,
                                    quotas={k: len(pools[k]) for k in names}, aggregation_weights=dict(weights),
                                    model_bytes_each_direction=model_bytes, feature_label_bytes=feature_bytes,
                                    synthetic_samples=count, fusion_updates=int(count > 0), skip_reason=reason))
        if index % eval_every == 0:
            evaluate(index)
    save_audit(output, audit)
    return write_formal_csv_atomic(output, rows, rounds, eval_every)
