"""Supervised group FedAvg after discovery, before sample-aligned training."""
from __future__ import annotations

from dataclasses import asdict
from math import isfinite

import torch
from torch import nn
from torch.utils.data import DataLoader

from msl.discovery.encoder_pretraining import (
    BASE_SEED, PRETRAIN_CONFIGS, ClientClassifier, _class_weights, _dataset, set_client_seed,
)
from msl.protocol import NUM_CLASSES


def _local_epoch(model, loader, criterion, cfg, device):
    """Each participant starts a fresh Adam optimizer on the broadcast weights."""
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    losses = torch.zeros((), dtype=torch.float64, device=device)
    for batch in loader:
        x, y = batch[0].to(device), batch[-1].to(device)
        lengths = batch[1].to(device) if len(batch) == 3 else None
        optimizer.zero_grad()
        loss = criterion(model(x, lengths), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        optimizer.step()
        losses += loss.detach()
    return float(losses.item())


@torch.no_grad()
def _accumulate(sums, local, count):
    """Accumulate a classifier update before recycling the single local model."""
    for name, tensor in local.items():
        if tensor.is_floating_point():
            if name not in sums:
                sums[name] = torch.zeros_like(tensor, dtype=torch.float64)
            sums[name].add_(tensor, alpha=count)
        elif name not in sums:
            sums[name] = tensor.clone()
        elif name.endswith("num_batches_tracked"):
            # All clients started with the same counter. Keep the longest local path.
            torch.maximum(sums[name], tensor, out=sums[name])
        elif not torch.equal(sums[name], tensor):
            raise ValueError(f"cannot average inconsistent discrete buffer {name}")


def train_group(ds, members, device):
    """Return the encoder and audit for a group of (index, local payload) pairs.

    The same random classifier is broadcast to all members in the first round.
    Subsequent rounds broadcast the aggregate including the head and BN buffers.
    The head is discarded only after the last aggregation. Transfer accounting
    assumes unicast of every state tensor each way, excluding protocol overhead
    and any distribution of the final encoder for the downstream training stage.
    """
    cfg = PRETRAIN_CONFIGS[ds]
    members = sorted(members, key=lambda pair: pair[1]["client_id"])
    if (not members or len({i for i, _ in members}) != len(members)
            or len({c["client_id"] for _, c in members}) != len(members)):
        raise ValueError("expected distinct clients and indices in a nonempty group")
    first_index, first = members[0]
    seed = set_client_seed(first_index)
    model = ClientClassifier(ds, first).to(device).train()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    state_bytes = sum(t.element_size()*t.numel() for t in state.values())
    clients, loaders = [], []
    for index, client in members:
        if (client["encoder_type"] != first["encoder_type"]
                or tuple(client["input_shape"]) != tuple(first["input_shape"])):
            raise ValueError("incompatible encoders in one predicted group")
        local = _dataset(client)
        if not len(local):
            raise ValueError("empty pretraining shard")
        # Keep each loader alive for the whole run so the permutation advances
        # exactly as it does across epochs of independent local pretraining.
        shuffle_seed = BASE_SEED + int(index)
        loader = DataLoader(local, batch_size=cfg.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(shuffle_seed))
        weights = (_class_weights(client["labels"], NUM_CLASSES[ds], device)
                   if cfg.class_weighting == "inverse_sqrt" else None)
        loaders.append((loader, nn.CrossEntropyLoss(weight=weights)))
        clients.append(dict(client_id=client["client_id"], seed=shuffle_seed, samples=len(local),
                            steps=len(loader)*cfg.epochs))
    total = sum(c["samples"] for c in clients)
    steps = sum(c["steps"] for c in clients)
    history = []
    for epoch in range(cfg.epochs):
        sums, losses = {}, []
        for loader, criterion in loaders:
            model.load_state_dict(state)
            loss_sum = _local_epoch(model, loader, criterion, cfg, device)
            if not isfinite(loss_sum):
                raise ValueError("nonfinite local training loss")
            losses.append(loss_sum)
            _accumulate(sums, model.state_dict(), len(loader.dataset))
        for name, tensor in sums.items():
            state[name].copy_(tensor.div_(total) if tensor.is_floating_point() else tensor)
        history.append(dict(round=epoch+1, loss=sum(losses)/(steps//cfg.epochs)))
    model.load_state_dict(state)
    model.zero_grad(set_to_none=True)
    traffic = cfg.epochs*len(clients)*state_bytes
    audit = dict(rounds=cfg.epochs, steps=steps, examples=total*cfg.epochs, seed=seed,
                 loss=sum(r["loss"] for r in history)/cfg.epochs, config=asdict(cfg),
                 clients=clients, history=history, state_bytes=state_bytes,
                 up_bytes=traffic, down_bytes=traffic)
    return model.encoder.cpu(), audit
