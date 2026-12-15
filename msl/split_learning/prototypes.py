"""Opt-in server initialization from local training-class means."""
from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from msl.protocol import TRAIN_DEFAULTS
from msl.split_learning.common import stable_seed

WINDOWS_PER_CLASS = 8


def class_table(z, labels, classes):
    means = z.new_zeros((classes, z.size(1)))
    available = torch.bincount(labels, minlength=classes) > 0
    for label in available.nonzero().flatten().tolist():
        means[label] = z[labels == label].mean(0)
    return means, available


@torch.no_grad()
def client_means(client, classes: int, batch_size: int):
    """Compute a dense class table on local training examples only."""
    encoder = client.encoder
    before = encoder.training
    encoder.eval()
    try:
        embeddings = []
        for start in range(0, len(client.labels), batch_size):
            batch = slice(start, start + batch_size)
            lengths = None if client.sequence_lengths is None else client.sequence_lengths[batch]
            embeddings.append(encoder(client.samples[batch], lengths))
        if not embeddings:
            raise ValueError("empty reference client")
        return class_table(torch.cat(embeddings), client.labels, classes)
    finally:
        encoder.train(before)


def prime_server(server, optimizer, clients, groups, classes, batch_size, steps, max_grad_norm):
    """Use the same reference encoders as cluster initialization, never test representatives.

    Class masks were already sent at discovery. A missing class in one slot
    does not suppress its observations from other slots.
    """
    refs = [min(cid for cid, group in groups.items() if group == slot)
            for slot in sorted(set(groups.values()))]
    tables, masks = zip(*(client_means(clients[cid], classes, batch_size) for cid in refs))
    tokens = torch.stack(tables, dim=1)
    fit_means(server, optimizer, tokens, torch.stack(masks, dim=1), batch_size, steps, max_grad_norm)
    return dict(server_updates=steps,
                upload_bytes={cid: t.numel() * t.element_size() for cid, t in zip(refs, tables)},
                local_samples={cid: len(clients[cid].labels) for cid in refs})


def fit_means(server, optimizer, tokens, present, batch_size, steps, max_grad_norm, *, rng=None):
    """Use one present prototype per activity and slot, sampled afresh for a bank."""
    if rng is not None:
        # Pack valid entries first so missing classes are never sampled.
        order = present.long().argsort(dim=2, descending=True, stable=True)
        tokens = tokens.gather(2, order[..., None].expand_as(tokens))
        counts = present.sum(2)
        present = counts > 0
    labels = present.any(1).nonzero().flatten()
    if not labels.numel():
        raise ValueError("no prototype available")
    gids = torch.arange(present.shape[1], device=tokens.device)
    offset = torch.arange(batch_size, device=tokens.device)
    server.train()
    for step in range(steps):
        target = labels[(offset + step) % len(labels)]
        mask = present[target]
        # Occasionally hide one group to discourage reliance on a single sensor.
        hide = (offset % 4 == 0) & (mask.sum(1) > 1)
        mask[hide, ((offset // 4 + step) % len(gids))[hide]] = False
        if rng is None:
            batch = tokens[target]
        else:
            draw = torch.rand(mask.shape, device=tokens.device, generator=rng)
            member = (draw * counts[target]).long()
            batch = tokens[target[:, None], gids[None, :], member]
        logits = server(batch, mask, gids)
        loss = nn.functional.cross_entropy(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite prototype loss")
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(server.parameters(), max_grad_norm)
        optimizer.step()


def stratified_subset(client, seed):
    """Select at most eight training windows per available activity, without replacement."""
    labels = client.labels.detach().cpu()
    if not labels.numel():
        raise ValueError("empty prototype client")
    rng = torch.Generator().manual_seed(stable_seed(seed, client.client_id))
    selected = []
    for label in labels.unique():
        indices = torch.where(labels == label)[0]
        selected.append(indices[torch.randperm(len(indices), generator=rng)[:WINDOWS_PER_CLASS]])
    pick = torch.cat(selected).to(client.labels.device)
    return replace(client, samples=client.samples[pick], labels=client.labels[pick],
                   sequence_lengths=None if client.sequence_lengths is None else client.sequence_lengths[pick])


@torch.no_grad()
def ridge_head(server, tokens, present, batch_size, rng):
    """Initialize the existing linear head using class-balanced draws from the group means."""
    classes, slots, _ = present.shape
    counts = present.sum(2)
    if not counts.any(1).all():
        raise ValueError("ridge head needs at least one client for each activity")
    rank = present.long().argsort(dim=2, descending=True, stable=True)
    gids = torch.arange(slots, device=tokens.device)
    labels = torch.arange(classes, device=tokens.device).repeat(batch_size)
    mask = counts[labels] > 0
    offsets = (torch.rand(mask.shape, generator=rng, device=tokens.device) * counts[labels]).long()
    ids = rank[labels[:, None], gids, offsets]
    samples = tokens[labels[:, None], gids, ids]
    mode = server.training
    server.eval()
    try:
        features = server.backbone(server.fusion(server.project(samples), mask, gids)).double()
    finally:
        server.train(mode)
    # Center for an unpenalized intercept. Scale the penalty with mean feature energy.
    mu = features.mean(dim=0)
    x = features - mu
    y = nn.functional.one_hot(labels, classes).double()
    y -= y.mean(0)
    gram = x.T @ x
    penalty = (0.1 * gram.diagonal().mean()).clamp_min(1e-8)
    gram.diagonal().add_(penalty)
    weight = torch.linalg.solve(gram, x.T @ y).T
    if not torch.isfinite(weight).all() or weight.norm() < 1e-12:
        raise ValueError("degenerate ridge prototype features")
    # Preserve the randomly initialized head's scale for the first split gradients.
    weight = weight * (server.classifier.weight.norm() / weight.norm())
    server.classifier.weight.copy_(weight)
    server.classifier.bias.copy_(-weight @ mu)
    return dict(ridge_penalty=float(penalty), synthetic_rows=len(labels))


def prime_multiple(server, optimizer, clients, groups, classes, batch_size, steps, max_grad_norm, *, seed):
    """After reference synchronization all clients in a group share a latent space."""
    slots = sorted(set(groups.values()))
    members = [sorted(cid for cid, gid in groups.items() if gid == slot) for slot in slots]
    width = max(map(len, members))
    tables, masks, counts, payload = [], [], {}, {}
    for group in members:
        for cid in group:
            subset = stratified_subset(clients[cid], seed)
            table, mask = client_means(subset, classes, batch_size)
            tables.append(table)
            masks.append(mask)
            counts[cid] = len(subset.labels)
            payload[cid] = table.numel() * table.element_size()
        for _ in range(width - len(group)):
            tables.append(torch.zeros_like(table))
            masks.append(torch.zeros_like(mask))
    tokens = torch.stack(tables).view(len(slots), width, classes, -1).permute(2, 0, 1, 3)
    present = torch.stack(masks).view(len(slots), width, classes).permute(2, 0, 1)
    rng = torch.Generator(device=tokens.device).manual_seed(seed)
    extra = {}
    if optimizer is None:
        extra = ridge_head(server, tokens, present, batch_size, rng)
    else:
        fit_means(server, optimizer, tokens, present, batch_size, steps, max_grad_norm, rng=rng)
    return dict(server_updates=steps, upload_bytes=payload, local_samples=counts,
                windows_per_class=WINDOWS_PER_CLASS, sample_seed=seed, **extra)


def prime_transition(server, clients, groups, classes, batch_size, steps, base_lr, seed, *, mode):
    """Initialize by a closed-form solve or a separate temporary optimizer."""
    if mode == "msl_proto_ridge":
        audit = prime_multiple(server, None, clients, groups, classes, batch_size, 0,
                               TRAIN_DEFAULTS["max_grad_norm"], seed=seed)
        return dict(**audit, multi_client=True)
    multi = mode == "msl_proto_v2"
    lr = base_lr * 2
    optimizer = torch.optim.AdamW(server.parameters(), lr=lr, weight_decay=TRAIN_DEFAULTS["weight_decay"])
    args = server, optimizer, clients, groups, classes, batch_size, steps, TRAIN_DEFAULTS["max_grad_norm"]
    if multi:
        audit = prime_multiple(*args, seed=seed)
    else:
        audit = prime_server(*args)
    optimizer.zero_grad(set_to_none=True)
    return dict(**audit, lr=lr, multi_client=multi)
