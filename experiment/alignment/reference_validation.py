"""Rank client encoders using subject-held-out local proxy classifiers.

Use only training subjects to choose a shared validation split. The proxy
classifier is discarded after scoring, leaving the full-shard weights intact.
"""
from __future__ import annotations

import random

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from msl.device import resolve_device
from msl.discovery.encoder_pretraining import (
    BASE_SEED, PRETRAIN_CONFIGS, ClientClassifier, _class_weights, _dataset, set_client_seed,
)
from msl.protocol import NUM_CLASSES


def validation_subjects(subjects: torch.Tensor) -> tuple[int, ...]:
    """Draw about one fifth of a training fold's distinct subjects once."""
    if subjects.ndim != 1 or subjects.unique().numel() < 2:
        raise ValueError("expected at least two training subjects")
    people = subjects.unique(sorted=True).tolist()
    n = max(1, round(len(people) / 5))
    return tuple(sorted(random.Random(BASE_SEED).sample(people, n)))


def _forward(model, batch, device):
    lengths = batch[1].to(device) if len(batch) == 3 else None
    return model(batch[0].to(device), lengths), batch[-1].to(device)


def score_client(ds, client_index, client, subjects, device, held_out=None):
    """Refit the local classifier on the fitting subjects and score the rest.

    subjects must follow the local row order. If a fold-wide holdout is supplied,
    each client validates on its intersection with that set.
    """
    labels = client["labels"]
    if subjects.ndim != 1 or subjects.shape != labels.shape:
        raise ValueError("expected one subject per local label")
    if held_out is None:
        held_out = validation_subjects(subjects)
    people = subjects.detach().cpu()
    mask = torch.isin(people, torch.as_tensor(list(held_out), dtype=people.dtype))
    train = torch.where(~mask)[0].tolist()
    validation = torch.where(mask)[0].tolist()
    if not train or not validation:
        raise ValueError("both fitting and validation subjects must occur locally")

    cfg = PRETRAIN_CONFIGS[ds]
    seed = set_client_seed(client_index)
    device = resolve_device(device)
    model = ClientClassifier(ds, client).to(device)
    local = _dataset(client)
    loader = DataLoader(Subset(local, train), batch_size=cfg.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    weight = (_class_weights(labels[train], NUM_CLASSES[ds], device)
              if cfg.class_weighting == "inverse_sqrt" else None)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    model.train()
    steps = 0
    for _ in range(cfg.epochs):
        for batch in loader:
            logits, target = _forward(model, batch, device)
            loss = loss_fn(logits, target)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            steps += 1

    model.eval()
    correct = 0
    with torch.inference_mode():
        for batch in DataLoader(Subset(local, validation), batch_size=cfg.batch_size):
            logits, target = _forward(model, batch, device)
            if not torch.isfinite(logits).all():
                raise ValueError("non-finite validation logits")
            correct += int((logits.argmax(dim=1) == target).sum().item())
    return dict(accuracy=correct / len(validation), correct=correct,
                train_rows=len(train), validation_rows=len(validation),
                train_subjects=people[~mask].unique().numel(), held_subjects=people[mask].unique().numel(),
                seed=seed, epochs=cfg.epochs, steps=steps)
