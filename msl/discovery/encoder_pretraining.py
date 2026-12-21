"""Client-local supervised encoder pretraining for fingerprints."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, TensorDataset

from msl.device import resolve_device
from msl.models.encoders import LATENT_DIM, create_encoder, encoder_spec
from msl.protocol import NUM_CLASSES

BASE_SEED = 42


@dataclass(frozen=True)
class PretrainConfig:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    class_weighting: str
    max_grad_norm: float


PRETRAIN_CONFIGS = {
    "uci_har": PretrainConfig(5, 64, 5e-4, 1e-4, "none", 5.0),
    "mhealth": PretrainConfig(5, 64, 5e-4, 1e-4, "inverse_sqrt", 5.0),
    "pamap2": PretrainConfig(5, 64, 3e-4, 1e-4, "inverse_sqrt", 5.0),
    "iemocap": PretrainConfig(5, 32, 2e-4, 1e-4, "inverse_sqrt", 5.0),
}


def set_client_seed(client_index: int) -> int:
    seed = BASE_SEED + int(client_index)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def _dataset(client_payload: dict) -> TensorDataset:
    samples = client_payload["samples"].float()
    labels = client_payload["labels"].long()
    lengths = client_payload.get("sequence_lengths")
    if lengths is None:
        return TensorDataset(samples, labels)
    return TensorDataset(samples, lengths.long(), labels)


def _class_weights(labels: torch.Tensor, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = torch.bincount(labels.cpu().long(), minlength=int(num_classes)).float()
    weights = torch.zeros_like(counts)
    present = counts > 0
    weights[present] = counts[present].rsqrt()
    weights[present] = weights[present] / weights[present].mean()
    return weights.to(device)


class ClientClassifier(nn.Module):
    def __init__(self, dataset: str, client_payload: dict):
        super().__init__()
        self.encoder = create_encoder(dataset, client_payload["encoder_type"], client_payload["input_shape"])
        self.classifier = nn.Linear(LATENT_DIM, NUM_CLASSES[dataset])

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return self.classifier(self.encoder(x, lengths))


class EqualBatches:
    """Keep the shuffled epoch intact, distributing the remainder across batches."""

    def __init__(self, sampler, steps):
        if not 1 <= steps <= len(sampler):
            raise ValueError("pretraining requires a nonempty batch at every step")
        self.sampler, self.steps = sampler, steps

    def __iter__(self):
        indices = list(self.sampler)
        size, remainder = divmod(len(indices), self.steps)
        start = 0
        for i in range(self.steps):
            end = start + size + int(i < remainder)
            yield indices[start:end]
            start = end

    def __len__(self):
        return self.steps


def pretrain_client_encoder(dataset: str, client_payload: dict, client_index: int,
                            device: str | torch.device = "auto", *, equal_steps: int | None = None):
    cfg = PRETRAIN_CONFIGS[str(dataset)]
    seed = set_client_seed(client_index)
    device = torch.device(device) if isinstance(device, torch.device) else resolve_device(device)
    model = ClientClassifier(dataset, client_payload).to(device)
    generator = torch.Generator()
    generator.manual_seed(seed)
    local = _dataset(client_payload)
    if equal_steps is None:
        loader = DataLoader(local, batch_size=cfg.batch_size, shuffle=True, generator=generator)
    else:
        sampler = EqualBatches(RandomSampler(local, generator=generator), equal_steps)
        loader = DataLoader(local, batch_sampler=sampler, generator=generator)
    labels = client_payload["labels"].long()
    weight = _class_weights(labels, NUM_CLASSES[dataset], device) if cfg.class_weighting == "inverse_sqrt" else None
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    model.train()
    total_loss = 0.0
    steps = 0
    for _ in range(cfg.epochs):
        for batch in loader:
            if len(batch) == 2:
                xb, yb = batch
                lengths = None
            else:
                xb, lengths, yb = batch
                lengths = lengths.to(device)
            loss = loss_fn(model(xb.to(device), lengths), yb.to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            total_loss += float(loss.item())
            steps += 1
    return model.encoder.cpu(), {
        "client_id": client_payload["client_id"],
        "epochs": cfg.epochs,
        "seed": seed,
        "loss": total_loss / max(1, steps),
    }


def checkpoint_payload(dataset: str, client_payload: dict, encoder: nn.Module) -> dict:
    spec = encoder_spec(dataset, str(client_payload["encoder_type"]))
    payload = {
        "client_id": str(client_payload["client_id"]),
        "encoder_type": spec.encoder_type,
        "input_shape": [int(value) for value in client_payload["input_shape"]],
        "hidden_dim": LATENT_DIM,
        "state_dict": encoder.cpu().state_dict(),
    }
    if client_payload.get("sequence_lengths") is not None:
        payload["uses_sequence_lengths"] = True
    return payload


def latent_table(encoder: nn.Module, client_payload: dict, batch_size: int, device: str | torch.device = "auto"):
    device = torch.device(device) if isinstance(device, torch.device) else resolve_device(device)
    encoder = encoder.to(device)
    encoder.eval()
    samples = client_payload["samples"].float()
    labels = client_payload["labels"].cpu().numpy().astype(int)
    lengths = client_payload.get("sequence_lengths")
    latents = []
    with torch.no_grad():
        for start in range(0, int(samples.shape[0]), int(batch_size)):
            end = min(start + int(batch_size), int(samples.shape[0]))
            xb = samples[start:end].to(device)
            length_batch = None if lengths is None else lengths[start:end].long().to(device)
            latents.append(encoder(xb, length_batch).cpu().numpy().astype(np.float32))
    if not latents:
        raise ValueError(f"empty client: {client_payload['client_id']}")
    return np.concatenate(latents, axis=0), labels
