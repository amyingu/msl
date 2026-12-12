"""Cross-modal attention trained on class-aligned synthetic features.

Equation (18) of COOL fuses a query modality with a key/value modality.
With one pooled vector per modality, the module attends over the modality
set and classifies the concatenated pairwise outputs.
"""

from __future__ import annotations

import torch
from torch import nn


class CrossModalFusion(nn.Module):
    def __init__(self, modalities: list[str], num_classes: int, dim: int = 64) -> None:
        super().__init__()
        if len(modalities) < 2:
            raise ValueError("COOL fusion needs at least two modalities")
        self.modalities = list(modalities)
        self.dim = int(dim)
        self.project = nn.ModuleDict({name: nn.Linear(128, self.dim) for name in self.modalities})
        self.query = nn.Linear(self.dim, self.dim, bias=False)
        self.key = nn.Linear(self.dim, self.dim, bias=False)
        self.value = nn.Linear(self.dim, self.dim, bias=False)
        pairs = len(self.modalities) * (len(self.modalities) - 1)
        self.norm = nn.LayerNorm(self.dim)
        self.output = nn.Linear(self.dim * pairs, int(num_classes))

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = torch.stack([self.project[name](features[name]) for name in self.modalities], dim=1)
        query = self.query(tokens)
        key = self.key(tokens)
        value = self.value(tokens)
        scale = self.dim ** 0.5
        weights = torch.softmax(torch.matmul(query, key.transpose(-1, -2)) / scale, dim=-1)
        mixed = torch.matmul(weights, value)
        fused = []
        for source in range(len(self.modalities)):
            for target in range(len(self.modalities)):
                if source == target:
                    continue
                fused.append(self.norm(mixed[:, source, :] + tokens[:, target, :]))
        return self.output(torch.cat(fused, dim=-1))


SYNTHETIC_PER_CLASS = 4


def resample_features(names, observations, generator):
    """Independently resample detached, current-round examples for each common label."""
    if not all(observations.get(name) for name in names):
        return None
    pools = {}
    for name in names:
        features, labels, weights = zip(*observations[name])
        pools[name] = (torch.cat(features).detach(), torch.cat(labels), torch.cat(weights))
    common = set.intersection(*(set(y.tolist()) for _, y, _ in pools.values()))
    if not common:
        return None
    labels = torch.tensor(sorted(common), dtype=torch.long).repeat_interleave(SYNTHETIC_PER_CLASS)
    features = {}
    for name, (hidden, target, weights) in pools.items():
        draws = []
        for label in sorted(common):
            candidates = torch.where(target == label)[0]
            offsets = torch.multinomial(weights[candidates], SYNTHETIC_PER_CLASS,
                                        replacement=True, generator=generator)
            draws.append(candidates[offsets])
        features[name] = hidden[torch.cat(draws).to(hidden.device)]
    return features, labels
