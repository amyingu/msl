"""Permutation-invariant variable-cardinality fusion modules."""

from __future__ import annotations

import torch
from torch import nn


def _masked_fill_scores(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return scores.masked_fill(~mask, torch.finfo(scores.dtype).min)


class MeanFusion(nn.Module):
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(x.dtype).unsqueeze(-1)
        return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class AttentionFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = _masked_fill_scores(self.score(x).squeeze(-1), mask)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (x * weights).sum(dim=1)


class DeepSetsFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
        self.rho = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
        self.mean = MeanFusion()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.rho(self.mean(self.phi(x), mask))


class SetTransformerFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(128, 4, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))
        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(128)
        self.seed = nn.Parameter(torch.zeros(1, 1, 128))
        self.pma = nn.MultiheadAttention(128, 4, batch_first=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        key_padding_mask = ~mask
        y, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        y = self.norm1(x + y)
        y = self.norm2(y + self.ffn(y))
        seed = self.seed.expand(x.shape[0], -1, -1)
        pooled, _ = self.pma(seed, y, y, key_padding_mask=key_padding_mask, need_weights=False)
        return pooled.squeeze(1)


def create_fusion(name: str) -> nn.Module:
    if name == "mean":
        return MeanFusion()
    if name == "attention":
        return AttentionFusion()
    if name == "deepsets":
        return DeepSetsFusion()
    if name == "set_transformer":
        return SetTransformerFusion()
    raise ValueError(f"unsupported fusion={name!r}")
