"""Permutation-invariant variable-cardinality fusion modules."""

from __future__ import annotations

import torch
from torch import nn


def _masked_fill_scores(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return scores.masked_fill(~mask, torch.finfo(scores.dtype).min)


class MeanFusion(nn.Module):
    def forward(self, x, mask, group_ids=None, group_prototypes=None):
        del group_ids, group_prototypes
        weights = mask.to(x.dtype).unsqueeze(-1)
        return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class AttentionFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, x, mask, group_ids=None, group_prototypes=None):
        del group_ids, group_prototypes
        scores = _masked_fill_scores(self.score(x).squeeze(-1), mask)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (x * weights).sum(dim=1)


class DeepSetsFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
        self.rho = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
        self.mean = MeanFusion()

    def forward(self, x, mask, group_ids=None, group_prototypes=None):
        del group_ids, group_prototypes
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

    def forward(self, x, mask, group_ids=None, group_prototypes=None):
        del group_ids, group_prototypes
        key_padding_mask = ~mask
        y, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        y = self.norm1(x + y)
        y = self.norm2(y + self.ffn(y))
        seed = self.seed.expand(x.shape[0], -1, -1)
        pooled, _ = self.pma(seed, y, y, key_padding_mask=key_padding_mask, need_weights=False)
        return pooled.squeeze(1)


class GroupAwareAttentionFusion(nn.Module):
    """Hierarchical group-aware attention conditioned on fixed Stage2 fingerprint prototypes.

    The formal/default path first aggregates selected clients within each discovered
    group and then attends across group representations.  The optional global
    client-attention branch reproduces the previous Stage3 fusion structure.
    """

    def __init__(self, fingerprint_dim: int, global_client_attention: bool = False):
        super().__init__()
        if int(fingerprint_dim) <= 0:
            raise ValueError("fingerprint_dim must be positive for group_attention")
        self.fingerprint_dim = int(fingerprint_dim)
        self.global_client_attention = bool(global_client_attention)
        self.prototype_encoder = nn.Linear(self.fingerprint_dim, 128, bias=False)

        # Keep the historical module creation order when the optional global
        # branch is enabled so group_attention_global can reproduce the prior
        # fusion architecture under the same initialization seed.
        if self.global_client_attention:
            self.global_score = nn.Sequential(nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
        else:
            self.global_score = None
        self.within_group_score = nn.Sequential(nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
        self.across_group_score = nn.Sequential(nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
        if self.global_client_attention:
            self.combine = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 128))
        else:
            self.combine = None

    def forward(self, x, mask, group_ids=None, group_prototypes=None):
        if group_ids is None or group_prototypes is None:
            raise ValueError("group_attention requires group_ids and group_prototypes")
        if group_ids.ndim == 1:
            group_ids = group_ids.unsqueeze(0).expand(x.shape[0], -1)
        if group_ids.shape != mask.shape:
            raise ValueError("group_ids must match mask shape")
        if group_prototypes.ndim == 2:
            group_prototypes = group_prototypes.unsqueeze(0).expand(x.shape[0], -1, -1)
        if group_prototypes.shape[:2] != x.shape[:2] or group_prototypes.shape[-1] != self.fingerprint_dim:
            raise ValueError("group_prototypes must have shape [batch, tokens, fingerprint_dim]")

        conditioned = x + torch.tanh(self.prototype_encoder(group_prototypes.to(x.dtype)))

        per_batch_groups = []
        max_groups = 0
        for batch_index in range(x.shape[0]):
            valid_groups = torch.unique(group_ids[batch_index][mask[batch_index]], sorted=True)
            reps = []
            for group in valid_groups:
                members = mask[batch_index] & (group_ids[batch_index] == group)
                member_x = conditioned[batch_index][members]
                scores = self.within_group_score(member_x).squeeze(-1)
                weights = torch.softmax(scores, dim=0).unsqueeze(-1)
                reps.append((member_x * weights).sum(dim=0))
            per_batch_groups.append(reps)
            max_groups = max(max_groups, len(reps))

        group_outputs, group_masks = [], []
        for reps in per_batch_groups:
            stacked = torch.stack(reps, dim=0) if reps else x.new_zeros((0, x.shape[-1]))
            pad = max_groups - stacked.shape[0]
            if pad:
                stacked = torch.cat([stacked, x.new_zeros((pad, x.shape[-1]))], dim=0)
            group_outputs.append(stacked)
            group_masks.append(torch.tensor([True] * len(reps) + [False] * pad, dtype=torch.bool, device=x.device))
        group_set = torch.stack(group_outputs, dim=0)
        group_mask = torch.stack(group_masks, dim=0)
        group_scores = _masked_fill_scores(self.across_group_score(group_set).squeeze(-1), group_mask)
        group_weights = torch.softmax(group_scores, dim=1).unsqueeze(-1)
        group_repr = (group_set * group_weights).sum(dim=1)

        if not self.global_client_attention:
            return group_repr

        global_scores = _masked_fill_scores(self.global_score(conditioned).squeeze(-1), mask)
        global_weights = torch.softmax(global_scores, dim=1).unsqueeze(-1)
        global_repr = (conditioned * global_weights).sum(dim=1)
        return self.combine(torch.cat([global_repr, group_repr], dim=-1))


def create_fusion(name: str, fingerprint_dim: int | None = None) -> nn.Module:
    if name == "mean": return MeanFusion()
    if name == "attention": return AttentionFusion()
    if name == "deepsets": return DeepSetsFusion()
    if name == "set_transformer": return SetTransformerFusion()
    if name == "group_attention": return GroupAwareAttentionFusion(int(fingerprint_dim or 0), global_client_attention=False)
    if name == "group_attention_global": return GroupAwareAttentionFusion(int(fingerprint_dim or 0), global_client_attention=True)
    raise ValueError(f"unsupported fusion={name!r}")
