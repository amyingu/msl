"""Formal hierarchical group-aware fusion."""

from __future__ import annotations

import torch
from torch import nn


def _masked_fill_scores(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return scores.masked_fill(~mask, torch.finfo(scores.dtype).min)


def _within_group_reps(conditioned: torch.Tensor, mask: torch.Tensor, group_ids: torch.Tensor, score_fn: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched within-group softmax pool. Same math as per-sample unique-and-softmax."""
    batch_size, num_tokens, dim = conditioned.shape
    scores = score_fn(conditioned).squeeze(-1)
    if batch_size == 0:
        return conditioned.new_zeros((0, 0, dim)), mask.new_zeros((0, 0))

    gmin = group_ids.min()
    gid = group_ids - gmin
    num_gid = int(gid.max().item()) + 1
    batch_ix = torch.arange(batch_size, device=conditioned.device).unsqueeze(1).expand_as(gid)
    keys = (batch_ix * num_gid + gid).reshape(-1)
    num_keys = batch_size * num_gid

    neg_inf = torch.finfo(scores.dtype).min
    scores_masked = scores.masked_fill(~mask, neg_inf)
    max_per_key = scores.new_full((num_keys,), neg_inf)
    max_per_key.scatter_reduce_(0, keys, scores_masked.reshape(-1), reduce="amax", include_self=True)
    shifted = (scores_masked - max_per_key.view(batch_size, num_gid).gather(1, gid)).exp()
    shifted = torch.where(mask, shifted, torch.zeros_like(shifted))
    shifted = torch.nan_to_num(shifted, nan=0.0, posinf=0.0, neginf=0.0)

    sum_per_key = shifted.new_zeros((num_keys,))
    sum_per_key.scatter_add_(0, keys, shifted.reshape(-1))
    denom = sum_per_key.view(batch_size, num_gid).gather(1, gid)
    weights = torch.where(mask, shifted / denom.clamp_min(torch.finfo(scores.dtype).tiny), torch.zeros_like(shifted))

    pooled = conditioned.new_zeros((num_keys, dim))
    pooled.scatter_add_(0, keys.unsqueeze(1).expand(-1, dim), (weights.unsqueeze(-1) * conditioned).reshape(batch_size * num_tokens, dim))
    pooled = pooled.view(batch_size, num_gid, dim)

    occupancy = conditioned.new_zeros((batch_size, num_gid))
    occupancy.scatter_add_(1, gid, mask.to(conditioned.dtype))
    present = occupancy > 0
    max_groups = int(present.sum(dim=1).max().item())
    if max_groups == 0:
        return conditioned.new_zeros((batch_size, 0, dim)), present.new_zeros((batch_size, 0))

    dest = present.cumsum(dim=1) - 1
    group_set = conditioned.new_zeros((batch_size, max_groups, dim))
    group_mask = present.new_zeros((batch_size, max_groups))
    batch_hit, group_hit = present.nonzero(as_tuple=True)
    group_set[batch_hit, dest[batch_hit, group_hit]] = pooled[batch_hit, group_hit]
    group_mask[batch_hit, dest[batch_hit, group_hit]] = True
    return group_set, group_mask


class GroupAwareAttentionFusion(nn.Module):
    """Prototype-conditioned within-group then across-group attention."""

    def __init__(self, fingerprint_dim: int):
        super().__init__()
        if int(fingerprint_dim) <= 0:
            raise ValueError("fingerprint_dim must be positive for group_attention")
        self.fingerprint_dim = int(fingerprint_dim)
        self.prototype_encoder = nn.Linear(self.fingerprint_dim, 128, bias=False)
        self.within_group_score = nn.Sequential(nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
        self.across_group_score = nn.Sequential(nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))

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
        group_set, group_mask = _within_group_reps(conditioned, mask, group_ids, self.within_group_score)
        if group_set.shape[1] == 0:
            return x.new_zeros((x.shape[0], x.shape[-1]))
        group_scores = _masked_fill_scores(self.across_group_score(group_set).squeeze(-1), group_mask)
        group_weights = torch.softmax(group_scores, dim=1).unsqueeze(-1)
        return (group_set * group_weights).sum(dim=1)


def create_fusion(name: str, fingerprint_dim: int | None = None) -> nn.Module:
    if name != "group_attention":
        raise ValueError(f"unsupported fusion={name!r}")
    return GroupAwareAttentionFusion(int(fingerprint_dim or 0))
