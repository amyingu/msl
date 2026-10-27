"""Dynamic-width group concat fusion with zero fill for absent groups."""

from __future__ import annotations

import torch
from torch import nn

def slot_mean_pool(x: torch.Tensor, mask: torch.Tensor, group_ids: torch.Tensor, num_slots: int) -> torch.Tensor:
    if group_ids.ndim == 1:
        group_ids = group_ids.unsqueeze(0).expand(x.shape[0], -1)
    if group_ids.shape != mask.shape:
        raise ValueError("group_ids must match mask shape")
    valid = mask
    if valid.any():
        out_of_range = valid & ((group_ids < 0) | (group_ids >= int(num_slots)))
        if bool(out_of_range.any()):
            raise ValueError("group_id is outside the configured dynamic group range")
    gid = group_ids.masked_fill(~valid, 0)
    summed = x.new_zeros((x.shape[0], int(num_slots), x.shape[-1]))
    counts = x.new_zeros((x.shape[0], int(num_slots), 1))
    masked = x * valid.unsqueeze(-1).to(dtype=x.dtype)
    summed.scatter_add_(1, gid.unsqueeze(-1).expand_as(masked), masked)
    counts.scatter_add_(1, gid.unsqueeze(-1), valid.unsqueeze(-1).to(dtype=x.dtype))
    mean = summed / counts.clamp_min(1.0)
    return torch.where(counts > 0, mean, torch.zeros_like(mean))


class DynamicGroupConcatFusion(nn.Module):
    def __init__(self, num_slots: int, token_dim: int = 128):
        super().__init__()
        if int(num_slots) <= 0:
            raise ValueError("num_slots must be positive")
        self.num_slots = int(num_slots)
        self.token_dim = int(token_dim)
        self.proj = nn.Linear(self.num_slots * self.token_dim, self.token_dim)

    def forward(self, x, mask, group_ids=None, group_prototypes=None):
        del group_prototypes
        if group_ids is None:
            raise ValueError("dynamic_group_concat requires group_ids")
        slots = slot_mean_pool(x, mask, group_ids, self.num_slots)
        return self.proj(slots.reshape(x.shape[0], -1))


class UniformMeanFusion(nn.Module):
    """Slot-free masked mean used only by the Random control."""
    def forward(self, x, mask, group_ids=None, group_prototypes=None):
        del group_ids, group_prototypes
        valid = mask.unsqueeze(-1).to(dtype=x.dtype)
        return (x * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
