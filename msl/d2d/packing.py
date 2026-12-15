"""Lossless wire format for length-aware sequence boundaries."""
from __future__ import annotations

import torch


def validate_lengths(lengths: torch.Tensor, padded_steps: int, batch_size: int | None = None) -> None:
    if (not isinstance(lengths, torch.Tensor) or lengths.ndim != 1 or not lengths.numel()
            or lengths.dtype not in (torch.int32, torch.int64)):
        raise ValueError("lengths must be a nonempty integer vector")
    if batch_size is not None and lengths.numel() != batch_size:
        raise ValueError("lengths must have one entry per sequence")
    if (not isinstance(padded_steps, int) or isinstance(padded_steps, bool) or padded_steps < 1
            or ((lengths < 1) | (lengths > padded_steps)).any()):
        raise ValueError("lengths must lie within the padded sequence")


def _valid_mask(lengths: torch.Tensor, padded_steps: int, device: torch.device) -> torch.Tensor:
    return torch.arange(padded_steps, device=device)[None, :] < lengths.to(device)[:, None]


def pack_valid_steps(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Serialize B,T,C values in sample order, retaining each valid prefix."""
    if x.ndim != 3 or not x.size(2):
        raise ValueError("expected a B,T,C tensor")
    validate_lengths(lengths, x.size(1), x.size(0))
    return x[_valid_mask(lengths, x.size(1), x.device)]


def unpack_valid_steps(payload: torch.Tensor, lengths: torch.Tensor, padded_steps: int) -> torch.Tensor:
    """Restore the original padded layout. Unsent positions have zero value."""
    if payload.ndim != 2 or not payload.size(1):
        raise ValueError("expected a packed steps by channels tensor")
    validate_lengths(lengths, padded_steps)
    # Check explicitly because indexed assignment can broadcast a one-row payload.
    if payload.size(0) != int(lengths.sum()):
        raise ValueError("payload size disagrees with lengths")
    mask = _valid_mask(lengths, padded_steps, payload.device)
    restored = payload.new_zeros((*mask.shape, payload.size(1)))
    restored[mask] = payload
    return restored
