"""Coarse safe encoder stages. Cuts are allowed only between these stages."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from msl.models.encoders import (ConvGRUSequence, GRUSequence, ProjectedGRU, TemporalConvGRU,
                                 _length_aware_gru, _zero_padded_timesteps)


@dataclass(frozen=True)
class StageSpec:
    stage_id: int
    name: str
    module: nn.Module


def stage_specs(encoder: nn.Module) -> list[StageSpec]:
    if isinstance(encoder, ProjectedGRU):
        return [StageSpec(0, "project", encoder.project), StageSpec(1, "gru", encoder.gru),
                StageSpec(2, "pool", encoder.pool)]
    if isinstance(encoder, (TemporalConvGRU, ConvGRUSequence)):
        return [
            StageSpec(0, "conv", encoder.conv),
            StageSpec(1, "gru", encoder.gru),
            StageSpec(2, "pool", encoder.pool),
            StageSpec(3, "proj", encoder.proj),
        ]
    if isinstance(encoder, GRUSequence):
        return [
            StageSpec(0, "gru", encoder.gru),
            StageSpec(1, "pool", encoder.pool),
            StageSpec(2, "proj", encoder.proj),
        ]
    raise TypeError(f"unsupported encoder type {type(encoder)!r}")


def legal_cuts(encoder: nn.Module) -> list[int]:
    """cut = last prefix stage_id. Prefix has at least the first stage."""
    specs = stage_specs(encoder)
    return [spec.stage_id for spec in specs[:-1]]


def run_stage(encoder: nn.Module, stage_id: int, tensor: torch.Tensor, lengths: torch.Tensor | None) -> torch.Tensor:
    if isinstance(encoder, ProjectedGRU):
        if lengths is not None:
            raise ValueError("ProjectedGRU expects complete, unpadded frames")
        if stage_id == 0:
            return encoder.project(tensor.float())
        if stage_id == 1:
            return encoder.gru(tensor)[0]
        if stage_id == 2:
            return encoder.pool(tensor)
    if isinstance(encoder, TemporalConvGRU):
        if stage_id == 0:
            return encoder.conv(tensor.float()).transpose(1, 2)
        if stage_id == 1:
            y, _ = encoder.gru(tensor)
            return y
        if stage_id == 2:
            return encoder.pool(tensor, lengths)
        if stage_id == 3:
            return encoder.proj(tensor)
    elif isinstance(encoder, ConvGRUSequence):
        if stage_id == 0:
            y = tensor.float().transpose(1, 2)
            if lengths is not None:
                y = _zero_padded_timesteps(y.transpose(1, 2), lengths).transpose(1, 2)
            return encoder.conv(y).transpose(1, 2)
        if stage_id == 1:
            return _length_aware_gru(encoder.gru, tensor, lengths)
        if stage_id == 2:
            return encoder.pool(tensor, lengths)
        if stage_id == 3:
            return encoder.proj(tensor)
    elif isinstance(encoder, GRUSequence):
        if stage_id == 0:
            return _length_aware_gru(encoder.gru, tensor.float(), lengths)
        if stage_id == 1:
            return encoder.pool(tensor, lengths)
        if stage_id == 2:
            return encoder.proj(tensor)
    raise ValueError(f"bad stage_id={stage_id} for {type(encoder).__name__}")


def run_prefix(encoder: nn.Module, cut: int, x: torch.Tensor, lengths: torch.Tensor | None) -> torch.Tensor:
    y = x
    for stage_id in range(cut + 1):
        y = run_stage(encoder, stage_id, y, lengths)
    return y


def run_suffix(encoder: nn.Module, cut: int, hidden: torch.Tensor, lengths: torch.Tensor | None) -> torch.Tensor:
    y = hidden
    last = stage_specs(encoder)[-1].stage_id
    for stage_id in range(cut + 1, last + 1):
        y = run_stage(encoder, stage_id, y, lengths)
    return y


def run_all_stages(encoder: nn.Module, x: torch.Tensor, lengths: torch.Tensor | None) -> torch.Tensor:
    last = stage_specs(encoder)[-1].stage_id
    return run_prefix(encoder, last, x, lengths)
