"""Discover module-based forward profiling layers from a V4 encoder."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from MSL.models.encoders import AttentionPool, ConvGRUSequence, GRUSequence, TemporalConvGRU

LEAF_TYPES = (nn.Conv1d, nn.BatchNorm1d, nn.ReLU, nn.Dropout, nn.GRU, nn.Linear)
CONTAINER_TYPES = (nn.Sequential, nn.ModuleList, TemporalConvGRU, ConvGRUSequence, GRUSequence)


@dataclass(frozen=True)
class LayerSpec:
    layer_index: int
    layer_name: str
    layer_type: str
    module: nn.Module


def discover_profiling_layers(encoder: nn.Module) -> list[LayerSpec]:
    """Return forward-order profiling layers.

    Leaf execution modules are profiled individually. AttentionPool is atomic:
    its child ``score`` Linear is not a separate layer, so parameters/time of
    that Linear are counted only inside the AttentionPool window.
    Top-level encoder and Sequential/ModuleList containers are skipped.
    """
    skip_descendants_of: list[str] = []
    layers: list[LayerSpec] = []
    for name, module in encoder.named_modules():
        if name == "":
            continue
        if any(name == prefix or name.startswith(prefix + ".") for prefix in skip_descendants_of):
            continue
        if isinstance(module, AttentionPool):
            layers.append(LayerSpec(len(layers), name, "AttentionPool", module))
            skip_descendants_of.append(name)
            continue
        if isinstance(module, CONTAINER_TYPES):
            continue
        if isinstance(module, LEAF_TYPES):
            layers.append(LayerSpec(len(layers), name, type(module).__name__, module))
    if not layers:
        raise RuntimeError("encoder produced no profiling layers")
    return layers
