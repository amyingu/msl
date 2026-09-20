"""Capture real module inputs/outputs from one encoder forward."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch.nn.utils.rnn import PackedSequence, pad_packed_sequence

from MSL.d2d.profiling.layer_spec import LayerSpec


class CaptureError(RuntimeError):
    """Raised when a profiling layer's activation cannot be isolated."""


def clone_activation(value: Any) -> Any:
    if isinstance(value, PackedSequence):
        sorted_indices = None if value.sorted_indices is None else value.sorted_indices.detach().clone()
        unsorted_indices = None if value.unsorted_indices is None else value.unsorted_indices.detach().clone()
        return PackedSequence(
            value.data.detach().clone(),
            value.batch_sizes.detach().clone(),
            sorted_indices,
            unsorted_indices,
        )
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(clone_activation(item) for item in value)
    if isinstance(value, list):
        return [clone_activation(item) for item in value]
    if isinstance(value, dict):
        return {key: clone_activation(item) for key, item in value.items()}
    return value


def primary_dataflow_tensor(value: Any, role: str) -> torch.Tensor:
    """Tensor that continues along the encoder dataflow.

    GRU returns ``(output, hidden)``; only ``output`` is consumed by V4
    TemporalConvGRU / ``_length_aware_gru``. PackedSequence is unpacked to the
    padded sequence tensor that subsequent modules receive.
    """
    if isinstance(value, PackedSequence):
        padded, _ = pad_packed_sequence(value, batch_first=True)
        return padded
    if torch.is_tensor(value):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            if isinstance(item, PackedSequence) or torch.is_tensor(item):
                return primary_dataflow_tensor(item, role)
        raise CaptureError(f"no Tensor/PackedSequence in {role} ({type(value).__name__})")
    raise CaptureError(f"unsupported {role} type {type(value).__name__}")


def per_sample_shape(tensor: torch.Tensor, batch_size: int) -> list[int]:
    if tensor.ndim == 0:
        raise CaptureError("scalar activations are not supported")
    if int(tensor.shape[0]) != int(batch_size):
        raise CaptureError(
            f"activation batch dimension {tuple(tensor.shape)} does not match batch_size={batch_size}"
        )
    return [int(v) for v in tensor.shape[1:]]


def output_bytes_per_sample(tensor: torch.Tensor, batch_size: int) -> float:
    batch_size = int(batch_size)
    if batch_size <= 0:
        raise CaptureError("batch_size must be positive")
    return float(tensor.numel() * tensor.element_size()) / float(batch_size)


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


@dataclass
class CapturedLayer:
    spec: LayerSpec
    args: tuple
    kwargs: dict
    output: Any
    output_tensor: torch.Tensor
    output_shape_per_sample: list[int]
    output_dtype: str
    output_bytes_per_sample: float


@dataclass
class CaptureResult:
    encoder_output: torch.Tensor
    layers: list[CapturedLayer] = field(default_factory=list)


def capture_encoder_forward(
    encoder: torch.nn.Module,
    batch: torch.Tensor,
    lengths: torch.Tensor | None,
    layer_specs: list[LayerSpec],
    batch_size: int,
) -> CaptureResult:
    by_name = {spec.layer_name: spec for spec in layer_specs}
    staged: dict[str, dict[str, Any]] = {}

    def pre_hook(module, args, kwargs, *, name: str):
        staged[name] = {"args": clone_activation(args), "kwargs": clone_activation(kwargs or {})}

    def fwd_hook(module, args, kwargs, output, *, name: str):
        if name not in staged:
            raise CaptureError(f"missing pre-hook capture for {name}")
        staged[name]["output"] = clone_activation(output)

    handles = []
    for spec in layer_specs:
        handles.append(spec.module.register_forward_pre_hook(lambda m, a, k, name=spec.layer_name: pre_hook(m, a, k, name=name), with_kwargs=True))
        handles.append(spec.module.register_forward_hook(lambda m, a, k, out, name=spec.layer_name: fwd_hook(m, a, k, out, name=name), with_kwargs=True))
    try:
        with torch.no_grad():
            encoder_output = encoder(batch, lengths)
    finally:
        for handle in handles:
            handle.remove()

    if not torch.is_tensor(encoder_output):
        raise CaptureError(f"encoder output must be a Tensor, got {type(encoder_output).__name__}")
    layers: list[CapturedLayer] = []
    for spec in layer_specs:
        payload = staged.get(spec.layer_name)
        if payload is None:
            raise CaptureError(f"profiling layer {spec.layer_name} did not run during encoder forward")
        output_tensor = primary_dataflow_tensor(payload["output"], f"output of {spec.layer_name}")
        layers.append(
            CapturedLayer(
                spec=spec,
                args=payload["args"],
                kwargs=payload["kwargs"],
                output=payload["output"],
                output_tensor=output_tensor,
                output_shape_per_sample=per_sample_shape(output_tensor, batch_size),
                output_dtype=dtype_name(output_tensor.dtype),
                output_bytes_per_sample=output_bytes_per_sample(output_tensor, batch_size),
            )
        )
    _ = by_name
    return CaptureResult(encoder_output=encoder_output, layers=layers)


def invoke_layer(module: torch.nn.Module, args: tuple, kwargs: dict):
    return module(*args, **kwargs)
