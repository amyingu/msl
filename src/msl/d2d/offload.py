"""Owner-state-preserving suffix offload primitives used by D2D validation.

The helper owns only a transient suffix replica.  The owner remains the sole
holder of the complete encoder and AdamW optimizer; it applies the one update.
"""
from __future__ import annotations

import copy
import torch
from torch import nn

from msl.d2d.stages import stage_specs


def suffix_modules(encoder: nn.Module, cut: int) -> list[nn.Module]:
    return [spec.module for spec in stage_specs(encoder) if spec.stage_id > int(cut)]


def tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def suffix_state_bytes(encoder: nn.Module, cut: int) -> int:
    return sum(tensor_bytes(value) for module in suffix_modules(encoder, cut) for value in module.state_dict().values())


def suffix_gradient_bytes(encoder: nn.Module, cut: int) -> int:
    return sum(tensor_bytes(parameter) for module in suffix_modules(encoder, cut) for parameter in module.parameters())


def suffix_buffer_bytes(encoder: nn.Module, cut: int) -> int:
    """Bytes of suffix state_dict entries that are not trainable parameters."""
    total = 0
    for module in suffix_modules(encoder, cut):
        parameter_names = set(dict(module.named_parameters(recurse=True)))
        for name, value in module.state_dict().items():
            if name not in parameter_names:
                total += tensor_bytes(value)
    return total


def make_helper_replica(owner_encoder: nn.Module, cut: int) -> nn.Module:
    """Create a transient executor with independent suffix modules only.

    ``run_suffix`` needs the encoder's concrete type and suffix attributes.
    A shallow shell preserves that dispatch surface, while replacing only the
    suffix modules avoids representing a free transfer of the owner's prefix.
    """
    helper = copy.copy(owner_encoder)
    helper._modules = helper._modules.copy()
    for spec in stage_specs(owner_encoder):
        if spec.stage_id > int(cut):
            setattr(helper, spec.name, copy.deepcopy(spec.module))
    sync_suffix_state(owner_encoder, helper, cut)
    return helper


def sync_suffix_state(owner_encoder: nn.Module, helper_encoder: nn.Module, cut: int) -> None:
    owner = suffix_modules(owner_encoder, cut)
    helper = suffix_modules(helper_encoder, cut)
    if len(owner) != len(helper):
        raise ValueError("owner/helper suffix stage mismatch")
    with torch.no_grad():
        for source, target in zip(owner, helper):
            target.load_state_dict(source.state_dict(), strict=True)


def return_suffix_gradients_and_buffers(owner_encoder: nn.Module, helper_encoder: nn.Module, cut: int) -> None:
    """Install helper suffix gradients/buffers on owner; do not call optimizer.step."""
    owner = suffix_modules(owner_encoder, cut)
    helper = suffix_modules(helper_encoder, cut)
    if len(owner) != len(helper):
        raise ValueError("owner/helper suffix stage mismatch")
    with torch.no_grad():
        for source, target in zip(helper, owner):
            target.load_state_dict(source.state_dict(), strict=True)
            for target_parameter, source_parameter in zip(target.parameters(), source.parameters()):
                target_parameter.grad = None if source_parameter.grad is None else source_parameter.grad.detach().clone()
