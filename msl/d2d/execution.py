"""Single-host execution of a logically offloaded client encoder suffix.

The helper contributes compute only: it executes the owner's suffix parameters
and never contributes its own samples or model parameters to server fusion.
Device frequencies and link rates belong to the separate clock model and must
not affect the tensors, gradients, or optimizer updates produced here.
"""

from __future__ import annotations

import time
import copy
from dataclasses import dataclass

import torch
from torch import nn

from msl.d2d.encoder_stages import legal_cuts, run_prefix, run_suffix, stage_specs
from msl.d2d.packing import pack_valid_steps, unpack_valid_steps, validate_lengths
from msl.models.encoders import ConvGRUSequence, GRUSequence
from msl.split_learning.binding import WeakBatch
from msl.split_learning.step import SplitStepResult, _param_changed, _state_signature, _sync_for_timing, _update_server


def _suffix_modules(encoder: nn.Module, cut: int) -> list[nn.Module]:
    return [spec.module for spec in stage_specs(encoder) if spec.stage_id > int(cut)]


def _state_bytes(encoder: nn.Module, cut: int) -> int:
    return sum(_tensor_bytes(value) for module in _suffix_modules(encoder, cut) for value in module.state_dict().values())


def _gradient_bytes(encoder: nn.Module, cut: int) -> int:
    return sum(_tensor_bytes(parameter) for module in _suffix_modules(encoder, cut) for parameter in module.parameters())


def _buffer_bytes(encoder: nn.Module, cut: int) -> int:
    total = 0
    for module in _suffix_modules(encoder, cut):
        parameter_names = set(dict(module.named_parameters(recurse=True)))
        total += sum(_tensor_bytes(value) for name, value in module.state_dict().items() if name not in parameter_names)
    return total


def _helper_replica(owner: nn.Module, cut: int) -> nn.Module:
    helper = copy.copy(owner); helper._modules = helper._modules.copy()
    for spec in stage_specs(owner):
        if spec.stage_id > int(cut): setattr(helper, spec.name, copy.deepcopy(spec.module))
    for source, target in zip(_suffix_modules(owner, cut), _suffix_modules(helper, cut)):
        target.load_state_dict(source.state_dict(), strict=True)
    return helper


def _return_suffix(owner: nn.Module, helper: nn.Module, cut: int) -> None:
    with torch.no_grad():
        for source, target in zip(_suffix_modules(helper, cut), _suffix_modules(owner, cut)):
            target.load_state_dict(source.state_dict(), strict=True)
            for target_parameter, source_parameter in zip(target.parameters(), source.parameters()):
                target_parameter.grad = None if source_parameter.grad is None else source_parameter.grad.detach().clone()


@dataclass(frozen=True)
class D2DExecutionPlan:
    owner_id: str
    helper_id: str
    cut: int
    pack_valid: bool = False


@dataclass
class D2DStepTrace:
    owner_id: str
    helper_id: str
    cut: int
    prefix_forward_seconds: float
    suffix_forward_seconds: float
    suffix_backward_seconds: float
    prefix_backward_seconds: float
    activation_bytes: int
    cut_gradient_bytes: int
    suffix_state_bytes: int
    suffix_parameter_gradient_bytes: int
    suffix_buffer_bytes: int
    length_bytes: int = 0


@dataclass
class D2DStepResult:
    split: SplitStepResult
    trace: D2DStepTrace


def _tensor_bytes(value: torch.Tensor) -> int:
    return int(value.numel() * value.element_size())


def d2d_split_learning_step(
    server,
    server_optimizer,
    clients_by_id: dict,
    weak_batch: WeakBatch,
    class_weights,
    max_grad_norm: float,
    plan: D2DExecutionPlan,
    group_ids: torch.Tensor | None = None,
    group_prototypes: torch.Tensor | None = None,
    verify_client_updates: bool = False,
    *,
    server_updates: int = 1,
) -> D2DStepResult | None:
    """Run one SL step with the owner's encoder split at ``plan.cut``.

    This is a numerical execution primitive, not a wall-clock emulator.  The
    helper is represented by a transient replica loaded from the owner's
    current suffix state.  It never owns the owner's optimizer state and never
    applies an update; its suffix gradients and changed buffers are returned
    to the owner before the owner's one optimizer step.
    """
    if server_updates < 1:
        raise ValueError("server_updates must be positive")
    if weak_batch.skipped_no_common_labels or weak_batch.labels is None:
        return None
    if plan.owner_id not in weak_batch.client_ids:
        raise ValueError("D2D owner must be a scheduled client")
    if plan.helper_id not in weak_batch.client_ids:
        raise ValueError("D2D helper must be another scheduled client")
    if plan.helper_id == plan.owner_id:
        raise ValueError("D2D helper and owner must differ")

    owner = clients_by_id[plan.owner_id]
    cuts = legal_cuts(owner.encoder)
    if int(plan.cut) not in cuts:
        raise ValueError(f"illegal cut={plan.cut}; legal cuts are {cuts}")

    # Only these suffixes ignore padded frames. TemporalConvGRU runs an
    # unmasked GRU, so it always stays dense. Validate before mutating buffers.
    wire_lengths = None
    if (plan.pack_valid and isinstance(owner.encoder, (ConvGRUSequence, GRUSequence))
            and stage_specs(owner.encoder)[int(plan.cut)].name in ("conv", "gru")):
        index = weak_batch.client_ids.index(plan.owner_id)
        lengths = weak_batch.sequence_lengths[index]
        if lengths is not None:
            x = weak_batch.samples[index]
            validate_lengths(lengths, x.size(1), x.size(0))
            wire_lengths = lengths.to(dtype=torch.long)

    originals = []
    forward_seconds: dict[str, float] = {}
    device = None
    owner_state = None
    helper_suffix = None
    prefix_forward_seconds = 0.0
    suffix_forward_seconds = 0.0

    for client_id, x, lengths in zip(
        weak_batch.client_ids, weak_batch.samples, weak_batch.sequence_lengths
    ):
        client = clients_by_id[client_id]
        client.encoder.train()
        device = x.device
        if client_id == plan.owner_id:
            _sync_for_timing(device)
            started = time.perf_counter()
            prefix_output = run_prefix(client.encoder, int(plan.cut), x, lengths)
            _sync_for_timing(device)
            prefix_forward_seconds = time.perf_counter() - started

            remote_input = prefix_output.detach()
            if wire_lengths is not None:
                payload = pack_valid_steps(remote_input, wire_lengths)
                activation_bytes = _tensor_bytes(payload)
                remote_input = unpack_valid_steps(payload, wire_lengths, prefix_output.size(1))
                del payload
            else:
                activation_bytes = _tensor_bytes(remote_input)
            remote_input.requires_grad_(True)
            # Explicitly materialize the state that the timing model charges
            # from owner to helper; no helper model cache is assumed.
            helper_suffix = _helper_replica(client.encoder, int(plan.cut))
            _sync_for_timing(device)
            started = time.perf_counter()
            suffix_output = run_suffix(helper_suffix, int(plan.cut), remote_input,
                                       wire_lengths if wire_lengths is not None else lengths)
            _sync_for_timing(device)
            suffix_forward_seconds = time.perf_counter() - started
            h = suffix_output
            owner_state = (prefix_output, remote_input, suffix_output, helper_suffix)
            forward_seconds[str(client_id)] = prefix_forward_seconds + suffix_forward_seconds
        else:
            _sync_for_timing(device)
            started = time.perf_counter()
            h = client.encoder(x, lengths)
            _sync_for_timing(device)
            forward_seconds[str(client_id)] = time.perf_counter() - started

        target_b = int(weak_batch.labels.shape[0])
        if int(h.shape[0]) != target_b:
            padded = h.new_zeros((target_b, *h.shape[1:]))
            padded[: int(h.shape[0])] = h
            h = padded
        server_cut = h.detach().requires_grad_(True)
        originals.append((client, h, server_cut))

    if owner_state is None:
        raise RuntimeError("D2D owner state was not created")

    _sync_for_timing(device)
    server_started = time.perf_counter()
    loss, logits = _update_server(server, server_optimizer, originals, weak_batch, class_weights,
                                  max_grad_norm, group_ids, group_prototypes, server_updates)
    _sync_for_timing(device)
    server_seconds = time.perf_counter() - server_started

    grad_norms = []
    updated = []
    backward_seconds: dict[str, float] = {}
    suffix_backward_seconds = 0.0
    prefix_backward_seconds = 0.0
    prefix_output, remote_input, suffix_output, helper_suffix = owner_state
    owner_cut_gradient_bytes = 0

    for client, h, server_cut in originals:
        if server_cut.grad is None:
            raise RuntimeError(f"missing server cut gradient for client {client.client_id}")
        grad = server_cut.grad.detach()
        grad_norms.append(float(grad.norm().item()))
        before = _state_signature(client.encoder) if verify_client_updates else None
        if client.client_id == plan.owner_id:
            _sync_for_timing(device)
            started = time.perf_counter()
            suffix_output.backward(grad)
            _sync_for_timing(device)
            suffix_backward_seconds = time.perf_counter() - started
            if remote_input.grad is None:
                raise RuntimeError("missing D2D cut gradient from helper suffix")
            cut_gradient = remote_input.grad.detach()
            if wire_lengths is not None:
                # Both peers already know the forward lengths.
                payload = pack_valid_steps(cut_gradient, wire_lengths)
                owner_cut_gradient_bytes = _tensor_bytes(payload)
                cut_gradient = unpack_valid_steps(payload, wire_lengths, prefix_output.size(1))
                del payload
            else:
                owner_cut_gradient_bytes = _tensor_bytes(cut_gradient)
            # Return only suffix gradients and changed buffers. The helper has
            # not stepped, so owner parameters and AdamW state remain sole
            # authority for the update.
            _return_suffix(client.encoder, helper_suffix, int(plan.cut))
            _sync_for_timing(device)
            started = time.perf_counter()
            prefix_output.backward(cut_gradient)
            _sync_for_timing(device)
            prefix_backward_seconds = time.perf_counter() - started
            backward_seconds[str(client.client_id)] = suffix_backward_seconds + prefix_backward_seconds
        else:
            _sync_for_timing(device)
            started = time.perf_counter()
            h.backward(grad)
            _sync_for_timing(device)
            backward_seconds[str(client.client_id)] = time.perf_counter() - started
        nn.utils.clip_grad_norm_(client.encoder.parameters(), float(max_grad_norm))
        client.optimizer.step()
        if before is not None and not _param_changed(before, client.encoder):
            raise RuntimeError(f"client encoder did not update for {client.client_id}")
        updated.append(client.client_id)

    split = SplitStepResult(
        float(loss.item()),
        logits.detach(),
        grad_norms,
        updated,
        client_forward_seconds=forward_seconds,
        client_backward_seconds=backward_seconds,
        server_compute_seconds=server_seconds,
    )
    trace = D2DStepTrace(
        owner_id=plan.owner_id,
        helper_id=plan.helper_id,
        cut=int(plan.cut),
        prefix_forward_seconds=prefix_forward_seconds,
        suffix_forward_seconds=suffix_forward_seconds,
        suffix_backward_seconds=suffix_backward_seconds,
        prefix_backward_seconds=prefix_backward_seconds,
        activation_bytes=activation_bytes,
        cut_gradient_bytes=owner_cut_gradient_bytes,
        suffix_state_bytes=_state_bytes(owner.encoder, int(plan.cut)),
        suffix_parameter_gradient_bytes=_gradient_bytes(owner.encoder, int(plan.cut)),
        suffix_buffer_bytes=_buffer_bytes(owner.encoder, int(plan.cut)),
        length_bytes=_tensor_bytes(wire_lengths) if wire_lengths is not None else 0,
    )
    return D2DStepResult(split=split, trace=trace)
