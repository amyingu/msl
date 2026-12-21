"""Explicit Split Learning cut-forward/backward primitives."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from torch import nn

from msl.split_learning.alignment import SampleIdBatch
from msl.split_learning.binding import WeakBatch


@dataclass
class SplitStepResult:
    loss: float
    logits: torch.Tensor
    cut_grad_norms: list[float]
    updated_client_ids: list[str]
    client_forward_seconds: dict[str, float] = field(default_factory=dict)
    client_backward_seconds: dict[str, float] = field(default_factory=dict)
    server_compute_seconds: float = 0.0


def _state_signature(module: nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().cpu().clone() for parameter in module.parameters()]


def _param_changed(before: list[torch.Tensor], module: nn.Module) -> bool:
    return any(not torch.equal(old, parameter.detach().cpu()) for old, parameter in zip(before, module.parameters()))


def _sync_for_timing(device: torch.device | None) -> None:
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)


def _update_server(server, server_optimizer, originals, weak_batch, class_weights,
                   max_grad_norm, group_ids, group_prototypes, server_updates):
    """Use one upload per client and return only the last update's cut gradient."""
    cuts = [cut for _, _, cut in originals]
    if isinstance(weak_batch, SampleIdBatch):
        cuts = weak_batch.join(cuts)
    h_set = torch.stack(cuts, dim=1)
    if group_ids is not None:
        group_ids = group_ids.to(h_set.device)
    if group_prototypes is not None:
        group_prototypes = group_prototypes.to(h_set.device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    for index in range(server_updates):
        features = h_set if index == server_updates - 1 else h_set.detach()
        if hasattr(server, "supervised_fusion"):
            logits, loss = server.supervised_fusion(features, weak_batch.mask, group_ids,
                                                    weak_batch.labels.to(features.device), loss_fn)
        else:
            logits = server(features, weak_batch.mask, group_ids, group_prototypes)
            loss = loss_fn(logits, weak_batch.labels.to(logits.device))
        if server_updates > 1 and not torch.isfinite(loss):
            raise FloatingPointError("nonfinite multi-update server loss")
        server_optimizer.zero_grad()
        if index == 0:
            for client, _, _ in originals:
                client.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(server.parameters(), float(max_grad_norm))
        server_optimizer.step()
    return loss, logits


def split_learning_step(
    server,
    server_optimizer,
    clients_by_id: dict,
    weak_batch: WeakBatch,
    class_weights,
    max_grad_norm: float,
    group_ids: torch.Tensor | None = None,
    group_prototypes: torch.Tensor | None = None,
    verify_client_updates: bool = False,
    *,
    server_updates: int = 1,
) -> SplitStepResult | None:
    """Run one fresh-minibatch Split Learning optimization step.

    ``verify_client_updates`` is a diagnostic/test-only guard. Formal training
    leaves it disabled so client parameters are not copied from GPU to CPU on
    every optimization step merely to confirm that ``optimizer.step()`` changed
    them.
    """
    if server_updates < 1:
        raise ValueError("server_updates must be positive")
    if weak_batch.skipped_no_common_labels or weak_batch.labels is None:
        return None
    originals = []
    forward_seconds: dict[str, float] = {}
    device = None
    for client_id, x, lengths in zip(weak_batch.client_ids, weak_batch.samples, weak_batch.sequence_lengths):
        client = clients_by_id[client_id]
        client.encoder.train()
        device = x.device
        _sync_for_timing(device)
        started = time.perf_counter()
        h = client.encoder(x, lengths)
        target_b = int(weak_batch.labels.shape[0])
        if int(h.shape[0]) != target_b:
            padded = h.new_zeros((target_b, *h.shape[1:]))
            padded[: int(h.shape[0])] = h
            h = padded
        _sync_for_timing(device)
        forward_seconds[str(client_id)] = time.perf_counter() - started
        cut = h.detach().requires_grad_(True)
        originals.append((client, h, cut))
    _sync_for_timing(device)
    server_started = time.perf_counter()
    loss, logits = _update_server(server, server_optimizer, originals, weak_batch, class_weights,
                                  max_grad_norm, group_ids, group_prototypes, server_updates)
    _sync_for_timing(device)
    server_seconds = time.perf_counter() - server_started
    grad_norms = []
    updated = []
    backward_seconds: dict[str, float] = {}
    for client, h, cut in originals:
        if cut.grad is None:
            raise RuntimeError(f"missing cut gradient for client {client.client_id}")
        grad = cut.grad.detach()
        grad_norms.append(float(grad.norm().item()))
        before = _state_signature(client.encoder) if verify_client_updates else None
        _sync_for_timing(device)
        started = time.perf_counter()
        h.backward(grad)
        nn.utils.clip_grad_norm_(client.encoder.parameters(), float(max_grad_norm))
        client.optimizer.step()
        _sync_for_timing(device)
        backward_seconds[str(client.client_id)] = time.perf_counter() - started
        if before is not None and not _param_changed(before, client.encoder):
            raise RuntimeError(f"client encoder did not update for {client.client_id}")
        updated.append(client.client_id)
    return SplitStepResult(
        float(loss.item()),
        logits.detach(),
        grad_norms,
        updated,
        client_forward_seconds=forward_seconds,
        client_backward_seconds=backward_seconds,
        server_compute_seconds=server_seconds,
    )
