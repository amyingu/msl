"""Explicit Split Learning cut-forward/backward primitives."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from MSL.training.binding import WeakBatch


@dataclass
class SplitStepResult:
    loss: float
    logits: torch.Tensor
    cut_grad_norms: list[float]
    updated_client_ids: list[str]


def _state_signature(module: nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().cpu().clone() for parameter in module.parameters()]


def _param_changed(before: list[torch.Tensor], module: nn.Module) -> bool:
    return any(not torch.equal(old, parameter.detach().cpu()) for old, parameter in zip(before, module.parameters()))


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
) -> SplitStepResult | None:
    """Run one fresh-minibatch Split Learning optimization step.

    ``verify_client_updates`` is a diagnostic/test-only guard. Formal training
    leaves it disabled so client parameters are not copied from GPU to CPU on
    every optimization step merely to confirm that ``optimizer.step()`` changed
    them.
    """
    if weak_batch.skipped_no_common_labels or weak_batch.labels is None:
        return None
    originals = []
    cuts = []
    for client_id, x, lengths in zip(weak_batch.client_ids, weak_batch.samples, weak_batch.sequence_lengths):
        client = clients_by_id[client_id]
        client.encoder.train()
        h = client.encoder(x, lengths)
        cut = h.detach().requires_grad_(True)
        originals.append((client, h, cut))
        cuts.append(cut)
    h_set = torch.stack(cuts, dim=1)
    if group_ids is not None:
        group_ids = group_ids.to(h_set.device)
    if group_prototypes is not None:
        group_prototypes = group_prototypes.to(h_set.device)
    logits = server(h_set, weak_batch.mask, group_ids, group_prototypes)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    loss = loss_fn(logits, weak_batch.labels.to(logits.device))
    server_optimizer.zero_grad()
    for client, _, _ in originals:
        client.optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(server.parameters(), float(max_grad_norm))
    server_optimizer.step()
    grad_norms = []
    updated = []
    for client, h, cut in originals:
        if cut.grad is None:
            raise RuntimeError(f"missing cut gradient for client {client.client_id}")
        grad = cut.grad.detach()
        grad_norms.append(float(grad.norm().item()))
        before = _state_signature(client.encoder) if verify_client_updates else None
        h.backward(grad)
        nn.utils.clip_grad_norm_(client.encoder.parameters(), float(max_grad_norm))
        client.optimizer.step()
        if before is not None and not _param_changed(before, client.encoder):
            raise RuntimeError(f"client encoder did not update for {client.client_id}")
        updated.append(client.client_id)
    return SplitStepResult(float(loss.item()), logits.detach(), grad_norms, updated)
