"""Split-learning step for ragged n_k: pad after the cut, backprop only real rows."""

from __future__ import annotations

import time

import torch
from torch import nn

from msl.split_learning.split_learning import SplitStepResult, _param_changed, _state_signature, _sync_for_timing


def ragged_split_learning_step(
    server,
    server_optimizer,
    clients_by_id: dict,
    weak_batch,
    max_grad_norm: float,
    group_ids: torch.Tensor | None = None,
    verify_client_updates: bool = False,
) -> SplitStepResult | None:
    if weak_batch.skipped_no_common_labels or weak_batch.labels is None:
        return None
    originals = []
    cuts = []
    forward_seconds: dict[str, float] = {}
    device = None
    target_b = int(weak_batch.labels.shape[0])
    for client_id, x, lengths in zip(weak_batch.client_ids, weak_batch.samples, weak_batch.sequence_lengths):
        client = clients_by_id[client_id]
        client.encoder.train()
        device = x.device
        _sync_for_timing(device)
        started = time.perf_counter()
        h = client.encoder(x, lengths)
        n_k = int(h.shape[0])
        if n_k < 1 or n_k > target_b:
            raise ValueError(f"encoded rows {n_k} outside [1, {target_b}] for {client_id}")
        cut_short = h.detach().requires_grad_(True)
        if n_k < target_b:
            pad = cut_short.new_zeros((target_b - n_k, *cut_short.shape[1:]))
            cut = torch.cat((cut_short, pad), 0)
        else:
            cut = cut_short
        _sync_for_timing(device)
        forward_seconds[str(client_id)] = time.perf_counter() - started
        originals.append((client, h, cut_short, n_k))
        cuts.append(cut)
    _sync_for_timing(device)
    server_started = time.perf_counter()
    h_set = torch.stack(cuts, dim=1)
    if group_ids is not None:
        group_ids = group_ids.to(h_set.device)
    logits = server(h_set, weak_batch.mask, group_ids, None)
    loss = nn.functional.cross_entropy(logits, weak_batch.labels.to(logits.device))
    server_optimizer.zero_grad(set_to_none=True)
    for client, _, _, _ in originals:
        client.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(server.parameters(), float(max_grad_norm))
    server_optimizer.step()
    _sync_for_timing(device)
    server_seconds = time.perf_counter() - server_started
    grad_norms = []
    updated = []
    backward_seconds: dict[str, float] = {}
    for client, h, cut_short, n_k in originals:
        if cut_short.grad is None:
            raise RuntimeError(f"missing cut gradient for client {client.client_id}")
        grad = cut_short.grad.detach()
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
