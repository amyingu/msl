"""Prefix masks for load balancing. A missing tail is absent, not a filled feature."""

from __future__ import annotations

import torch

from msl.split_learning.binding import CommonLabelBinder, WeakBatch


def apply_prefix_workload(weak: WeakBatch, n_of: dict[str, int]) -> WeakBatch:
    """Encode only the first n_k aligned rows of each scheduled client.

    Position i is available to client k only when n_k > i. The tail is not
    padded with another client's activation and is not presented to the encoder.
    """
    if weak.skipped_no_common_labels or weak.labels is None:
        return weak
    batch = int(weak.labels.shape[0])
    samples, lengths, masks = [], [], []
    for client_id, sample, length in zip(weak.client_ids, weak.samples, weak.sequence_lengths):
        count = int(n_of[str(client_id)])
        if not 1 <= count <= batch:
            raise ValueError(f"n_k={count} outside [1, {batch}] for {client_id}")
        available = int(sample.shape[0])
        if available < count:
            raise ValueError(f"{client_id} has {available} aligned rows, cannot encode {count}")
        if length is not None and int(length.shape[0]) < count:
            raise ValueError(f"{client_id} sequence lengths do not cover n_k={count}")
        samples.append(sample[:count])
        lengths.append(None if length is None else length[:count])
        mask = torch.zeros(batch, dtype=torch.bool, device=weak.mask.device)
        mask[:count] = True
        masks.append(mask)
    client_mask = torch.stack(masks, dim=1)
    if client_mask.shape != (batch, len(weak.client_ids)):
        raise RuntimeError("prefix mask does not match the aligned batch")
    if int(client_mask.sum().item()) != sum(int(sample.shape[0]) for sample in samples):
        raise RuntimeError("prefix mask does not match encoded rows")
    return WeakBatch(
        weak.client_ids,
        weak.common_labels,
        weak.per_label_counts,
        samples,
        weak.labels,
        lengths,
        client_mask,
        False,
    )


def observed_row_mask(mask: torch.Tensor) -> torch.Tensor:
    """Rows encoded by at least one scheduled client."""
    if mask.ndim != 2:
        raise ValueError("client mask must have shape [batch, clients]")
    return mask.any(dim=1)


# Kept as a narrow compatibility name for the LB trainer.  It deliberately
# has no different binding behavior: every neural policy now shares it.
InterleavedCommonLabelBinder = CommonLabelBinder
