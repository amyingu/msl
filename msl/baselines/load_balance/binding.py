"""Ragged-workload masking for the load-balancing baseline."""

from __future__ import annotations

import torch

from msl.split_learning.binding import CommonLabelBinder, WeakBatch


def apply_prefix_workload(weak: WeakBatch, n_of: dict[str, int]) -> WeakBatch:
    """Keep the shared fusion batch while limiting each LB encoder prefix."""
    if weak.skipped_no_common_labels or weak.labels is None:
        return weak
    batch = int(weak.labels.shape[0]); samples, lengths, masks = [], [], []
    for client_id, sample, length in zip(weak.client_ids, weak.samples, weak.sequence_lengths):
        count = int(n_of[str(client_id)])
        if not 1 <= count <= batch: raise ValueError(f"n_k={count} outside [1, {batch}] for {client_id}")
        samples.append(sample[:count]); lengths.append(None if length is None else length[:count])
        mask = torch.zeros(batch, dtype=torch.bool, device=weak.mask.device); mask[:count] = True; masks.append(mask)
    return WeakBatch(weak.client_ids, weak.common_labels, weak.per_label_counts, samples, weak.labels, lengths, torch.stack(masks, dim=1), False)


# Kept as a narrow compatibility name for the LB trainer.  It deliberately
# has no different binding behavior: every neural policy now shares it.
InterleavedCommonLabelBinder = CommonLabelBinder
