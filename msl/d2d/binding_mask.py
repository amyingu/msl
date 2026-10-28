"""Load-balance mask: keep fusion rows = protocol batch; encode only the first n_k.

Does not modify CommonLabelBinder. Call after bind().
"""

from __future__ import annotations

import torch

from msl.split_learning.binding import WeakBatch


def apply_prefix_workload(weak: WeakBatch, n_of: dict[str, int]) -> WeakBatch:
    if weak.skipped_no_common_labels or weak.labels is None:
        return weak
    batch = int(weak.labels.shape[0])
    samples, lengths, mask_cols = [], [], []
    for client_id, sample, length in zip(weak.client_ids, weak.samples, weak.sequence_lengths):
        n_k = int(n_of[str(client_id)])
        if n_k < 1 or n_k > batch:
            raise ValueError(f"n_k={n_k} outside [1, {batch}] for {client_id}")
        samples.append(sample[:n_k])
        lengths.append(None if length is None else length[:n_k])
        col = torch.zeros(batch, dtype=torch.bool, device=weak.mask.device)
        col[:n_k] = True
        mask_cols.append(col)
    mask = torch.stack(mask_cols, dim=1)
    return WeakBatch(
        weak.client_ids,
        weak.common_labels,
        weak.per_label_counts,
        samples,
        weak.labels,
        lengths,
        mask,
        False,
    )
