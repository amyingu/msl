"""LB-only interleaved common-label binder. Does not change CommonLabelBinder."""

from __future__ import annotations

import torch

from msl.baselines.load_balance.allocation import interleaved_targets
from msl.split_learning.binding import CommonLabelBinder, WeakBatch, _module_device, _move_batch


class InterleavedCommonLabelBinder(CommonLabelBinder):
    """Same M common-label positions as the main protocol, but labels are interleaved.

    Any prefix 0..n_k-1 has per-class counts that differ by at most one.
    """

    def bind(self, selected_clients) -> WeakBatch:
        selected_clients = list(selected_clients)
        if not selected_clients:
            return WeakBatch([], [], {}, [], None, [], torch.zeros((0, 0), dtype=torch.bool), True)
        client_ids = [str(client.client_id) for client in selected_clients]
        label_sets = [set(int(value) for value in client.labels.detach().cpu().unique().tolist()) for client in selected_clients]
        common_labels = sorted(set.intersection(*label_sets)) if label_sets else []
        if not common_labels:
            return WeakBatch(client_ids, [], {}, [], None, [], torch.zeros((0, 0), dtype=torch.bool), True)
        targets = interleaved_targets(common_labels, self.batch_size)
        per_label_counts = {int(label): int(targets.count(int(label))) for label in common_labels}
        samples, lengths = [], []
        for client in selected_clients:
            pools = {
                int(label): self._sample_label_indices(client.labels, int(label), per_label_counts[int(label)])
                for label in common_labels
            }
            cursor = {int(label): 0 for label in common_labels}
            pick = []
            for label in targets:
                lab = int(label)
                pick.append(int(pools[lab][cursor[lab]].item()))
                cursor[lab] += 1
            index = torch.tensor(pick, dtype=torch.long)
            target_device = _module_device(client.encoder)
            samples.append(_move_batch(client.samples[index], target_device))
            lengths.append(None if client.sequence_lengths is None else _move_batch(client.sequence_lengths[index], target_device))
        device = samples[0].device
        return WeakBatch(
            client_ids,
            common_labels,
            per_label_counts,
            samples,
            torch.tensor(targets, dtype=torch.long, device=device),
            lengths,
            torch.ones((self.batch_size, len(client_ids)), dtype=torch.bool, device=device),
            False,
        )
