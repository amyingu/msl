"""Audit-only same-window binder. Not used by the official weak-binding trainer."""
from collections import defaultdict

import torch

from MSL.partition.runtime import read_partition
from MSL.training.binding import CommonLabelBinder, WeakBatch, _module_device, _move_batch


def source_indices_from_partition(stage1_dir):
    partition = read_partition(stage1_dir / "partition.json")
    return {str(row["client_id"]): torch.tensor(row["sample_indices"], dtype=torch.long)
            for row in partition["clients"]}


def attach_source_indices(clients, stage1_dir):
    mapping = source_indices_from_partition(stage1_dir)
    for client in clients:
        if client.client_id not in mapping:
            raise KeyError(f"missing partition indices for {client.client_id}")
        client.source_indices = mapping[client.client_id]


class AlignedWindowBinder(CommonLabelBinder):
    """Oracle: scheduled clients must share the same train-window IDs.

    This uses global training indices that exist only because the audit can
    read the partition. The official method still uses class-only weak binding.
    Same-modality clients are disjoint, so mixed-modality coverage is required
    for a nonempty intersection. Shared pools are small; batch_size is kept by
    sampling with replacement, matching CommonLabelBinder when a class is rare.
    """

    def bind(self, selected_clients) -> WeakBatch:
        selected_clients = list(selected_clients)
        if not selected_clients:
            return self._skipped([], shared_windows=0)
        client_ids = [str(client.client_id) for client in selected_clients]
        local_maps, shared = [], None
        for client in selected_clients:
            sources = client.source_indices.detach().cpu().long()
            local_of = {int(window): index for index, window in enumerate(sources.tolist())}
            if len(local_of) != int(sources.numel()):
                raise ValueError(f"duplicate source indices on {client.client_id}")
            local_maps.append(local_of)
            windows = set(local_of)
            shared = windows if shared is None else shared & windows
        shared_windows = 0 if shared is None else len(shared)
        if not shared:
            return self._skipped(client_ids, shared_windows=0)

        shared_sorted = sorted(shared)
        labels_by_client = [client.labels.detach().cpu().long() for client in selected_clients]
        shared_labels = [int(labels_by_client[0][local_maps[0][window]]) for window in shared_sorted]
        for local_of, labels in zip(local_maps[1:], labels_by_client[1:]):
            for window, expected in zip(shared_sorted, shared_labels):
                if int(labels[local_of[window]]) != expected:
                    raise RuntimeError("aligned window label mismatch across clients")

        common_labels = sorted(set(shared_labels))
        if not common_labels:
            return self._skipped(client_ids, shared_windows=shared_windows)

        per_label_counts = self._allocate_counts(common_labels)
        by_label = defaultdict(list)
        for window, label in zip(shared_sorted, shared_labels):
            by_label[int(label)].append(window)
        picked = []
        for label in common_labels:
            candidates = torch.tensor(by_label[int(label)], dtype=torch.long)
            picked.append(self._sample_candidates(candidates, per_label_counts[int(label)]))
        picked_windows = torch.cat(picked).tolist()
        targets_cpu = torch.tensor(
            [label for label in common_labels for _ in range(per_label_counts[int(label)])],
            dtype=torch.long,
        )
        samples, lengths = [], []
        for client, local_of in zip(selected_clients, local_maps):
            local_index = torch.tensor([local_of[int(window)] for window in picked_windows], dtype=torch.long)
            target_device = _module_device(client.encoder)
            samples.append(_move_batch(client.samples[local_index], target_device))
            lengths.append(None if client.sequence_lengths is None else _move_batch(
                client.sequence_lengths[local_index], target_device))
        device = samples[0].device
        batch = WeakBatch(
            client_ids, common_labels, per_label_counts, samples,
            targets_cpu.to(device, non_blocking=(device.type == "cuda")),
            lengths, torch.ones((self.batch_size, len(client_ids)), dtype=torch.bool, device=device),
            False,
        )
        batch.shared_windows = shared_windows
        return batch

    def _sample_candidates(self, candidates: torch.Tensor, count: int) -> torch.Tensor:
        if int(candidates.numel()) == 0:
            raise RuntimeError("aligned label disappeared during local sampling")
        if int(count) == 0:
            return candidates[:0]
        if int(candidates.numel()) < int(count):
            offsets = torch.randint(0, int(candidates.numel()), (int(count),), generator=self.torch_generator)
            return candidates[offsets]
        order = torch.randperm(int(candidates.numel()), generator=self.torch_generator)[: int(count)]
        return candidates[order]

    def _skipped(self, client_ids, shared_windows):
        batch = WeakBatch(client_ids, [], {}, [], None, [], torch.zeros((0, 0), dtype=torch.bool), True)
        batch.shared_windows = int(shared_windows)
        return batch
