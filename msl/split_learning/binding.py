"""Common-label weak multimodal binding for one scheduled Stage 3 round."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch


@dataclass
class WeakBatch:
    client_ids: list[str]
    common_labels: list[int]
    per_label_counts: dict[int, int]
    samples: list[torch.Tensor]
    labels: torch.Tensor | None
    sequence_lengths: list[torch.Tensor | None]
    mask: torch.Tensor
    skipped_no_common_labels: bool = False

    @property
    def n_valid_clients(self) -> int:
        return len(self.client_ids)


class CommonLabelBinder:
    def __init__(self, batch_size: int, seed: int = 101):
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.rng = random.Random(int(seed))
        self.torch_generator = torch.Generator(device="cpu")
        self.torch_generator.manual_seed(int(seed))
        self.remainder_cursor = 0

    def bind(self, selected_clients) -> WeakBatch:
        selected_clients = list(selected_clients)
        if not selected_clients:
            return WeakBatch([], [], {}, [], None, [], torch.zeros((0, 0), dtype=torch.bool), True)
        client_ids = [str(client.client_id) for client in selected_clients]
        label_sets = [set(int(value) for value in client.labels.detach().cpu().unique().tolist()) for client in selected_clients]
        common_labels = sorted(set.intersection(*label_sets)) if label_sets else []
        if not common_labels:
            return WeakBatch(client_ids, [], {}, [], None, [], torch.zeros((0, 0), dtype=torch.bool), True)

        # Every policy uses the same cyclic, class-balanced target order.  In
        # particular, a ragged LB prefix is not given a label-order advantage
        # over the full-batch neural policies.
        start = self.remainder_cursor % len(common_labels)
        ordered_labels = common_labels[start:] + common_labels[:start]
        targets = [ordered_labels[index % len(ordered_labels)] for index in range(self.batch_size)]
        self.remainder_cursor = (start + 1) % len(common_labels)
        per_label_counts = {int(label): int(targets.count(int(label))) for label in common_labels}
        targets_cpu = torch.tensor(targets, dtype=torch.long)
        samples, lengths = [], []
        for client in selected_clients:
            pools = {
                int(label): self._sample_for_client(client, int(label), per_label_counts[int(label)])
                for label in common_labels
            }
            cursor = {int(label): 0 for label in common_labels}
            picked_indices = []
            for label in targets:
                label = int(label)
                picked_indices.append(int(pools[label][cursor[label]].item()))
                cursor[label] += 1
            pick = torch.tensor(picked_indices, dtype=torch.long)
            target_device = _module_device(client.encoder)
            samples.append(_move_batch(client.samples[pick], target_device))
            lengths.append(None if client.sequence_lengths is None else _move_batch(client.sequence_lengths[pick], target_device))
        device = samples[0].device
        return WeakBatch(
            client_ids,
            common_labels,
            per_label_counts,
            samples,
            targets_cpu.to(device, non_blocking=(device.type == "cuda")),
            lengths,
            torch.ones((self.batch_size, len(client_ids)), dtype=torch.bool, device=device),
            False,
        )

    def _sample_for_client(self, client, label: int, count: int) -> torch.Tensor:
        return self._sample_label_indices(client.labels, label, count)

    def _sample_label_indices(self, labels: torch.Tensor, label: int, count: int) -> torch.Tensor:
        candidates = torch.nonzero(labels.detach().cpu().long() == int(label), as_tuple=False).reshape(-1)
        if int(candidates.numel()) == 0:
            raise RuntimeError("common label disappeared during local sampling")
        if int(count) == 0:
            return candidates[:0]
        if int(candidates.numel()) < int(count):
            offsets = torch.randint(0, int(candidates.numel()), (int(count),), generator=self.torch_generator)
            return candidates[offsets]
        order = torch.randperm(int(candidates.numel()), generator=self.torch_generator)[: int(count)]
        return candidates[order]

    def state_dict(self) -> dict:
        return {"rng_state": self.rng.getstate(), "torch_rng_state": self.torch_generator.get_state(), "remainder_cursor": self.remainder_cursor}

    def load_state_dict(self, state: dict) -> None:
        self.rng.setstate(state["rng_state"])
        if "torch_rng_state" in state:
            self.torch_generator.set_state(state["torch_rng_state"])
        self.remainder_cursor = int(state.get("remainder_cursor", 0))


class CyclingLabelBinder(CommonLabelBinder):
    """Consume a shuffled local class once before starting its next pass.

    Each client's sample ordering and labels must stay fixed across rounds.
    Only the index selection changes. The common target order is unchanged.
    """
    def __init__(self, batch_size: int, seed: int = 101):
        super().__init__(batch_size, seed)
        self.pending = {}
        self.draws = {}

    def _sample_for_client(self, client, label, count):
        key = (str(client.client_id), label)
        pool = (client.labels.detach().cpu() == label).nonzero().flatten()
        n = len(pool)
        if not n:
            raise ValueError("empty local class")
        pending = self.pending.get(key, pool[:0])
        while len(pending) < count:
            fresh = pool[torch.randperm(n, generator=self.torch_generator)]
            if len(pending):
                # At a cycle boundary, put the current batch's tail last in
                # the new permutation. Avoid repeats until the class runs out.
                used = torch.isin(fresh, pending)
                fresh = torch.cat((fresh[~used], fresh[used]))
            pending = torch.cat((pending, fresh))
        self.pending[key] = pending[count:].clone()
        self.draws[key] = self.draws.get(key, 0) + count
        return pending[:count]

    def state_dict(self):
        return dict(super().state_dict(), pending={k: v.clone() for k, v in self.pending.items()},
                    draws=self.draws.copy())

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.pending = {k: v.clone() for k, v in state["pending"].items()}
        self.draws = state["draws"].copy()


def _module_device(module: torch.nn.Module) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        try:
            return next(module.buffers()).device
        except StopIteration:
            return torch.device("cpu")


def _move_batch(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type == "cuda" and tensor.device.type == "cpu":
        tensor = tensor.pin_memory()
        return tensor.to(device, non_blocking=True)
    return tensor.to(device)
