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

        per_label_counts = self._allocate_counts(common_labels)
        targets_cpu = torch.tensor(
            [label for label in common_labels for _ in range(per_label_counts[int(label)])],
            dtype=torch.long,
        )
        samples, lengths = [], []
        for client in selected_clients:
            pick = torch.cat([self._sample_label_indices(client.labels, label, per_label_counts[int(label)]) for label in common_labels])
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

    def _allocate_counts(self, common_labels: list[int]) -> dict[int, int]:
        count = len(common_labels)
        base, remainder = divmod(self.batch_size, count)
        counts = {int(label): int(base) for label in common_labels}
        if remainder:
            rotated = common_labels[self.remainder_cursor % count :] + common_labels[: self.remainder_cursor % count]
            for label in rotated[:remainder]:
                counts[int(label)] += 1
            self.remainder_cursor = (self.remainder_cursor + remainder) % count
        return counts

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
