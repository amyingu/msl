"""Fixed-total-budget Stage 3 schedulers."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class ScheduledClient:
    client_id: str
    group: int | None = None


class RandomScheduler:
    def __init__(self, client_ids: list[str], clients_per_round: int, seed: int = 101):
        self.client_ids = list(client_ids)
        self.clients_per_round = int(clients_per_round)
        if self.clients_per_round < 1 or self.clients_per_round > len(self.client_ids):
            raise ValueError(f"clients_per_round must satisfy 1 <= B <= total_clients; B={self.clients_per_round}, total={len(self.client_ids)}")
        self.rng = random.Random(int(seed))
        self.round_index = 0

    def sample_round(self) -> list[str]:
        selected = self.rng.sample(self.client_ids, self.clients_per_round)
        self.round_index += 1
        return selected

    def state_dict(self) -> dict:
        return {"round_index": self.round_index, "rng_state": self.rng.getstate()}

    def load_state_dict(self, state: dict) -> None:
        self.round_index = int(state["round_index"])
        self.rng.setstate(state["rng_state"])


class FixedBudgetGroupRoundRobinScheduler:
    def __init__(self, groups: dict[str, int], clients_per_round: int, seed: int = 101):
        self.groups = {str(k): int(v) for k, v in groups.items()}
        self.clients_per_round = int(clients_per_round)
        if self.clients_per_round < 1 or self.clients_per_round > len(self.groups):
            raise ValueError(f"clients_per_round must satisfy 1 <= B <= total_clients; B={self.clients_per_round}, total={len(self.groups)}")
        by_group: dict[int, list[str]] = defaultdict(list)
        for client_id, group in self.groups.items():
            by_group[int(group)].append(str(client_id))
        if not by_group:
            raise ValueError("group scheduler requires at least one group.")
        self.rng = random.Random(int(seed))
        self.group_ids = sorted(by_group)
        self.by_group = {}
        for group_id in self.group_ids:
            values = sorted(by_group[group_id])
            self.rng.shuffle(values)
            self.by_group[group_id] = values
        self.group_cursor = {group_id: 0 for group_id in self.group_ids}
        self.round_index = 0

    def _round_budget(self) -> dict[int, int]:
        q_hat = len(self.group_ids)
        rotated = self.group_ids[self.round_index % q_hat :] + self.group_ids[: self.round_index % q_hat]
        if self.clients_per_round <= q_hat:
            return {group_id: int(group_id in rotated[: self.clients_per_round]) for group_id in self.group_ids}
        base, remainder = divmod(self.clients_per_round, q_hat)
        budget = {group_id: min(base, len(self.by_group[group_id])) for group_id in self.group_ids}
        for group_id in rotated[:remainder]:
            if budget[group_id] < len(self.by_group[group_id]):
                budget[group_id] += 1
        remaining = self.clients_per_round - sum(budget.values())
        while remaining > 0:
            moved = False
            for group_id in rotated:
                if budget[group_id] < len(self.by_group[group_id]):
                    budget[group_id] += 1
                    remaining -= 1
                    moved = True
                    if remaining == 0:
                        break
            if not moved:
                raise ValueError("cannot allocate exactly B distinct clients across groups.")
        return budget

    def _take(self, group_id: int, count: int) -> list[str]:
        ids = self.by_group[group_id]
        selected = []
        for _ in range(int(count)):
            selected.append(ids[self.group_cursor[group_id] % len(ids)])
            self.group_cursor[group_id] += 1
        return selected

    def sample_round(self) -> list[str]:
        budget = self._round_budget()
        selected: list[str] = []
        for group_id in self.group_ids:
            selected.extend(self._take(group_id, budget[group_id]))
        if len(set(selected)) != len(selected) or len(selected) != self.clients_per_round:
            raise RuntimeError("scheduler failed to select exactly B distinct clients.")
        self.round_index += 1
        return selected

    def state_dict(self) -> dict:
        return {"round_index": self.round_index, "group_cursor": dict(self.group_cursor), "rng_state": self.rng.getstate()}

    def load_state_dict(self, state: dict) -> None:
        self.round_index = int(state["round_index"])
        self.group_cursor = {int(k): int(v) for k, v in state["group_cursor"].items()}
        self.rng.setstate(state["rng_state"])


def build_scheduler(name: str, clients, clients_per_round: int, seed: int = 101, true_modality: dict[str, tuple[int, str]] | None = None):
    ids = [str(client.client_id) for client in clients]
    if name == "random":
        return RandomScheduler(ids, clients_per_round, seed)
    if name == "ours":
        return FixedBudgetGroupRoundRobinScheduler({client.client_id: client.pred_cluster for client in clients}, clients_per_round, seed)
    if name == "oracle":
        if true_modality is None:
            raise ValueError("oracle scheduler requires true_modality")
        return FixedBudgetGroupRoundRobinScheduler({client_id: true_modality[client_id][0] for client_id in ids}, clients_per_round, seed)
    raise ValueError(f"unsupported scheduler={name!r}")
