"""Replay aligned draws on CPU and report coverage at each aggregation."""
from __future__ import annotations

from collections import Counter
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import torch

from experiment.alignment.prepare import private_ids
from experiment.order.plan import BATCH, PERIOD, ROUNDS
from experiment.order.train import read, require
from msl.split_learning.alignment import SampleIdBinder


class _ReplayBinder(SampleIdBinder):
    """Pool membership is static across policies. Draw state is private to each."""

    def __init__(self, seed, catalog, cache):
        super().__init__(BATCH, seed, catalog)
        self.cache = cache
        self.period_pool = set()

    def _pools(self, clients):
        # Preserve the ordered tuple: the first client determines the draw order.
        key = tuple(c.client_id for c in clients)
        if key not in self.cache:
            self.cache[key] = super()._pools(clients)
        pools = self.cache[key]
        self.period_pool.update(chain.from_iterable(pools.values()))
        return pools


def audit_draws(base: Path, ds: str, seed: int, catalog: dict[str, list[str]],
                trajectories: dict[str, tuple[tuple[str, ...], ...]]) -> dict[str, list[dict]]:
    """Load only training labels and substitute scalar training indices for features.

    The replay checks that the actual join restores the same training row across
    modalities. Returned values contain only counts and the cumulative digest.
    """
    panel = base / "preparation" / ds
    partition = read(panel / "partition.json")
    tokens = read(panel / "tokens.json")
    require(set(tokens["train"]).isdisjoint(tokens["test"]), "train/test ID overlap")
    require(catalog == private_ids(partition, tokens["train"]), "incorrect training ID catalog")
    labels = torch.load(panel / "dataset.pt", map_location="cpu", mmap=True,
                        weights_only=False)["train"]["labels"]
    require(labels.shape == (len(tokens["train"]),), "training label count")
    clients = {}
    for row in partition["clients"]:
        cid = row["client_id"]
        indices = torch.tensor(row["sample_indices"], dtype=torch.long)
        clients[cid] = SimpleNamespace(client_id=cid, samples=indices, labels=labels[indices],
                                       sequence_lengths=None, encoder=torch.nn.Identity())

    cache, reports = {}, {}
    for name, trajectory in trajectories.items():
        require(len(trajectory) == ROUNDS, "incomplete trajectory")
        binder = _ReplayBinder(seed, catalog, cache)
        reachable, rows = set(), []
        for start in range(0, ROUNDS, PERIOD):
            rotation = trajectory[start:start + PERIOD]
            require(Counter(chain.from_iterable(rotation)) == Counter(clients.keys()), "client coverage")
            previous = len(binder.seen_ids)
            sampled = set()
            for ids in rotation:
                require(len(ids) == len(partition["modalities"]), "incomplete modality tuple")
                batch = binder.bind(clients[c] for c in ids)
                aligned = batch.join(batch.samples)
                require(all(torch.equal(a, aligned[0]) for a in aligned[1:]) and
                        torch.equal(labels[aligned[0]], batch.labels), "training row mismatch")
                sampled.update(batch.fusion_ids[0])
            reachable.update(binder.period_pool)
            rows.append(dict(round=start + PERIOD, period_reachable_ids=len(binder.period_pool),
                             period_seen_ids=len(sampled), new_ids=len(binder.seen_ids) - previous,
                             reachable_ids=len(reachable), seen_ids=len(binder.seen_ids),
                             matched_rows=binder.matched_rows, batch_sha256=binder.batch_digest.hexdigest()))
            binder.period_pool.clear()
        reports[name] = rows
    return reports
