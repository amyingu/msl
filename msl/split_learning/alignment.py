"""Sample-ID binding for single-modality clients and server-side feature joins."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import random

import torch

from msl.split_learning.binding import WeakBatch, _module_device, _move_batch


@dataclass(kw_only=True)
class SampleIdBatch(WeakBatch):
    # Each encoder runs in its local row order. The server uses only the IDs
    # accompanying the cuts, never the clients' row numbers, to match features.
    uploaded_ids: list[tuple[str, ...]] = field(repr=False)
    fusion_ids: list[tuple[str, ...]] = field(repr=False)

    def join(self, cuts: list[torch.Tensor]) -> list[torch.Tensor]:
        n = len(self.labels)
        requested = set(self.fusion_ids[0])
        if len(requested) != n or len(cuts) != len(self.client_ids):
            raise ValueError("invalid sample-ID batch dimensions")
        features = []
        for cut, uploaded, order in zip(cuts, self.uploaded_ids, self.fusion_ids, strict=True):
            rows = {uid: i for i, uid in enumerate(uploaded)}
            if (len(cut) != n or len(uploaded) != n or rows.keys() != requested
                    or len(order) != n or set(order) != requested):
                raise ValueError("feature IDs must be a bijection of the requested sample IDs")
            # Autograd scatters gradients back into the upload order, including
            # when a helper produced the suffix of an owner's encoder.
            index = torch.tensor([rows[uid] for uid in order], device=cut.device, dtype=torch.long)
            features.append(cut.index_select(0, index))
        return features


class SampleIdBinder:
    """Draw a common batch without replacement, balancing classes when possible.

    The ID lists must follow each client's local sample order. Random ID values
    themselves never influence the draw. The paired negative control uses a
    separate RNG and only changes feature pairing within a label after upload.
    """

    def __init__(self, batch_size: int, seed: int, client_ids_by_row: dict[str, list[str]],
                 *, permute_within_label: bool = False):
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.rows = {}
        for cid, ids in client_ids_by_row.items():
            if not ids or any(not isinstance(uid, str) or not uid for uid in ids) or len(set(ids)) != len(ids):
                raise ValueError("expected unique nonempty sample IDs per client")
            self.rows[cid] = {uid: i for i, uid in enumerate(ids)}
        self.rng = random.Random(int(seed))
        self.control = random.Random(f"within-label/{seed}") if permute_within_label else None
        self.remainder_cursor = 0
        self.seen_ids: set[str] = set()
        self.matched_rows = 0
        self.batch_digest = sha256()

    def _pools(self, clients):
        indices, labels = [], []
        for client in clients:
            rows = self.rows.get(client.client_id)
            if (rows is None or len(rows) != len(client.samples) or client.labels.shape != (len(rows),)
                    or (client.sequence_lengths is not None and len(client.sequence_lengths) != len(rows))):
                raise ValueError("one ID is required per client sample, label and sequence length")
            indices.append(rows)
            labels.append(client.labels.detach().cpu().tolist())
        pools = defaultdict(list)
        # Dictionary iteration retains the first client's local row order.
        for uid in indices[0]:
            if all(uid in rows for rows in indices[1:]):
                label = labels[0][indices[0][uid]]
                if any(y[rows[uid]] != label for rows, y in zip(indices[1:], labels[1:])):
                    raise ValueError("conflicting labels for a shared sample ID")
                pools[label].append(uid)
        if sum(map(len, pools.values())) < self.batch_size:
            raise ValueError("fewer common sample IDs than the requested batch size")
        return pools

    def _targets(self, pools):
        labels = sorted(pools)
        start = self.remainder_cursor % len(labels)
        self.remainder_cursor = (start + 1) % len(labels)
        # Mirror CommonLabelBinder's rotating class order. When a rare class
        # runs out, reallocate its remaining quota without duplicating IDs.
        counts = Counter()
        targets = []
        while len(targets) < self.batch_size:
            for label in labels[start:] + labels[:start]:
                if counts[label] < len(pools[label]):
                    counts[label] += 1
                    targets.append(label)
                    if len(targets) == self.batch_size:
                        break
        return targets, counts

    def _draw(self, pools):
        targets, counts = self._targets(pools)
        draws = {label: iter(self.rng.sample(pools[label], counts[label])) for label in sorted(pools)}
        return targets, tuple(next(draws[label]) for label in targets)

    def _permute(self, ids, targets):
        # An independent nonzero cyclic shift per class eliminates accidental
        # exact matches except when there is only one row of that class.
        positions = defaultdict(list)
        for i, label in enumerate(targets):
            positions[label].append(i)
        result = list(ids)
        for group in positions.values():
            if len(group) > 1:
                shift = self.control.randrange(1, len(group))
                for j, i in enumerate(group):
                    result[i] = ids[group[(j + shift) % len(group)]]
        return tuple(result)

    def bind(self, selected_clients) -> SampleIdBatch:
        clients = list(selected_clients)
        client_ids = [c.client_id for c in clients]
        if len(clients) < 2 or len(set(client_ids)) != len(clients):
            raise ValueError("expected at least two distinct clients")
        pools = self._pools(clients)
        targets, ids = self._draw(pools)
        self.batch_digest.update(repr((client_ids, targets, ids)).encode())
        samples, lengths, uploads, orders = [], [], [], []
        for i, client in enumerate(clients):
            rows = self.rows[client.client_id]
            local_ids = tuple(sorted(ids, key=rows.__getitem__))
            uploads.append(local_ids)
            orders.append(self._permute(ids, targets) if i and self.control is not None else ids)
            pick = torch.tensor([rows[uid] for uid in local_ids], dtype=torch.long)
            device = _module_device(client.encoder)
            samples.append(_move_batch(client.samples[pick], device))
            seq = client.sequence_lengths
            lengths.append(None if seq is None else _move_batch(seq[pick], device))
        self.seen_ids.update(ids)
        self.matched_rows += sum(len(set(row)) == 1 for row in zip(*orders, strict=True))
        device = samples[0].device
        return SampleIdBatch(
            client_ids=client_ids, common_labels=sorted(pools), per_label_counts=dict(Counter(targets)),
            samples=samples, labels=torch.tensor(targets, dtype=torch.long, device=device),
            sequence_lengths=lengths, uploaded_ids=uploads, fusion_ids=orders,
            mask=torch.ones((self.batch_size, len(clients)), dtype=torch.bool, device=device),
        )


class LeastUsedIdBinder(SampleIdBinder):
    """Prefer the least seen common IDs, with ties sampled without replacement.

    By default the original class order and quotas are exact. Strict mode
    prioritizes lower visit counts across classes, adjusting quotas only if
    needed. Visits are per training run, including all earlier partner sets.
    """

    def __init__(self, batch_size, seed, client_ids_by_row, *, strict=False):
        super().__init__(batch_size, seed, client_ids_by_row)
        self.strict = strict
        self.uses = Counter()

    def _draw(self, pools):
        targets, counts = self._targets(pools)
        levels = defaultdict(lambda: defaultdict(list))
        for label, pool in pools.items():
            for uid in pool:
                levels[self.uses[uid]][label].append(uid)
        if self.strict and len(levels) > 1:
            # At the batch boundary take everything cheaper, nothing more
            # expensive, then fill ties as close to the original quotas as possible.
            taken = Counter()
            for level in sorted(levels):
                available = Counter({y: len(ids) for y, ids in levels[level].items()})
                if sum(taken.values()) + sum(available.values()) >= self.batch_size:
                    break
                taken.update(available)
            upper = taken + available
            # Preserve target positions unless a class must donate slots.
            kept = Counter()
            replace = []
            for i, y in enumerate(targets):
                if kept[y] < upper[y]:
                    kept[y] += 1
                else:
                    replace.append(i)
            for y, deficit in (taken - kept).items():
                for _ in range(deficit):
                    if not replace:
                        j = next(j for j in reversed(range(len(targets))) if kept[targets[j]] > taken[targets[j]])
                        kept[targets[j]] -= 1
                        replace.append(j)
                    targets[replace.pop()] = y
                    kept[y] += 1
            order = sorted(pools)
            while replace:
                for y in order:
                    if replace and kept[y] < upper[y]:
                        targets[replace.pop()] = y
                        kept[y] += 1
            counts = kept
        selected = {}
        for y in sorted(pools):
            picked = []
            for level in sorted(levels):
                pool = levels[level][y]
                k = min(len(pool), counts[y] - len(picked))
                if k:
                    picked.extend(self.rng.sample(pool, k))
                if len(picked) == counts[y]:
                    break
            selected[y] = iter(picked)
        ids = tuple(next(selected[y]) for y in targets)
        self.uses.update(ids)
        return targets, ids
