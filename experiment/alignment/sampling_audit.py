"""Independently count prior use by original training row in a CPU replay."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import torch

from experiment.alignment.prepare import private_ids
from experiment.order.plan import BATCH, PERIOD, ROUNDS
from experiment.order.train import read, require
from msl.split_learning.alignment import LeastUsedIdBinder, SampleIdBinder


def check_priority(pool, picked, uses):
    """Ties are legal. No excluded row may have a smaller count than a chosen one."""
    rest = pool - picked
    if rest and picked:
        require(max(uses[i] for i in picked) <= min(uses[i] for i in rest),
                "least-used priority violated")


def audit(base: Path, ds: str, seed: int, catalog: dict[str, list[str]],
          selected: tuple[tuple[str, ...], ...]) -> dict[str, list[dict]]:
    """Return per-aggregation counts, cumulative TV from uniform, and batch digests."""
    panel = base / "preparation" / ds
    partition = read(panel / "partition.json")
    tokens = read(panel / "tokens.json")
    require(set(tokens["train"]).isdisjoint(tokens["test"]), "train/test ID overlap")
    require(catalog == private_ids(partition, tokens["train"]), "incorrect training ID catalog")
    labels = torch.load(panel / "dataset.pt", map_location="cpu", mmap=True,
                        weights_only=False)["train"]["labels"]
    require(labels.shape == (len(tokens["train"]),), "invalid training labels")
    y = labels.tolist()
    classes = sorted(set(y))
    clients, local = {}, {}
    for row in partition["clients"]:
        cid = row["client_id"]
        indices = torch.tensor(row["sample_indices"], dtype=torch.long)
        local[cid] = set(row["sample_indices"])
        clients[cid] = SimpleNamespace(client_id=cid, samples=indices, labels=labels[indices],
                                       sequence_lengths=None, encoder=torch.nn.Identity())
    require(len(selected) == ROUNDS, "incomplete schedule")
    for start in range(0, ROUNDS, PERIOD):
        require(Counter(chain.from_iterable(selected[start:start + PERIOD])) == Counter(clients.keys()),
                "invalid client participation")
    pools = {}
    for edge in set(selected):
        require(len(edge) == len(partition["modalities"]), "incomplete modality tuple")
        pool = set.intersection(*(local[c] for c in edge))
        by_label = defaultdict(set)
        for i in pool:
            by_label[y[i]].add(i)
        pools[edge] = pool, by_label

    samplers = {"random": SampleIdBinder(BATCH, seed, catalog),
                "least": LeastUsedIdBinder(BATCH, seed, catalog),
                "strict": LeastUsedIdBinder(BATCH, seed, catalog, strict=True)}
    reports = {}
    targets = []
    for mode, binder in samplers.items():
        uses, counts, recent = Counter(), Counter(), Counter()
        previous, rows = 0, []
        for t, edge in enumerate(selected, 1):
            pool, by_label = pools[edge]
            batch = binder.bind(clients[c] for c in edge)
            joined = batch.join(batch.samples)
            require(all(torch.equal(a, joined[0]) for a in joined[1:]) and
                    torch.equal(labels[joined[0]], batch.labels), "sample join mismatch")
            picked = set(joined[0].tolist())
            require(len(picked) == BATCH and picked <= pool, "duplicate or unavailable training row")
            if mode == "strict":
                check_priority(pool, picked, uses)
            elif mode == "least":
                require(batch.labels.tolist() == targets[t-1], "different class quotas")
                for members in by_label.values():
                    check_priority(members, members & picked, uses)
            else:
                targets.append(batch.labels.tolist())
            uses.update(picked)
            counts.update(y[i] for i in picked)
            recent.update(y[i] for i in picked)
            if t % PERIOD == 0:
                require(len(uses) == len(binder.seen_ids) and binder.matched_rows == t*BATCH,
                        "inconsistent sample counters")
                tv = .5 * sum(abs(counts[c]/(t*BATCH) - 1/len(classes)) for c in classes)
                period_tv = .5 * sum(abs(recent[c]/(PERIOD*BATCH) - 1/len(classes)) for c in classes)
                rows.append(dict(round=t, seen_ids=len(uses), matched_rows=t*BATCH,
                                 batch_sha256=binder.batch_digest.hexdigest(), new_ids=len(uses)-previous,
                                 period_tv=period_tv, missing_classes=len(classes)-len(recent),
                                 period_class_counts=" ".join(str(recent[c]) for c in classes),
                                 class_tv=tv, max_uses=max(uses.values())))
                recent.clear()
                previous = len(uses)
        reports[mode] = rows
    require(reports["random"][:2] == reports["least"][:2] == reports["strict"][:2],
            "sampling changed the first two rotations")
    return reports
