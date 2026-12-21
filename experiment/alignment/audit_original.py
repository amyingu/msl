"""Audit old common-ID feasibility and replay the old label-only sampler on CPU.

Run with python -m experiment.alignment.audit_original from the repository root.
Only counts and file hashes are exported. No features, row indices or IDs leave
the replay. The row index in one dataset/fold uniquely identifies a paired
training example, even though the original clients did not receive this key.
"""
from __future__ import annotations

from collections import Counter
from itertools import product
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from experiment.order.cycle import minimum_cover
from experiment.order.plan import BATCH, PERIOD, ROUNDS
from experiment.order.train import PANELS, inputs, read, require, selection, validate
from experiment.submission.common import digest, read_csv, write_csv
from msl.protocol import SEEDS
from msl.split_learning.binding import CommonLabelBinder
from msl.split_learning.scheduling import canonicalize_groups

ARCHIVE = Path("outputs/order-cycle-v1")
OUTPUT = Path("outputs/alignment-v1/original.csv")


def count_disjoint(queues, valid):
    # Any disjoint subset can be padded to a full rotation with unrestricted
    # tuples, so minimizing the number of forbidden tuples maximizes this count.
    if not valid:
        return 0
    cost = {key: int(key not in valid) for key in product(*queues)}
    return sum(key in valid for key in minimum_cover(queues, cost))


def inspect(panel, groups):
    truth = {r["client_id"]: int(r["true_modality_id"])
             for r in read_csv(panel / "formal_modality.csv")}
    require(canonicalize_groups(truth) == groups, "discovered groups do not cover true modalities")
    payload = torch.load(panel / "dataset.pt", map_location="cpu", weights_only=False, mmap=True)
    labels = payload["train"]["labels"]
    require(not set(payload["train"]["subject_ids"].tolist()).intersection(
        payload["test"]["subject_ids"].tolist()), "train/test subjects overlap")
    queues = [sorted(c for c in groups if groups[c] == g) for g in sorted(set(groups.values()))]
    clients, local = {}, {}
    for row in read(panel / "partition.json")["clients"]:
        cid = row["client_id"]
        index = torch.tensor(row["sample_indices"], dtype=torch.long)
        local[cid] = set(row["sample_indices"])
        require(cid not in clients and len(local[cid]) == len(index), "duplicate client or local sample")
        # A scalar row key replaces the sample tensor. This leaves the historical
        # sampler's label pools, local order, RNG calls and target sequence intact.
        clients[cid] = SimpleNamespace(client_id=cid, samples=index, labels=labels[index],
                                       sequence_lengths=None, encoder=torch.nn.Identity())
    require(clients.keys() == groups.keys(), "unexpected clients")
    for q in queues:
        require(sum(len(local[c]) for c in q) == len(labels)
                and set.union(*(local[c] for c in q)) == set(range(len(labels))),
                "each modality must contain every training row exactly once")
    y = labels.tolist()
    classes = set(y)
    peak_quota = math.ceil(BATCH / len(classes))
    counts, balanced = {}, set()
    for key in product(*queues):
        common = set.intersection(*(local[c] for c in key))
        counts[key] = len(common)
        freq = Counter(y[i] for i in common)
        if all(freq[label] >= peak_quota for label in classes):
            balanced.add(key)
    valid = {k for k, v in counts.items() if v >= BATCH}
    stats = dict(train_rows=len(labels), batch_size=BATCH, period=PERIOD,
                 min_common_ids=min(counts.values()), max_common_ids=max(counts.values()),
                 total_tuples=len(counts), eligible_tuples=len(valid),
                 max_disjoint=count_disjoint(queues, valid), peak_class_quota=peak_quota,
                 balanced_tuples=len(balanced), balanced_max_disjoint=count_disjoint(queues, balanced))
    return clients, labels, counts, stats


def replay(clients, labels, selected, seed):
    binder = CommonLabelBinder(BATCH, seed)
    matched = 0
    seen = [set() for _ in selected[0]]
    for ids in selected:
        batch = binder.bind([clients[c] for c in ids])
        require(not batch.skipped_no_common_labels, "skipped historical batch")
        indices = torch.stack(batch.samples, dim=1)
        require(indices.shape == (BATCH, len(ids)) and (labels[indices] == batch.labels[:, None]).all(),
                "historical label binding mismatch")
        matched += int((indices == indices[:, :1]).all(dim=1).sum())
        for pool, values in zip(seen, batch.samples, strict=True):
            pool.update(values.tolist())
    return matched, 100 * sum(map(len, seen)) / (len(labels) * len(seen))


def audit_fold(ds, fold, manifest):
    source, groups, hashes, refs = inputs(ds, fold)
    base = ARCHIVE / ds / f"fold_{fold}"
    weights = base / "weights.json"
    require(read(weights) == hashes, weights)
    clients, labels, counts, stats = inspect(source / ds, groups)
    for seed, policy in product(SEEDS, ("shuffle", "cycle")):
        directory = base / f"seed_{seed}" / policy
        selected, signature = selection(directory, ds, fold, seed, policy, groups)
        require(selected == selected[:PERIOD] * (ROUNDS // PERIOD), "nonperiodic historical schedule")
        context = dict(dataset=ds, fold=fold, seed=seed, policy=policy, selection_sha256=signature,
                       plan_sha256=digest(directory / "plan.json"), weights_sha256=digest(weights),
                       original_sha256=digest(refs[seed]))
        validate(directory, context)
        plan = read(directory / "plan.json")
        require(plan["groups"] == groups, directory)
        for name, checksum in plan["sources"].items():
            require(digest(Path(name)) == checksum, name)
        if policy == "shuffle":
            for name in ("plan.json", "run.json", "curve.csv", "early.csv", "rounds.csv", "reference.csv"):
                path = directory / name
                require(digest(path) == manifest[str(path.relative_to(ARCHIVE))], path)
        first = [counts[key] for key in selected[:PERIOD]]
        matched, seen_pct = replay(clients, labels, selected, seed)
        yield dict(**context, **stats, first10_min_common_ids=min(first), first10_max_common_ids=max(first),
                   first10_eligible=sum(v >= BATCH for v in first), matched_rows=matched,
                   total_rows=ROUNDS * BATCH, matched_pct=100 * matched / (ROUNDS * BATCH), seen_pct=seen_pct,
                   run_sha256=digest(directory / "run.json"), rounds_sha256=plan["rounds_sha256"],
                   partition_sha256=hashes["partition.json"], dataset_sha256=hashes["dataset.pt"])


def main():
    torch.set_num_threads(1)
    index = ARCHIVE / "base_inputs.csv"
    require(digest(index) == read(ARCHIVE / "cycle.json")["base_inputs_sha256"], index)
    manifest = {r["source"]: r["sha256"] for r in read_csv(index)}
    rows = []
    for ds, folds in PANELS.items():
        for fold in range(folds):
            rows.extend(audit_fold(ds, fold, manifest))
            print("Checked", ds, fold, flush=True)
    write_csv(OUTPUT, rows)
    print("Wrote", len(rows), "records to", OUTPUT)


if __name__ == "__main__":
    main()
