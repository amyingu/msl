"""Train-only IEMOCAP grouping checks with variable-length sequence fingerprints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from experiment.submission.common import write_csv
from experiment.submission.discovery import SCENARIOS, partition
from msl.discovery.robust import UNASSIGNED, activity_signature, group_signatures, sequence_features
from msl.protocol import NUM_CLASSES
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import canonicalize_groups


def trial(features, labels, sessions, scenario, seed, prepared, main_groups):
    signatures, truth, indices = [], [], []
    for m, x in enumerate(features):
        if scenario == "sessions":
            parts = [torch.where(sessions == sid)[0] for sid in sessions.unique()]
        else:
            count = 5 if scenario == "imbalance" and m == (seed - 42) % len(features) else 10
            parts = partition(labels, count, seed + m, scenario)
        for idx in parts:
            signatures.append(activity_signature(x[idx.numpy()], labels[idx].numpy(), NUM_CLASSES["iemocap"]))
            truth.append(m)
            indices.append(idx.tolist())
    error = ""
    try:
        pred = group_signatures(signatures)
    except ValueError as exc:
        pred = np.full(len(signatures), UNASSIGNED)
        error = str(exc)
    keep = pred != UNASSIGNED
    if scenario == "baseline" and seed == 42:
        if [c["sample_indices"] for c in prepared] != indices:
            raise ValueError("main client split does not match")
        mapping = {c["client_id"]: int(v) for c, v in zip(prepared, pred, strict=True)}
        if canonicalize_groups(mapping) != canonicalize_groups(main_groups):
            raise ValueError("replayed groups differ from training assignments")
    ari = nmi = None
    if keep.any():
        ari = adjusted_rand_score(np.asarray(truth)[keep], pred[keep])
        nmi = normalized_mutual_info_score(np.asarray(truth)[keep], pred[keep])
    return dict(scenario=scenario, seed=seed if scenario != "sessions" else None, clients=len(pred),
                assigned=int(keep.sum()), empty=sum(len(ids) == 0 for ids in indices),
                incomplete_labels=sum(bool((s.counts == 0).any()) for s in signatures),
                predicted_k=len(set(pred[keep])), ari=ari, nmi=nmi,
                exact=bool(keep.all() and ari == 1), bytes_per_client=signatures[0].nbytes, error=error)


def run(root):
    folder = root / "preparation/iemocap"
    train = torch.load(folder / "dataset.pt", map_location="cpu", weights_only=True, mmap=True)["train"]
    features = [sequence_features(x, n) for x, n in zip(train["modalities"], train["modality_lengths"], strict=True)]
    clients = json.loads((folder / "partition.json").read_text())["clients"]
    assignments = _load_assignments(folder / "discovery/assignments.csv", "robust")
    cases = [(scenario, seed) for scenario in SCENARIOS for seed in (42, 43, 44, 142, 143, 144)]
    rows = [trial(features, train["labels"], train["session_ids"], scenario, seed, clients, assignments)
            for scenario, seed in cases + [("sessions", 42)]]
    write_csv(root / "discovery/trials.csv", rows)
    summary = []
    for scenario in (*SCENARIOS, "sessions"):
        block = [r for r in rows if r["scenario"] == scenario]
        ok = [r for r in block if r["ari"] is not None]
        summary.append(dict(scenario=scenario, trials=len(block), scored=len(ok),
                            exact=sum(r["exact"] for r in block),
                            clients=sum(r["clients"] for r in block),
                            assigned=sum(r["assigned"] for r in block), empty=sum(r["empty"] for r in block),
                            incomplete_labels=sum(r["incomplete_labels"] for r in block),
                            mean_ari=float(np.mean([r["ari"] for r in ok])) if ok else None))
    write_csv(root / "discovery/summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/iemocap-v1"))
    run(parser.parse_args().root)
