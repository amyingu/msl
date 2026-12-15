"""Check the cycling MSL step and subsequent encoder handoff on a small CPU batch.

Take the first two scheduled client panels of a real outer training split. Use
the two shortest utterances per class per client as each local sampling pool,
drawing one per class. Retain original padding and lengths. Test both update
counts on the same starting weights, independently of the radio simulation.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch

from experiment.iemocap_cuts import check_cuts, shortest_per_class
from experiment.iemocap_d2d import DATASET, SPEC
from experiment.iemocap_loso import SESSIONS, validate_split
from experiment.iemocap_system_train import BASE, ROOT
from experiment.submission.common import write_csv
from msl.d2d.validation import _equal
from msl.datasets.pipeline import read_true_modality
from msl.protocol import SEEDS
from msl.split_learning.aggregation import initialize_reference_encoders
from msl.split_learning.binding import CyclingLabelBinder
from msl.split_learning.common import _load_clients
from msl.split_learning.group_heads import ActiveEncoderSync
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups


def verify(base, fold, seed, *, pack_valid=False, full_audio=False, device="cpu"):
    validate_split(base, fold, "outer")
    source = base / f"fold_{fold}/outer/preparation" / DATASET
    clients = {c.client_id: c for c in _load_clients(DATASET, source, "robust", torch.device(device), SPEC)}
    groups = canonicalize_groups({cid: c.pred_cluster for cid, c in clients.items()})
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, 3, seed)
    first, second = scheduler.sample_round(), scheduler.sample_round()
    truth = read_true_modality(source / "formal_modality.csv")
    if (set(first) & set(second) or any([truth[c][1] for c in panel] != list(SPEC["modalities"])
                                        for panel in (first, second))):
        raise ValueError("expected disjoint panels with aligned group slots")
    initialize_reference_encoders(clients, groups)
    sync = ActiveEncoderSync(clients, groups)
    sync.prepare(first)
    slots = torch.tensor([groups[c] for c in first], device=device)
    binder = CyclingLabelBinder(SPEC["batch_size"] if full_audio else SPEC["num_classes"], seed)

    def select(cid):
        return clients[cid] if full_audio else shortest_per_class(clients[cid], 2)

    initial = [select(c) for c in first]
    upcoming = {c: select(c) for c in second}
    del clients
    # Only the two selected panels are needed by the check branches.
    sync.clients = {c.client_id: c for c in initial}

    @torch.no_grad()
    def handoff(peers, model):
        # Start each branch at the exact same point after the first draw.
        relay = copy.copy(sync)
        relay.owners = sync.owners.copy()
        relay.clients = {**peers, **copy.deepcopy(upcoming)}
        relay.prepare(second)
        next_clients = [relay.clients[c] for c in second]
        for old, new in zip(first, next_clients, strict=True):
            _equal(peers[old].encoder.state_dict(), new.encoder.state_dict())
            if new.optimizer.state or not peers[old].optimizer.state:
                raise AssertionError("encoder transfer must leave optimizer moments on the sender")
        batch = copy.deepcopy(binder).bind(next_clients)
        tokens = torch.stack([c.encoder.eval()(x, lengths) for c, x, lengths in
                              zip(next_clients, batch.samples, batch.sequence_lengths, strict=True)], 1)
        logits = model.eval()(tokens, batch.mask, slots)
        if not torch.isfinite(logits).all():
            raise AssertionError("nonfinite prediction after handoff")
        return logits

    rows = check_cuts(initial, slots, seed, group_heads=True, binder=binder, handoff=handoff,
                      pack_valid=pack_valid, full_audio=full_audio)
    return [dict(fold=fold, method="msl_cycle", **row, pool_per_class=None if full_audio else 2,
                 handoff_match=True) for row in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=ROOT / "tables/cut_checks.csv")
    parser.add_argument("--fold", type=int, choices=SESSIONS, default=SESSIONS[0])
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    args = parser.parse_args()
    results = verify(args.base, args.fold, args.seed)
    write_csv(args.output, results)
    print(f"Passed {len(results)} exact CPU step, state transfer and next-panel prediction checks.")
