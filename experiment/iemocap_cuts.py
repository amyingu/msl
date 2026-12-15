"""Verify a single IEMOCAP training step at each D2D cut on CPU.

Use the shortest training example per class from one client per modality.
Keep the full padded tensors and their true lengths. This small numerical
check is independent of the batch-32 timing calibration.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
from pathlib import Path

import torch

from experiment.iemocap_d2d import DATASET, DEFAULT_ROOT, SPEC
from experiment.submission.common import write_csv
from msl.d2d.clock import D2D_REVERSE_PROTOCOL_BYTES, D2D_STATE_PROTOCOL_BYTES
from msl.d2d.encoder_stages import legal_cuts, stage_specs
from msl.d2d.execution import D2DExecutionPlan, d2d_split_learning_step
from msl.d2d.validation import _equal
from msl.datasets.pipeline import read_true_modality
from msl.models.server import Stage3Server
from msl.protocol import SEEDS, TRAIN_DEFAULTS
from msl.split_learning.binding import CommonLabelBinder
from msl.split_learning.common import _load_clients, clustered_server_seed
from msl.split_learning.group_heads import GroupHeadServer
from msl.split_learning.scheduling import canonicalize_groups
from msl.split_learning.step import split_learning_step


def shortest_per_class(client, per_class=1):
    lengths = client.sequence_lengths
    if lengths is None or (lengths < 1).any() or (lengths > client.samples.size(1)).any():
        raise ValueError("invalid training sequence lengths")
    indices = []
    for label in range(SPEC["num_classes"]):
        pool = torch.where(client.labels == label)[0]
        if len(pool) < per_class:
            raise ValueError("representative lacks enough examples per class")
        indices.append(pool[lengths[pool].argsort(stable=True)[:per_class]])
    pick = torch.cat(indices)
    return replace(client, samples=client.samples[pick], labels=client.labels[pick],
                   sequence_lengths=lengths[pick])


def representatives(source):
    clients = _load_clients(DATASET, source, "robust", torch.device("cpu"), SPEC)
    groups = canonicalize_groups({c.client_id: c.pred_cluster for c in clients})
    truth = read_true_modality(source / "formal_modality.csv")
    selected = []
    for name in SPEC["modalities"]:
        members = [c for c in clients if truth[c.client_id][1] == name]
        selected.append(shortest_per_class(min(members, key=lambda c: c.client_id)))
    slots = [groups[c.client_id] for c in selected]
    if sorted(slots) != list(range(len(selected))) or set(groups.values()) != set(slots):
        raise ValueError("expected three distinct predicted slots")
    return selected, torch.tensor(slots)


def _packed_volume(trace, encoder, samples, lengths):
    """Check both directions from independent layer dimensions and true batch lengths."""
    stage = stage_specs(encoder)[trace.cut].name
    batch, steps = samples.shape[:2]
    temporal = stage in ("conv", "gru")
    channels = encoder.gru.input_size if stage == "conv" else encoder.proj.in_features
    valid = int(lengths.sum()) if temporal else batch
    padded = batch * steps if temporal else batch
    metadata = 8 * batch if temporal else 0
    unit = channels * next(encoder.parameters()).element_size()
    if trace.length_bytes != metadata or trace.activation_bytes != valid * unit or valid > padded:
        raise AssertionError("unexpected packed activation or length size")
    fixed = (trace.suffix_state_bytes + trace.suffix_parameter_gradient_bytes + trace.suffix_buffer_bytes
             + metadata + int(D2D_STATE_PROTOCOL_BYTES + D2D_REVERSE_PROTOCOL_BYTES))
    return dict(valid_steps=valid if temporal else None, padded_steps=padded if temporal else None,
                activation_bytes=trace.activation_bytes, gradient_bytes=trace.cut_gradient_bytes,
                length_bytes=metadata, dense_bytes=fixed + 2 * padded * unit,
                packed_bytes=fixed + 2 * valid * unit)


def check_cuts(clients, slots, seed, group_heads=False, *, binder=None, handoff=None,
               pack_valid=False, full_audio=False):
    batch = (binder or CommonLabelBinder(SPEC["num_classes"], seed)).bind(clients)
    count = SPEC["batch_size"] // SPEC["num_classes"] if full_audio else 1
    if (batch.skipped_no_common_labels or len(batch.per_label_counts) != SPEC["num_classes"]
            or set(batch.per_label_counts.values()) != {count}):
        raise ValueError("unexpected per-class sample count")
    torch.manual_seed(clustered_server_seed(seed, DATASET, len(clients)))
    if group_heads:
        server = GroupHeadServer(SPEC["num_classes"], len(clients))
    else:
        server = Stage3Server(SPEC["num_classes"], SPEC["dropout"], num_slots=len(clients))
    server.to(slots.device)
    volume = {}

    def state(model, optimizer):
        return model.state_dict(), [p.grad for p in model.parameters()], optimizer.state_dict()

    def run(tau, plan=None):
        peers, model = copy.deepcopy(({c.client_id: c for c in clients}, server))
        lr = SPEC["server_lr"] * (GroupHeadServer.lr_factor if group_heads else 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                      weight_decay=TRAIN_DEFAULTS["weight_decay"])
        args = (model, optimizer, peers, batch, None, TRAIN_DEFAULTS["max_grad_norm"])
        kwargs = dict(group_ids=slots, server_updates=tau, verify_client_updates=True)
        torch.manual_seed(seed)
        if plan is None:
            result = split_learning_step(*args, **kwargs)
        else:
            offloaded = d2d_split_learning_step(*args, plan=plan, **kwargs)
            trace = offloaded.trace
            if (trace.activation_bytes != trace.cut_gradient_bytes or
                    trace.suffix_state_bytes != trace.suffix_parameter_gradient_bytes + trace.suffix_buffer_bytes):
                raise AssertionError("inconsistent D2D tensor byte counts")
            if pack_valid:
                i = batch.client_ids.index(plan.owner_id)
                volume.update(_packed_volume(trace, clients[i].encoder, batch.samples[i], batch.sequence_lengths[i]))
            result = offloaded.split
        probe = handoff(peers, model) if handoff is not None else None
        return (result.logits, result.loss, result.cut_grad_norms, result.updated_client_ids, probe,
                state(model, optimizer), {cid: state(c.encoder, c.optimizer) for cid, c in peers.items()})

    rows = []
    for tau in ((5,) if full_audio else (1, 5)):
        reference = run(tau)
        for i, owner in enumerate(clients):
            helper = clients[(i + 1) % len(clients)]
            name = SPEC["modalities"][i]
            for cut in legal_cuts(owner.encoder):
                if full_audio and (name, cut) != ("audio", 0):
                    continue
                plan = D2DExecutionPlan(owner.client_id, helper.client_id, cut, pack_valid=pack_valid)
                try:
                    _equal(reference, run(tau, plan))
                except AssertionError as exc:
                    raise AssertionError(f"mismatch for {name}, cut={cut}, tau={tau}") from exc
                rows.append(dict(seed=seed, batch_size=len(batch.labels), server_updates=tau,
                                 modality=name, cut=cut, after_stage=stage_specs(owner.encoder)[cut].name,
                                 exact_match=True, **volume))
    if len(rows) != (1 if full_audio else 14):
        raise AssertionError("incomplete IEMOCAP cut panel")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--group-heads", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    args = parser.parse_args()
    clients, slots = representatives(args.root / "preparation" / DATASET)
    rows = check_cuts(clients, slots, args.seed, args.group_heads)
    filename = "head_cut_checks.csv" if args.group_heads else "cut_checks.csv"
    write_csv(args.output or args.root / "d2d" / filename, rows)
    print(f"Passed {len(rows)} exact IEMOCAP CPU comparisons across seven cuts and tau=1,5")


if __name__ == "__main__":
    main()
