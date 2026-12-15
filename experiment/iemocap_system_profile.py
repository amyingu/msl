"""CPU microbenchmarks used by the IEMOCAP system replay, with training partitions only."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from statistics import mean
import time
from types import SimpleNamespace

import torch
from torch import nn
from threadpoolctl import threadpool_limits

from experiment.iemocap_loso import ROOT as BASE, SESSIONS, split_sessions, validate_split
from experiment.submission.common import digest, export_json
from msl.baselines.federated import average_states
from msl.d2d.measurements.environment import configure_single_thread, pin_current_process
from msl.d2d.measurements.frequency import read_cpu_mhz
from msl.datasets.pipeline import reconstruct_clients
from msl.discovery.robust import activity_signature, group_signatures, sequence_features
from msl.models.encoders import create_encoder, LATENT_DIM
from msl.protocol import DATASETS, ROUNDS, TRAIN_DEFAULTS
from msl.split_learning.binding import CommonLabelBinder, CyclingLabelBinder, WeakBatch
from msl.split_learning.common import ClientState, _load_assignments
from msl.split_learning.group_heads import GroupHeadServer
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, RandomScheduler, canonicalize_groups
from msl.split_learning.step import _update_server

OUTPUT = Path("outputs/iemocap-system-v1/cpu.json")
SPEC = DATASETS["iemocap"]
BATCH, CLASSES, SLOTS = SPEC["batch_size"], SPEC["num_classes"], len(SPEC["modalities"])
SEED = 101


def benchmark(fn, repeats):
    """Average one process-CPU interval over warmed calls, omitting construction and imports."""
    if repeats < 1:
        raise ValueError("positive repeat count required")
    fn()
    start = time.process_time_ns()
    for _ in range(repeats):
        fn()
    return (time.process_time_ns() - start) / 1e9 / repeats


def server_time(updates, repeats):
    """Use the actual loss, gradients and AdamW updates with shape-matched leaf activations."""
    model = GroupHeadServer(CLASSES, SLOTS)
    opt = torch.optim.AdamW(model.parameters(), lr=SPEC["server_lr"] * model.lr_factor,
                            weight_decay=TRAIN_DEFAULTS["weight_decay"])
    # The shared update routine clears client gradients, which are empty here.
    clients = [SimpleNamespace(optimizer=torch.optim.AdamW(nn.Linear(1, 1).parameters()))
               for _ in range(SLOTS)]
    weak = WeakBatch([str(i) for i in range(SLOTS)], list(range(CLASSES)),
                     dict.fromkeys(range(CLASSES), BATCH // CLASSES), [],
                     torch.arange(BATCH) % CLASSES, [], torch.ones(BATCH, SLOTS, dtype=torch.bool))
    originals = [(c, None, torch.randn(BATCH, LATENT_DIM, requires_grad=True)) for c in clients]
    groups = torch.arange(SLOTS)

    def step():
        for _, _, cut in originals:
            cut.grad = None
        return _update_server(model, opt, originals, weak, None, TRAIN_DEFAULTS["max_grad_norm"],
                              groups, None, updates)

    seconds = benchmark(step, repeats)
    if any(cut.grad is None or not torch.isfinite(cut.grad).all() for _, _, cut in originals):
        raise ValueError("invalid cut gradients")
    return seconds


def model_bytes(model):
    return sum(v.numel() * v.element_size() for v in model.state_dict().values())


def shared_costs(folder, repeats):
    partition = json.loads((folder / "partition.json").read_text())
    groups = _load_assignments(folder / "discovery/assignments.csv", "robust")
    schedulers = {"msl": FixedBudgetGroupRoundRobinScheduler(groups, SLOTS, SEED),
                  "fed": RandomScheduler(sorted(groups), SLOTS, SEED)}
    costs = dict(server_s={str(n): server_time(n, repeats) for n in (1, 5)},
                 selection_s={name: benchmark(s.sample_round, repeats * ROUNDS) for name, s in schedulers.items()},
                 average_s={}, encoder_bytes={}, head_bytes=model_bytes(nn.Linear(LATENT_DIM, CLASSES)))
    for mod in partition["modalities"]:
        name = mod["modality_name"]
        enc = create_encoder("iemocap", mod["encoder_type"], mod["input_shape"])
        model = nn.ModuleDict(dict(encoder=enc, head=nn.Linear(LATENT_DIM, CLASSES)))
        costs["encoder_bytes"][name] = model_bytes(enc)
        states = [copy.deepcopy(model.state_dict()) for _ in range(SLOTS)]
        costs["average_s"][name] = {}
        for n in range(1, SLOTS + 1):
            def aggregate():
                model.load_state_dict(average_states(states[:n], [1] * n))
            costs["average_s"][name][str(n)] = benchmark(aggregate, repeats)
    return costs


def profile_fold(base, fold, split, cpu, repeats):
    validate_split(base, fold, split)
    src = base / f"fold_{fold}" / split / "preparation/iemocap"
    partition = json.loads((src / "partition.json").read_text())
    train_ids, _ = split_sessions(fold, split)
    data = torch.load(src / "dataset.pt", map_location="cpu", mmap=True, weights_only=True)
    if (partition["train_ids"] != list(train_ids)
            or sorted(data["train"]["session_ids"].unique().tolist()) != list(train_ids)):
        raise ValueError("unexpected training split")
    raw = reconstruct_clients(partition, data)
    del data
    groups = canonicalize_groups(_load_assignments(src / "discovery/assignments.csv", "robust"))
    clients = {}
    signatures, cycles, seconds, fed_sampling = [], {}, {}, {}
    generator = torch.Generator().manual_seed(SEED)
    for row in raw:
        cid, name = row["client_id"], row["true_modality_name"]
        x, y, lengths = row["samples"], row["labels"], row["sequence_lengths"]
        clients[cid] = ClientState(cid, x, y, nn.Identity(), sequence_lengths=lengths)

        def signature():
            return activity_signature(sequence_features(x, lengths), y.numpy(), CLASSES)

        if name not in fed_sampling:
            signature()  # Exclude one warmup per input layout.
            def sample():
                ids = torch.randperm(len(y), generator=generator)[:BATCH]
                return x[ids], y[ids], lengths[ids]
            fed_sampling[name] = benchmark(sample, repeats)
        before = read_cpu_mhz(cpu)
        start = time.process_time_ns()
        signatures.append(signature())
        seconds[cid] = (time.process_time_ns() - start) / 1e9
        cycles[cid] = seconds[cid] * (before + read_cpu_mhz(cpu)) * 5e5
    inferred = canonicalize_groups(dict(zip(clients, group_signatures(signatures), strict=True)))
    sizes = {s.nbytes for s in signatures}
    if len(sizes) != 1 or inferred != groups or len(groups) != 30:
        raise ValueError("profiled robust grouping does not match the training partition")
    discovery = benchmark(lambda: group_signatures(signatures), repeats)
    schedule = FixedBudgetGroupRoundRobinScheduler(groups, SLOTS, SEED)
    batches = [[clients[c] for c in schedule.sample_round()] for _ in range(ROUNDS)]
    binding = {}
    for method, cls in (("msl_cycle", CyclingLabelBinder), ("msl_replay", CommonLabelBinder)):
        cls(BATCH, SEED).bind(batches[0])
        binder = cls(BATCH, SEED)
        start = time.process_time_ns()
        for selected in batches:
            binder.bind(selected)
        binding[method] = (time.process_time_ns() - start) / 1e9 / ROUNDS
    return dict(signature_cycles=cycles, signature_s=seconds, signature_bytes=sizes.pop(),
                discovery_s=discovery, binding_s=binding, fed_sampling_s=fed_sampling,
                partition_sha256=digest(src / "partition.json"), train_sessions=list(train_ids))


def run(base, output, cpu, repeats):
    if repeats < 3:
        raise ValueError("need at least three warmed measurements")
    pin_current_process(cpu)
    threads = configure_single_thread()
    torch.manual_seed(SEED)
    with threadpool_limits(limits=1):
        result = shared_costs(base / "fold_1/outer/preparation/iemocap", repeats)
        for split, field in (("outer", "folds"), ("inner", "inner_folds")):
            result[field] = {}
            for f in SESSIONS:
                row = profile_fold(base, f, split, cpu, repeats)
                result[field][str(f)] = row
                print(split, f, "mean client signature CPU s", round(mean(row["signature_s"].values()), 4),
                      flush=True)
    result.update(cpu=cpu, threads=threads, torch=str(torch.__version__), repeats=repeats, batch=BATCH,
                  classes=CLASSES, slots=SLOTS, seed=SEED, notes=[
        "Single pinned CPU, process time. Input loading, construction and warmup excluded.",
        "Server: random float32 leaf cuts, balanced labels, true joint objective and AdamW updates.",
        "FedAvg: per modality, independently allocated encoder + head states, average and load.",
        "Fed sampling: per local batch, first client per modality, indexing inputs, lengths and labels.",
        "Binding: mean per round over 200 scheduled batches, three clients processed serially on CPU.",
        "Selection: one scheduler draw. Planning, model copying for active sync and transport excluded.",
        "Discovery: group_signatures on real training signatures, per split.",
        "Signature cycles: one full pass per client after warmup per modality, endpoint mean CPU Hz."
    ])
    export_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cpu", type=int, default=17)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    run(args.base, args.output, args.cpu, args.repeats)
