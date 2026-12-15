"""IEMOCAP M1 device/network replay. No end-to-end timing or model quality claim.

Run from the repository root with python -m experiment.iemocap_d2d.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev

import torch

from experiment.submission.common import digest, export_json, write_csv
from msl.d2d.clock import DEFAULT_TRAFFIC_WEIGHT, StageCost, neural_trace
from msl.d2d.encoder_stages import run_all_stages, run_stage, stage_specs
from msl.d2d.measurements.client import _buffer_bytes, _param_bytes, _tensor_bytes
from msl.d2d.measurements.environment import configure_single_thread, pin_current_process
from msl.d2d.measurements.frequency import read_cpu_mhz
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world
from msl.datasets.pipeline import read_true_modality
from msl.models.encoders import create_encoder
from msl.protocol import DATASETS, ROUNDS, SEEDS, TRAIN_DEFAULTS
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups

DATASET = "iemocap"
SPEC = DATASETS[DATASET]
BATCH = SPEC["batch_size"]
POLICIES = ("ours_no_d2d", "ours_d2d", "msl_robust", "csfl_g")
DEFAULT_ROOT = Path("outputs/iemocap-v1")


def balanced_indices(labels, repeats, rng):
    """Match the equal per-emotion quota used by CommonLabelBinder."""
    quota, remainder = divmod(BATCH, SPEC["num_classes"])
    if remainder:
        raise ValueError("IEMOCAP requires equal per-class quotas")
    blocks = []
    for k in range(SPEC["num_classes"]):
        ids = torch.where(labels == k)[0]
        if len(ids) < quota * repeats:
            raise ValueError("insufficient training samples for disjoint batches")
        blocks.append(ids[torch.randperm(len(ids), generator=rng)[:quota * repeats]])
    return torch.stack(blocks, 1).view(repeats, BATCH)


def measure_batch(encoder, optimizer, x, lengths, cpu):
    """Pass the actual cut gradient through detached stages. Time one update in total."""
    specs = stage_specs(encoder)
    before = read_cpu_mhz(cpu)
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    records, tensors = [], []
    for spec in specs:
        inp = x.detach().requires_grad_(spec.stage_id > 0)
        tick = time.process_time_ns()
        x = run_stage(encoder, spec.stage_id, inp, lengths)
        forward = (time.process_time_ns() - tick) / 1e9
        tensors.append((inp, x))
        # A helper running GRU or attention needs the owner's lengths. They
        # travel only in the forward direction and never reach the server.
        length_bytes = lengths.element_size() if spec.name in ("conv", "gru") else 0
        records.append(dict(stage_id=spec.stage_id, name=spec.name, forward_s=forward,
                            activations=_tensor_bytes(x) / len(lengths), length_bytes=length_bytes,
                            parameters=_param_bytes(spec.module), buffers=_buffer_bytes(spec.module)))
    grad = torch.ones_like(x)
    for record, (inp, y) in reversed(list(zip(records, tensors))):
        record["gradients"] = _tensor_bytes(grad) / len(lengths)
        tick = time.process_time_ns()
        torch.autograd.backward(y, grad)
        record["backward_s"] = (time.process_time_ns() - tick) / 1e9
        grad = inp.grad
    tick = time.process_time_ns()
    optimizer.step()
    optimizer_s = (time.process_time_ns() - tick) / 1e9
    wall = time.perf_counter() - start
    hz = (before + read_cpu_mhz(cpu)) * 5e5
    return dict(stages=records, optimizer_s=optimizer_s, hz=hz, wall_s=wall,
                min_length=int(lengths.min()), max_length=int(lengths.max()),
                mean_length=float(lengths.float().mean()), batch=len(lengths))


def combine(records):
    """Average stage cycles over the real batches. Keep each direction's wire bytes separate."""
    if len(records) < 3 or any(r["batch"] != BATCH or r["hz"] <= 0 for r in records):
        raise ValueError("need at least three calibrated full batches")
    stages = []
    for i, row in enumerate(records[0]["stages"]):
        for r in records:
            if any(r["stages"][i][k] != row[k] for k in ("stage_id", "name", "activations",
                                                        "length_bytes", "gradients", "parameters", "buffers")):
                raise ValueError("inconsistent stage size or order")
        def cycles(key):
            return mean(r["hz"] * r["stages"][i][key] for r in records) / BATCH
        opt = mean(r["hz"] * r["optimizer_s"] for r in records) / BATCH
        stages.append(StageCost(i, row["name"], cycles("forward_s"), cycles("backward_s"),
                                row["activations"] + row["length_bytes"], row["gradients"],
                                row["parameters"], row["buffers"],
                                opt if i == len(records[0]["stages"]) - 1 else 0., BATCH))
    return stages


def calibrate(source, dest, cpu, repeats):
    if repeats < 3:
        raise ValueError("need at least three measured batches")
    pin_current_process(cpu)
    threads = configure_single_thread()
    torch.manual_seed(42)
    data = source / "dataset.pt"
    payload = torch.load(data, map_location="cpu", mmap=True, weights_only=True)
    train = payload["train"]
    modalities = {}
    for index, name in enumerate(payload["modality_names"]):
        x = train["modalities"][index]
        lengths = train["modality_lengths"][index].long()
        batches = balanced_indices(train["labels"], repeats + 1, torch.Generator().manual_seed(42 + index))
        encoder = create_encoder(DATASET, payload["modality_encoder_types"][index], x.shape[1:])
        encoder.eval()
        with torch.no_grad():
            xb, lb = x[batches[0]], lengths[batches[0]]
            torch.testing.assert_close(encoder(xb, lb), run_all_stages(encoder, xb, lb))
        encoder.train()
        optimizer = torch.optim.AdamW(encoder.parameters(), lr=SPEC["client_lr"],
                                      weight_decay=TRAIN_DEFAULTS["weight_decay"])
        records = []
        for j, idx in enumerate(batches):
            row = measure_batch(encoder, optimizer, x[idx], lengths[idx], cpu)
            if j:
                records.append(row)
            print(name, j, "batch wall seconds", round(row["wall_s"], 4), flush=True)
        modalities[name] = dict(stage_costs=[asdict(s) for s in combine(records)],
                                training_mean_length=float(lengths.float().mean()), records=records)
    export_json(dest / "profile.json", dict(dataset=DATASET, sha256=digest(data), cpu=cpu,
                threads=threads, torch=torch.__version__, repeats=repeats, modalities=modalities,
                notes=["Randomly initialized encoders; real class-balanced training batches with actual lengths.",
                       "One warmup, disjoint measured batches, single CPU process time, endpoint frequency samples.",
                       "Ones at the server cut, propagated gradients through all stages and one AdamW update.",
                       "Full padded activations plus one int64 length per sample when the suffix uses lengths."]))


def replay_seed(mapping, costs, seed, rounds=ROUNDS):
    """All policies see the same selected clients, radio conditions and caps."""
    if not mapping or min(mapping.values()) < 0 or set(mapping) != set(costs):
        raise ValueError("missing groups or client profiles")
    mapping = canonicalize_groups(mapping)
    world = assign_physical_world(sorted(mapping), seed, load_config(), dataset=DATASET)
    scheduler = FixedBudgetGroupRoundRobinScheduler(mapping, len(set(mapping.values())), seed)
    events = []
    for index in range(1, rounds + 1):
        ids = scheduler.sample_round()
        n = dict.fromkeys(ids, BATCH)
        server_bytes = sum(BATCH * (costs[c][-1].activation_bytes + costs[c][-1].gradient_bytes) for c in ids)
        for policy in POLICIES:
            trace = neural_trace(policy, ids, costs, n, world, index, 0.)
            elapsed = trace["round_s"]
            if policy == "ours_no_d2d":
                base = elapsed
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("invalid device clock")
            if policy in ("ours_d2d", "msl_robust") and elapsed > base + 1e-9:
                raise ValueError("MSL offloading increased device barrier")
            pairs = [(p["owner_id"], p["helper_id"], p["cut"]) for p in trace["plans"]]
            lengths = sum(BATCH * (costs[c][i].activation_bytes - costs[c][i].gradient_bytes)
                          for c, _, i in pairs)
            events.append(dict(seed=seed, policy=policy, round=index, selected=" ".join(ids),
                               device_network_s=elapsed, forward_s=trace["forward_sync_s"],
                               backward_s=trace["backward_sync_s"], cut_server_bytes=server_bytes,
                               d2d_bytes=trace["d2d_bytes"], included_length_bytes=lengths,
                               pair_count=len(pairs), plans=json.dumps(pairs)))
    return events, world.digest()


def summarize(events):
    metrics = []
    for seed in sorted({e["seed"] for e in events}):
        for policy in POLICIES:
            group = [e for e in events if e["seed"] == seed and e["policy"] == policy]
            total = sum(e["device_network_s"] for e in group)
            if policy == "ours_no_d2d":
                base = total
            d2d = sum(e["d2d_bytes"] for e in group)
            server = sum(e["cut_server_bytes"] for e in group)
            metrics.append(dict(seed=seed, policy=policy, rounds=len(group), device_network_s=total,
                                reduction_vs_local_pct=100 * (1 - total / base),
                                pairs=sum(e["pair_count"] for e in group),
                                d2d_MB=d2d / 1e6, cut_server_MB=server / 1e6,
                                transfer_MB=(d2d + server) / 1e6,
                                included_length_bytes=sum(e["included_length_bytes"] for e in group)))
    summary = []
    for policy in POLICIES:
        rows = [m for m in metrics if m["policy"] == policy]
        record = dict(policy=policy, seeds=len(rows))
        for col in rows[0]:
            if col not in ("policy", "seed"):
                values = [r[col] for r in rows]
                record[col] = mean(values)
                record[col + "_sd"] = stdev(values) if len(values) > 1 else None
        summary.append(record)
    return metrics, summary


def replay(source, assignments, dest):
    profile = json.loads((dest / "profile.json").read_text())
    if (profile["dataset"] != DATASET or profile["sha256"] != digest(source / "dataset.pt")
            or profile["repeats"] < 3):
        raise ValueError("incompatible calibration")
    groups = _load_assignments(assignments, "robust")
    # Modality metadata attaches measured costs to physical clients after grouping.
    truth = read_true_modality(source / "formal_modality.csv")
    def cost_table(omit=None):
        catalog = {}
        for name, item in profile["modalities"].items():
            if len(item["records"]) != profile["repeats"]:
                raise ValueError("incomplete calibration")
            catalog[name] = combine([r for i, r in enumerate(item["records"]) if i != omit])
        return {cid: catalog[modality] for cid, (_, modality) in truth.items()}

    costs = cost_table()
    worlds, all_rows = {}, []
    for seed in SEEDS:
        rows, worlds[seed] = replay_seed(groups, costs, seed)
        all_rows.extend(rows)
    metrics, summary = summarize(all_rows)
    write_csv(dest / "rounds.csv", all_rows)
    write_csv(dest / "paired.csv", metrics)
    write_csv(dest / "summary.csv", summary)
    # Check how much one calibration batch can move the result. Keep the
    # physical world, selected clients and policy parameters fixed.
    if profile["repeats"] >= 4:
        sensitivity = []
        for omit in range(profile["repeats"]):
            costs = cost_table(omit)
            events = []
            for seed in SEEDS:
                rows, world = replay_seed(groups, costs, seed)
                if worlds[seed] != world:
                    raise ValueError("sensitivity check changed the device population")
                events.extend(rows)
            _, block = summarize(events)
            sensitivity.extend(dict(omitted_batch=omit + 1, **r) for r in block)
        write_csv(dest / "calibration_sensitivity.csv", sensitivity)
    export_json(dest / "replay.json", dict(
        dataset=DATASET, method="robust", assignments_sha256=digest(assignments),
        profile_sha256=digest(dest / "profile.json"), world_sha256=worlds,
        clients_per_group=1, groups=len(set(groups.values())), batch_size=BATCH,
        traffic_weight=DEFAULT_TRAFFIC_WEIGHT, rounds=ROUNDS, policies=POLICIES,
        scope="Client compute, local AdamW, server-cut activations and gradients and D2D links only.",
        exclusions=["startup", "server updates", "label coordination", "aggregation",
                    "model synchronization", "selection and scheduler search", "evaluation"],
        limits=["Simulated single-CPU cycle scaling and physical link model, no multi-device deployment.",
                "Per-modality mean of fixed calibration batches used throughout. Batch lengths vary in training.",
                "Lengths are int64 owner-to-helper metadata after conv/GRU only. No length gradients.",
                "D2D totals include suffix state, reverse parameter gradients, buffers and protocol headers."]))
    for row in summary:
        print(row["policy"], round(row["device_network_s"], 3), "s",
              round(row["d2d_MB"], 3), "D2D MB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--assignments", type=Path)
    parser.add_argument("--cpu", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--stage", choices=("calibrate", "replay", "all"), default="all")
    args = parser.parse_args()
    source, dest = args.root / "preparation" / DATASET, args.root / "d2d"
    if args.stage != "replay":
        calibrate(source, dest, args.cpu, args.repeats)
    if args.stage != "calibrate":
        assignments = args.assignments or source / "discovery/assignments.csv"
        replay(source, assignments, dest)


if __name__ == "__main__":
    main()
