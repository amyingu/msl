"""Replay a locked adaptive policy in a full single-GPU IEMOCAP training run."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from experiment.iemocap_adaptive import (BATCH, CONTROL, CYCLE, PERIOD, ROOT, ROUNDS, STEPS,
                                          SYSTEM, inputs, transitions)
from experiment.iemocap_adaptive_lengths import replay, training_rows
from experiment.iemocap_system_train import BASE, CHECKPOINTS, ENCODER
from experiment.submission.common import digest, export_json, read_csv
from msl.d2d.adaptive import TrafficBudget, packed_stages, propose
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world
from msl.evaluation.csv import validate_formal_csv
from msl.evaluation.history import validate_head_history
from msl.split_learning.runner import train_formal

FOLD, SPLIT, SEED = 1, "outer", 303
REL = Path(f"fold_{FOLD}") / SPLIT
REFERENCE = SYSTEM / REL / "training/M1/iemocap" / CYCLE / f"seed_{SEED}.csv"
SUMMARY = ROOT / "gpu_audit.json"


def schedule():
    locked = json.loads((SYSTEM / "curve_audit.json").read_text())["outer_hashes"]
    if digest(REFERENCE.with_suffix(".heads.pt")) != locked[f"{FOLD}/{CYCLE}/{SEED}"]:
        raise ValueError("reference logits changed")
    cpu, costs, hashes, groups, orders, lengths, codecs = inputs(ROOT)
    order = orders[SEED]
    world = assign_physical_world(sorted(groups), SEED, load_config(), dataset="iemocap")
    if world.digest() != hashes[str(SEED)]:
        raise ValueError("device configuration changed")
    stages = {c: costs[m] for c, m in groups.items()}
    routes = transitions(order, groups, world, stages, cpu)
    log = json.loads(REFERENCE.with_suffix(".json").read_text())
    manifest = ENCODER / "inputs.json"
    if digest(manifest) != json.loads((SYSTEM / "protocol.json").read_text())["inputs"]:
        raise ValueError("reference partition manifest changed")
    real = replay(log, SEED, *training_rows(BASE / REL, json.loads(manifest.read_text())))
    rows = [r for r in read_csv(ROOT / "tables/decisions.csv") if
            (int(r["world"]), int(r["speed"]), int(r["fold"]), r["split"], int(r["seed"]))
            == (SEED, 1, FOLD, SPLIT, SEED)]
    if [int(r["round"]) for r in rows] != list(range(1, ROUNDS + 1)):
        raise ValueError("missing or reordered decisions")
    budget = TrafficBudget(PERIOD)
    plans, sizes = {}, {}
    for r, (row, ids, route, batch) in enumerate(zip(rows, order, routes, real, strict=True), 1):
        frames = lengths[FOLD, SPLIT, SEED, r]
        if batch != dict(round=r, **frames) or tuple(log["rounds"][r - 1]["selected"]) != ids:
            raise ValueError(f"unexpected batch at round {r}")
        packed = {c: packed_stages(stages[c], BATCH, frames[groups[c]], STEPS[groups[c]]) for c in ids}
        _, job = propose(ids, packed, dict.fromkeys(ids, BATCH), world, r, codecs)
        poll, accepted = budget.admit(route.credit, job)
        check = dict(saved_bytes=route.credit, handoff_bytes=route.handoff, balance=budget.balance,
                     proposed_bytes=job.wire_bytes if poll and job else 0, control_bytes=CONTROL if poll else 0,
                     offload_bytes=job.wire_bytes if accepted else 0, accepted=int(accepted),
                     modality=groups[job.owner] if accepted else "", cut=job.cut if accepted else "")
        if any(row[k] != str(v) for k, v in check.items()):
            raise ValueError(f"offload decision mismatch at round {r}")
        if accepted:
            plans[r], sizes[r] = job.execution_plan(), job.wire_bytes
    return plans, sizes


def audit(output, plans, sizes, device):
    actual, original = [json.loads(path.with_suffix(".json").read_text()) for path in (output, REFERENCE)]
    if len(actual["rounds"]) != ROUNDS or actual["sample_draws"] != original["sample_draws"]:
        raise ValueError("training budget mismatch")
    volume = 0
    for r, (run, old) in enumerate(zip(actual["rounds"], original["rounds"], strict=True), 1):
        if any(run[k] != v for k, v in old.items() if k != "server_compute_s"):
            raise ValueError(f"training event mismatch at round {r}")
        expect = None
        if r in plans:
            p = plans[r]
            expect = dict(owner_id=p.owner_id, helper_id=p.helper_id, cut=p.cut, wire_bytes=sizes[r])
        if run.get("offload") != expect:
            raise ValueError(f"executed plan or bytes disagree at round {r}")
        volume += run.get("offload", {}).get("wire_bytes", 0)
    for path in (output, REFERENCE):
        validate_head_history(path, CYCLE, SEED, ROUNDS, CHECKPOINTS[1])
    a, b = [torch.load(path.with_suffix(".heads.pt"), map_location="cpu", weights_only=True)
            for path in (output, REFERENCE)]
    if (not torch.equal(a["labels"], b["labels"]) or not torch.equal(a["slot_ids"], b["slot_ids"])
            or a["modality_names"] != b["modality_names"]):
        raise ValueError("target labels or slot order changed")
    left, right = [validate_formal_csv(path) for path in (output, REFERENCE)]
    exact = sum(torch.equal(a["history"][r], b["history"][r]) for r in CHECKPOINTS)
    delta = max(float((a["history"][r] - b["history"][r]).abs().max()) for r in CHECKPOINTS)
    summary = dict(dataset="iemocap", method=CYCLE, fold=FOLD, split=SPLIT, seed=SEED, world=SEED,
                   device=device, rounds=ROUNDS, offloaded_rounds=len(plans),
                   matched_events=ROUNDS, offload_bytes=volume, checkpoints=len(CHECKPOINTS),
                   exact_logit_checkpoints=exact, max_abs_logit_error=delta,
                   matching_metric_rows=sum(x == y for x, y in zip(left, right, strict=True)),
                   csv_identical=digest(output) == digest(REFERENCE))
    export_json(SUMMARY, summary)
    print(json.dumps(summary, indent=2))
    if exact != len(CHECKPOINTS) or left != right:
        raise ValueError("GPU numerical equivalence check failed")


def run():
    plans, sizes = schedule()
    print(f"Verified {ROUNDS} decisions including {len(plans)} offloads ({sum(sizes.values())} bytes)", flush=True)
    folder = ROOT / "gpu" / REL / "training/M1"
    # Rechecking a finished run does not require access to the original GPU.
    cached = folder / "iemocap" / CYCLE / f"seed_{SEED}.d2d.csv"
    device = (json.loads(SUMMARY.read_text())["device"] if cached.exists() and SUMMARY.exists()
              else torch.cuda.get_device_name())
    output = train_formal("iemocap", CYCLE, SEED, BASE / REL / "preparation",
                          folder, device="cuda", capture_history=True, offload_plans=plans)
    audit(output, plans, sizes, device)


if __name__ == "__main__":
    run()
