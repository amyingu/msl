"""Load-balancing neural baseline: same schedule and Stage3Server, capability-proportional n_k."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch

from msl.baselines.load_balance.binding import apply_prefix_workload
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world
from msl.baselines.load_balance.binding import InterleavedCommonLabelBinder
from msl.baselines.load_balance.step import ragged_split_learning_step
from msl.baselines.load_balance.allocation import assign_n_k, n_min_for_dataset, token_coverage
from msl.datasets.pipeline import read_true_modality, test_payload
from msl.device import resolve_device
from msl.protocol import DATASETS, EVAL_EVERY, FUSION_PROTOCOL, NUM_CLASSES, ROUNDS, TRAIN_DEFAULTS
from msl.evaluation.model import evaluate_complete_model
from msl.evaluation.csv import existing_complete, write_formal_csv_atomic
from msl.split_learning.aggregation import aggregate_predicted_clusters, initialize_reference_encoders
from msl.models.server import Stage3Server
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups
from msl.split_learning.common import (
    DYNAMIC_SERVER_INIT_TAG,
    clustered_server_seed,
    _load_clients,
    evaluation_panels,
    scheduling_plan,
    seed_all,
    stable_seed,
)

def train_lb(
    dataset: str,
    seed: int,
    source_root: Path,
    run_root: Path,
    device: str = "auto",
    multiplier: int = 1,
    results_root: Path | None = None,
    rounds: int = ROUNDS,
    eval_every: int = EVAL_EVERY,
) -> dict:
    spec = DATASETS[dataset]
    dest = Path(source_root) / dataset
    multiplier = int(multiplier)
    cfg = load_config()
    device_t = resolve_device(device)
    clients_list = _load_clients(dataset, dest, "isodata", device_t, spec)
    clients = {c.client_id: c for c in clients_list}
    truth = read_true_modality(dest / "partition" / "true-modality.csv")
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    groups = canonicalize_groups({c.client_id: int(c.pred_cluster) for c in clients_list})
    q_hat, budget = scheduling_plan("isodata", multiplier, groups)
    formal_csv = None if results_root is None else Path(results_root) / dataset / "load_balance" / f"seed_{seed}.csv"
    out = Path(run_root) / dataset / f"M{multiplier}" / f"seed_{seed}" / "load_balance.json"
    if formal_csv is not None and formal_csv.exists():
        if existing_complete(formal_csv, int(rounds), int(eval_every)):
            return {"csv": str(formal_csv), "completed": True}
        raise ValueError(f"incomplete or invalid result exists: {formal_csv}")
    if formal_csv is None and out.exists():
        raise FileExistsError(out)
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
    fusion_groups = groups
    names = list(test_payload(payload)["modality_names"])
    representatives = [min(cid for cid in clients if truth[cid][1] == name) for name in names]
    # HAR M=64, IEMOCAP M=32 from protocol spec; labels interleaved only in this binder.
    binder = InterleavedCommonLabelBinder(spec["batch_size"], seed)
    freq = assign_physical_world(
        sorted(clients), seed, cfg, dataset=dataset
    ).frequency_hz
    n_min = n_min_for_dataset(dataset)
    # Clustered policies with equivalent canonical groups share this server and
    # Dropout RNG rule. LB changes only its n_k workload allocation.
    seed_all(clustered_server_seed(seed, dataset, q_hat))
    server = Stage3Server(NUM_CLASSES[dataset], spec["dropout"], num_slots=q_hat).to(device_t)
    optimizer = torch.optim.AdamW(server.parameters(), lr=spec["server_lr"], weight_decay=TRAIN_DEFAULTS["weight_decay"])
    initialization_audit = initialize_reference_encoders(clients, groups)
    test = test_payload(payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    steps, curves = [], []
    training_seconds, updates = 0.0, 0
    coverages = []

    def evaluate(round_index: int) -> None:
        metrics = [evaluate_complete_model(server=server, clients_by_id=clients,
                  representative_ids=representatives, test_payload=test, group_map=groups,
                  batch_size=spec["batch_size"], device=device_t)]
        row = {
            "round": round_index,
            "updates": updates,
            "training_seconds": training_seconds,
            "accuracy": metrics[0]["accuracy"], "macro_f1": metrics[0]["macro_f1"], "weighted_f1": metrics[0]["weighted_f1"],
        }
        curves.append(row)
        print(
            f"lb {dataset} M{multiplier} B{budget} isodata seed={seed} "
            f"round={round_index}: acc={row['accuracy']:.4f}",
            flush=True,
        )

    evaluate(0)
    true_q = len({v[0] for v in truth.values()})
    batch = int(spec["batch_size"])
    aggregation_audit = []
    for round_index in range(1, int(rounds) + 1):
        if device_t.type == "cuda":
            torch.cuda.synchronize(device_t)
        started = time.perf_counter()
        ids = scheduler.sample_round()
        n_of = assign_n_k(freq, ids, batch, n_min)
        weak = binder.bind([clients[c] for c in ids])
        weak = apply_prefix_workload(weak, n_of)
        gids = torch.tensor([fusion_groups[c] for c in ids], device=device_t)
        step = ragged_split_learning_step(server, optimizer, clients, weak, TRAIN_DEFAULTS["max_grad_norm"], group_ids=gids)
        if device_t.type == "cuda":
            torch.cuda.synchronize(device_t)
        training_seconds += time.perf_counter() - started
        updates += int(step is not None)
        coverages.append(token_coverage(batch, n_of))
        covered = len({truth[c][0] for c in ids})
        steps.append(
            {
                "round": round_index,
                "full_modality_coverage": int(covered == true_q),
                "updates": int(step is not None),
                "n_k": n_of,
                "token_coverage": coverages[-1],
                "loss": None if step is None else float(step.loss),
            }
        )
        if round_index % int(eval_every) == 0:
            aggregation_audit.append({"round": round_index, **aggregate_predicted_clusters(clients, groups)})
            evaluate(round_index)
    final = {
        **curves[-1],
        "condition": "isodata",
        "dataset": dataset,
        "seed": seed,
        "budget": budget,
        "multiplier": multiplier,
        "q_hat": q_hat,
        "protocol": "load_balance_interleaved_dynamic_slots_v2",
        "fusion_protocol": FUSION_PROTOCOL,
        "fusion_slots": q_hat,
        "slot_source": "discovered_groups",
        "evaluation_panel_source": "discovered_groups",
        "evaluation_panels": 1,
        "evaluation_client_coverage": len(representatives) / len(clients),
        "batch_size": batch,
        "n_min": n_min,
        "mean_token_coverage": statistics.mean(coverages) if coverages else 0.0,
        "full_modality_coverage_rate": statistics.mean(r["full_modality_coverage"] for r in steps),
        "completed": True,
    }
    if formal_csv is not None:
        write_formal_csv_atomic(
            formal_csv,
            [{key: row[key] for key in ("round", "accuracy", "macro_f1", "weighted_f1")} for row in curves],
            int(rounds),
            int(eval_every),
        )
        formal_csv.with_suffix(".initialization.json").write_text(json.dumps(initialization_audit, indent=2) + "\n", encoding="utf-8")
        formal_csv.with_suffix(".aggregation.json").write_text(json.dumps(aggregation_audit, indent=2) + "\n", encoding="utf-8")
        formal_csv.with_suffix(".audit.json").write_text(json.dumps({"rounds": steps, "initialization": initialization_audit, "aggregation": aggregation_audit}, indent=2) + "\n", encoding="utf-8")
        final["csv"] = str(formal_csv)
    else:
        out.write_text(
            json.dumps({"final": final, "convergence": curves, "rounds": steps}, indent=2) + "\n",
            encoding="utf-8",
        )
    return final
