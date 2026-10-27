#!/usr/bin/env python3
"""Development-only Random-control diagnosis under its slot-free protocol."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.data.pipeline import read_true_modality, test_payload
from msl.device import resolve_device
from msl.protocol import DATASETS, NUM_CLASSES, TRAIN_DEFAULTS
from msl.train.binding import CommonLabelBinder
from msl.train.formal_evaluation import evaluate_complete_model
from msl.train.models import Stage3Server
from msl.train.scheduling import RandomScheduler
from msl.train.split_learning import split_learning_step
from msl.train.trainer import _load_assignments, _load_clients, seed_all, stable_seed
from diagnose_initial_sync_ab import _histogram


def run(args):
    spec = DATASETS[args.dataset]
    device = resolve_device(args.device)
    dest = args.source_root / args.dataset
    clients_list = _load_clients(args.dataset, dest, "random", device, spec)
    clients = {client.client_id: client for client in clients_list}
    # ISODATA is used only to recover the frozen scalar scheduling budget B.
    budget = len(set(_load_assignments(dest / "clustering" / "assignments.csv", "isodata").values()))
    seed_all(stable_seed(args.seed, "formal", args.dataset, "random", 0))
    server = Stage3Server(NUM_CLASSES[args.dataset], spec["dropout"], fusion_mode="uniform_mean").to(device)
    optimizer = torch.optim.AdamW(server.parameters(), lr=spec["server_lr"], weight_decay=TRAIN_DEFAULTS["weight_decay"])
    scheduler = RandomScheduler(sorted(clients), budget, args.seed)
    binder = CommonLabelBinder(spec["batch_size"], args.seed)
    truth = read_true_modality(dest / "partition" / "true-modality.csv")
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    test = test_payload(payload)
    representatives = [min(client_id for client_id in clients if truth[client_id][1] == name)
                       for name in test["modality_names"]]
    report = {
        "scheme": "Random_slot_free_uniform_mean",
        "dataset": args.dataset,
        "seed": args.seed,
        "rounds": [],
        "losses": [],
        "aggregations": [],
        "anomalies": [],
        "random_audit": {"isodata_budget_only": budget, "predicted_cluster_map_used": False,
                         "reference_initialization": False, "periodic_aggregation": False,
                         "fusion": "uniform_mean_no_slots"},
    }

    def observe(label):
        metrics = evaluate_complete_model(server=server, clients_by_id=clients,
                                          representative_ids=representatives, test_payload=test,
                                          group_map=None, batch_size=spec["batch_size"], device=device)
        report["rounds"].append({"label": label, **metrics,
                                 "prediction_histogram": _histogram(server, clients, representatives,
                                                                      test, None, spec["batch_size"], device)})

    observe("round_0")
    for round_index in range(1, args.rounds + 1):
        ids = scheduler.sample_round()
        weak = binder.bind([clients[client_id] for client_id in ids])
        step = split_learning_step(server, optimizer, clients, weak, None,
                                   TRAIN_DEFAULTS["max_grad_norm"], group_ids=None)
        if step is None:
            report["anomalies"].append({"round": round_index, "kind": "skipped_batch"})
        else:
            finite = math.isfinite(step.loss) and all(math.isfinite(value) for value in step.cut_grad_norms)
            report["losses"].append({"round": round_index, "loss": step.loss,
                                     "max_cut_grad": max(step.cut_grad_norms), "finite": finite,
                                     "updated_client_ids": step.updated_client_ids})
            if not finite:
                report["anomalies"].append({"round": round_index, "kind": "nonfinite"})
        if round_index % 10 == 0:
            observe(f"round_{round_index}_after")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=tuple(DATASETS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{args.dataset}_random_seed_{args.seed}.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(run(args), indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
