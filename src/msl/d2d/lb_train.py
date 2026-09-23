"""Load-balancing neural baseline: same schedule and Stage3Server, capability-proportional n_k."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch

from msl.d2d.binding_mask import apply_prefix_workload
from msl.d2d.config import load_config
from msl.d2d.frozen_world import assign_stratified_world
from msl.d2d.lb_bind import InterleavedCommonLabelBinder
from msl.d2d.lb_step import ragged_split_learning_step
from msl.d2d.load_balancing import assign_n_k, n_min_for_dataset, token_coverage
from msl.data.pipeline import read_true_modality, test_payload
from msl.device import resolve_device
from msl.protocol import DATASETS, EVAL_EVERY, NUM_CLASSES, ROUNDS, TRAIN_DEFAULTS, budgets_for
from msl.train.evaluation import evaluate_panel
from msl.train.models import Stage3Server
from msl.train.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups
from msl.train.trainer import SERVER_INIT_TAG, _common_panels, _load_clients, seed_all, stable_seed

RUN_DIRNAME = "load_balance_stratified"


def train_lb(
    dataset: str,
    seed: int,
    source_root: Path,
    run_root: Path,
    device: str = "auto",
    budget: int | None = None,
) -> dict:
    spec = DATASETS[dataset]
    dest = Path(source_root) / dataset / spec["unit"]
    budget = int(spec["budget"] if budget is None else budget)
    if budget not in budgets_for(dataset):
        raise ValueError(f"budget={budget} is not in {budgets_for(dataset)} for {dataset}")
    out = Path(run_root) / dataset / spec["unit"] / RUN_DIRNAME / f"B{budget}" / f"seed_{seed}" / "isodata"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    cfg = load_config()
    device_t = resolve_device(device)
    clients_list = _load_clients(dataset, dest, "isodata", device_t, spec)
    clients = {c.client_id: c for c in clients_list}
    truth = read_true_modality(dest / "partition" / "true-modality.csv")
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    groups = canonicalize_groups({c.client_id: int(c.pred_cluster) for c in clients_list})
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
    fusion_groups = groups
    panels = _common_panels(truth, budget)
    # HAR M=64, IEMOCAP M=32 from protocol spec; labels interleaved only in this binder.
    binder = InterleavedCommonLabelBinder(spec["batch_size"], seed)
    freq, _, _ = assign_stratified_world(
        sorted(clients),
        groups,
        seed,
        float(cfg["f_hz"]["low"]),
        float(cfg["f_hz"]["high"]),
        float(cfg["r_cs_bps"]["low"]),
        float(cfg["r_cs_bps"]["high"]),
        float(cfg["r_d2d_bps"]["low"]),
        float(cfg["r_d2d_bps"]["high"]),
        dataset=dataset,
    )
    n_min = n_min_for_dataset(dataset)
    # Pair LB with Ours at round 0: same pretrained clients, server architecture,
    # dataset, budget, and training seed must imply the same server weights.
    seed_all(stable_seed(seed, "server", dataset, spec["unit"], SERVER_INIT_TAG, budget))
    server = Stage3Server(NUM_CLASSES[dataset], spec["dropout"]).to(device_t)
    optimizer = torch.optim.AdamW(server.parameters(), lr=spec["server_lr"], weight_decay=TRAIN_DEFAULTS["weight_decay"])
    test = test_payload(payload)
    out.mkdir(parents=True)
    steps, curves = [], []
    training_seconds, updates = 0.0, 0
    coverages = []

    def evaluate(round_index: int) -> None:
        metrics = [
            evaluate_panel(
                server=server,
                clients_by_id=clients,
                panel_client_ids=panel,
                true_modality=truth,
                fusion_name="ours",
                fusion_groups=fusion_groups,
                test_payload=test,
                batch_size=spec["batch_size"],
                device=device_t,
            )
            for panel in panels
        ]
        row = {
            "round": round_index,
            "updates": updates,
            "training_seconds": training_seconds,
            "accuracy": statistics.mean(m["accuracy"] for m in metrics),
            "macro_f1": statistics.mean(m["macro_f1"] for m in metrics),
            "weighted_f1": statistics.mean(m["weighted_f1"] for m in metrics),
        }
        curves.append(row)
        print(
            f"lb {dataset} B{budget} isodata seed={seed} round={round_index}: acc={row['accuracy']:.4f}",
            flush=True,
        )

    evaluate(0)
    true_q = len({v[0] for v in truth.values()})
    batch = int(spec["batch_size"])
    for round_index in range(1, ROUNDS + 1):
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
            }
        )
        if round_index % EVAL_EVERY == 0 or round_index == ROUNDS:
            evaluate(round_index)
    final = {
        **curves[-1],
        "condition": "isodata",
        "dataset": dataset,
        "seed": seed,
        "budget": budget,
        "protocol": "load_balance_interleaved_v1",
        "batch_size": batch,
        "n_min": n_min,
        "mean_token_coverage": statistics.mean(coverages) if coverages else 0.0,
        "full_modality_coverage_rate": statistics.mean(r["full_modality_coverage"] for r in steps),
        "completed": True,
    }
    (out / "metrics_final.json").write_text(json.dumps(final, indent=2) + "\n")
    (out / "convergence.json").write_text(json.dumps(curves, indent=2) + "\n")
    (out / "rounds.json").write_text(json.dumps(steps, indent=2) + "\n")
    torch.save({"server": server.state_dict(), "protocol": final["protocol"], "budget": budget}, out / "checkpoint_final.pt")
    return final
