"""Analytic D2D latency simulation on frozen ISODATA schedules. Compute only."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from msl.d2d.policies import policy_hdc, policy_load_balance, policy_no_d2d, policy_ours_d2d
from msl.d2d.world import (
    HDC_PROFILE_CSV,
    PROFILE_CSV,
    LayerCost,
    assign_capabilities,
    load_layer_costs,
)
from msl.protocol import DATASETS, ROUNDS, SEEDS, budgets_for
from msl.train.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups

POLICIES = ("no_d2d", "ours_d2d", "load_balance", "hdc")


def _load_groups(dest: Path) -> dict[str, int]:
    path = dest / "discovery" / "isodata" / "assignments.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["client_id"]: int(row["pred_cluster"]) for row in csv.DictReader(handle)}


def _load_truth(dest: Path) -> dict[str, tuple[int, str]]:
    path = dest / "partition" / "true-modality.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["client_id"]: (int(row["true_modality_id"]), row["true_modality_name"]) for row in csv.DictReader(handle)}


def _layers_for_clients(
    dataset: str,
    truth: dict[str, tuple[int, str]],
    costs: dict[tuple[str, str], list[LayerCost]],
) -> dict[str, list[LayerCost]]:
    out = {}
    for cid, (_, name) in truth.items():
        key = (dataset, name)
        if key not in costs:
            raise KeyError(f"missing profile for {key}")
        out[cid] = costs[key]
    return out


def _hdc_layers(
    dataset: str,
    truth: dict[str, tuple[int, str]],
    hdc_costs: dict[tuple[str, str], list[LayerCost]],
) -> dict[str, list[LayerCost]]:
    if not hdc_costs:
        raise FileNotFoundError(HDC_PROFILE_CSV)
    return _layers_for_clients(dataset, truth, hdc_costs)


def simulate_dataset(dataset: str, output_root: Path, profile_csv: Path = PROFILE_CSV, hdc_csv: Path = HDC_PROFILE_CSV) -> dict:
    spec = DATASETS[dataset]
    dest = output_root / dataset / spec["unit"]
    budget = int(spec["budget"])
    if budget not in budgets_for(dataset):
        raise ValueError("main D2D table uses B=Q")
    groups = canonicalize_groups(_load_groups(dest))
    truth = _load_truth(dest)
    client_ids = sorted(truth)
    costs = load_layer_costs(profile_csv)
    hdc_costs = load_layer_costs(hdc_csv) if hdc_csv.exists() else {}
    neural_layers = _layers_for_clients(dataset, truth, costs)
    hdc_layers = _hdc_layers(dataset, truth, hdc_costs) if hdc_costs else None
    by_policy = {name: [] for name in POLICIES}
    help_rate = []
    for seed in SEEDS:
        freq = assign_capabilities(client_ids, seed)
        scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
        for _ in range(ROUNDS):
            scheduled = scheduler.sample_round()
            by_policy["no_d2d"].append(policy_no_d2d(scheduled, freq, neural_layers, dataset).makespan_s)
            ours = policy_ours_d2d(scheduled, freq, neural_layers, groups, client_ids, dataset)
            by_policy["ours_d2d"].append(ours.makespan_s)
            help_rate.append(1.0 if ours.helper_of else 0.0)
            by_policy["load_balance"].append(policy_load_balance(scheduled, freq, neural_layers, dataset).makespan_s)
            if hdc_layers is not None:
                by_policy["hdc"].append(policy_hdc(scheduled, freq, hdc_layers, dataset).makespan_s)
    summary = {
        "dataset": dataset,
        "budget": budget,
        "rounds": ROUNDS,
        "seeds": list(SEEDS),
        "metric": "synchronous_compute_makespan_seconds",
        "energy_considered": False,
        "communication_in_objective": False,
        "help_rate_ours": statistics.mean(help_rate),
        "makespan_mean": {name: statistics.mean(values) for name, values in by_policy.items() if values},
        "makespan_std": {name: statistics.pstdev(values) for name, values in by_policy.items() if values},
    }
    if hdc_layers is None:
        summary["hdc_skipped"] = "missing hdc profile csv"
    return summary


def simulate_all(output_root: Path = Path("outputs"), dest: Path = Path("outputs/d2d/runs/latency")) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    reports = []
    for dataset in DATASETS:
        report = simulate_dataset(dataset, output_root)
        reports.append(report)
        (dest / f"{dataset}.json").write_text(json.dumps(report, indent=2) + "\n")
    merged = {"reports": reports}
    (dest / "summary.json").write_text(json.dumps(merged, indent=2) + "\n")
    return merged


def main() -> int:
    simulate_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
