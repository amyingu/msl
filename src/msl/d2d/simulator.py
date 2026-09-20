"""Trace-driven D2D simulator. Uses measured stage profiles; link from frozen config."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from msl.d2d.latency import LinkRates, StageCost, path_no_d2d
from msl.d2d.load_balancing import assign_n_k, full_modal_row_rate, n_min_for_dataset, token_coverage
from msl.d2d.policies import greedy_d2d, no_d2d_makespan
from msl.protocol import DATASETS
from msl.train.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups

STAGE_JSONL = Path("outputs/d2d/encoder-profile/stage_profiles.jsonl")
HDC_CSV = Path("outputs/d2d/encoder-profile/hdc_encoder_profiles.csv")
CONFIG = Path("configs/d2d.json")
OUT_ROOT = Path("outputs/d2d/simulation")


def load_config() -> dict:
    return json.loads(CONFIG.read_text())


def load_link(cfg: dict) -> LinkRates:
    link = cfg["link"]
    return LinkRates(
        float(link["client_server_uplink_bps"]),
        float(link["client_server_downlink_bps"]),
        float(link["d2d_bps"]),
        float(link["base_rtt_s"]),
        float(link["payload_efficiency"]),
        str(link["provenance"]),
    )


def load_stage_costs() -> dict[tuple[str, str], list[StageCost]]:
    grouped: dict[tuple[str, str], list[StageCost]] = defaultdict(list)
    with STAGE_JSONL.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            grouped[(row["dataset"], row["modality"])].append(
                StageCost(
                    int(row["stage_id"]),
                    row["stage_name"],
                    float(row["forward_cycles_per_sample"]),
                    float(row["backward_cycles_per_sample"]),
                    float(row["activation_bytes_per_sample"]),
                    float(row["gradient_bytes_per_sample"]),
                    float(row["parameter_bytes"]),
                )
            )
    return {key: sorted(vals, key=lambda item: item.stage_id) for key, vals in grouped.items()}


def load_hdc_cycles() -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    if not HDC_CSV.exists():
        return out
    with HDC_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            out[(row["dataset"], row["modality"])] = float(row["cycles_per_sample"])
    return out


def assign_cluster_tiers(client_ids: list[str], groups: dict[str, int], hz: dict[str, float]) -> dict[str, float]:
    by = defaultdict(list)
    for cid in sorted(client_ids):
        by[int(groups[cid])].append(cid)
    names = ["slow", "mid", "fast"]
    freq = {}
    for members in by.values():
        for i, cid in enumerate(members):
            freq[cid] = float(hz[names[i % 3]])
    return freq


def _groups(dest: Path) -> dict[str, int]:
    with (dest / "discovery" / "isodata" / "assignments.csv").open(newline="", encoding="utf-8") as handle:
        return canonicalize_groups({row["client_id"]: int(row["pred_cluster"]) for row in csv.DictReader(handle)})


def _truth(dest: Path) -> dict[str, tuple[int, str]]:
    with (dest / "partition" / "true-modality.csv").open(newline="", encoding="utf-8") as handle:
        return {row["client_id"]: (int(row["true_modality_id"]), row["true_modality_name"]) for row in csv.DictReader(handle)}


def simulate_dataset(dataset: str, cfg: dict, scenario: str) -> dict:
    spec = DATASETS[dataset]
    dest = Path("outputs") / dataset / spec["unit"]
    budget = int(spec["budget"])
    groups = _groups(dest)
    truth = _truth(dest)
    clients = sorted(truth)
    stage_map = load_stage_costs()
    hdc_cycles = load_hdc_cycles()
    link = load_link(cfg)
    hz = cfg["scenarios"][scenario]["hz"]
    batch = int(spec["batch_size"])
    n_min = n_min_for_dataset(dataset)
    adamw = float(cfg["adamw_state_multiplier"])
    max_pairs = int(cfg["max_d2d_pairs_per_round"])
    stats = {k: [] for k in ("no_d2d", "ours_d2d", "load_balance", "hdc")}
    extra = defaultdict(list)
    for seed in cfg["seeds"]:
        freq = assign_cluster_tiers(clients, groups, hz)
        stages_of = {cid: stage_map[(dataset, truth[cid][1])] for cid in clients}
        smash = {cid: stages_of[cid][-1].activation_bytes for cid in clients}
        grad = {cid: stages_of[cid][-1].gradient_bytes for cid in clients}
        scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, int(seed))
        for _ in range(int(cfg["rounds"])):
            selected = scheduler.sample_round()
            n_full = {cid: batch for cid in selected}
            local = no_d2d_makespan(selected, stages_of, freq, n_full, smash, grad, link)
            t_no = max(local.values())
            t_d2d, plans = greedy_d2d(
                selected, clients, groups, stages_of, freq, n_full, smash, grad, link, adamw, max_pairs
            )
            n_lb = assign_n_k(freq, selected, batch, n_min)
            t_lb = max(path_no_d2d(stages_of[c], n_lb[c], freq[c], smash[c], grad[c], link) for c in selected)
            if hdc_cycles:
                t_hdc = max(
                    n_full[c] * hdc_cycles[(dataset, truth[c][1])] / freq[c]
                    + (8 * n_full[c] * 125) / link.client_server_uplink_bps
                    + link.base_rtt_s
                    for c in selected
                )
                stats["hdc"].append(t_hdc)
            stats["no_d2d"].append(t_no)
            stats["ours_d2d"].append(t_d2d)
            stats["load_balance"].append(t_lb)
            extra["accepted"].append(1.0 if any(p.accepted for p in plans) else 0.0)
            extra["d2d_bytes"].append(sum(p.expected_d2d_bytes for p in plans if p.accepted))
            extra["token_coverage"].append(token_coverage(batch, n_lb))
            extra["full_modal_row"].append(full_modal_row_rate(batch, n_lb))
    def summarize(values: list[float]) -> dict:
        ordered = sorted(values)
        p95 = ordered[int(0.95 * (len(ordered) - 1))] if ordered else 0.0
        return {"mean": statistics.mean(values), "p95": p95, "std": statistics.pstdev(values) if len(values) > 1 else 0.0}
    report = {
        "dataset": dataset,
        "scenario": scenario,
        "config_version": cfg["config_version"],
        "link_provenance": link.provenance,
        "budget": budget,
        "policies": {name: summarize(vals) for name, vals in stats.items() if vals},
        "ours_d2d_accept_rate": statistics.mean(extra["accepted"]) if extra["accepted"] else 0.0,
        "ours_d2d_bytes_mean": statistics.mean(extra["d2d_bytes"]) if extra["d2d_bytes"] else 0.0,
        "load_balance_token_coverage": statistics.mean(extra["token_coverage"]),
        "load_balance_full_modal_row": statistics.mean(extra["full_modal_row"]),
        "energy": "excluded",
        "makespan_definition": "client_path_only; T_srv not yet profiled",
        "hdc_latency_definition": "client_forward_plus_125B_payload_only" if hdc_cycles else "hdc_profile_missing",
    }
    return report


def main() -> int:
    cfg = load_config()
    all_reports = []
    for scenario in cfg["scenarios"]:
        out = OUT_ROOT / scenario
        out.mkdir(parents=True, exist_ok=True)
        reports = [simulate_dataset(dataset, cfg, scenario) for dataset in DATASETS]
        payload = {"reports": reports, "config_version": cfg["config_version"], "scenario": scenario}
        (out / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
        all_reports.append(payload)
        print(scenario, flush=True)
    (OUT_ROOT / "summary.json").write_text(json.dumps({"config_version": cfg["config_version"], "scenarios": all_reports}, indent=2) + "\n")
    print(json.dumps({"config_version": cfg["config_version"], "n_scenarios": len(all_reports)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
