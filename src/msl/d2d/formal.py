"""Formal four-policy D2D trace simulation and time-to-target reporting."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from msl.d2d.config import load_config
from msl.d2d.frozen_world import assign_stratified_world
from msl.d2d.load_balancing import assign_n_k, n_min_for_dataset
from msl.d2d.costs import StageCost
from msl.hdc.config import RUN_DIRNAME as HDC_RUN_DIRNAME
from msl.hdc.config import HD_DIM
from msl.protocol import DATASETS, EVAL_EVERY, ROUNDS, SEEDS, budgets_for
from msl.train.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups

SOURCE_ROOT = Path("local/runs/scheduling")
RUN_ROOT = Path("local/runs/d2d")
STAGE_PROFILE = RUN_ROOT / "profiles/stage_profiles_formal.json"
SERVER_PROFILE = RUN_ROOT / "profiles/server_profiles_formal.json"
HDC_PROFILE = RUN_ROOT / "profiles/hdc_encoder_profiles.csv"
FORMAL_ROOT = RUN_ROOT / "traces"
POLICIES = ("ours_no_d2d", "load_balance", "hdc", "ours_d2d")
TARGET_LEVELS = (0.60, 0.75, 0.90)
POLICY_LABELS = {
    "ours_no_d2d": "Ours-no-D2D",
    "load_balance": "LB",
    "hdc": "HDC",
    "ours_d2d": "Ours-D2D",
}


def _mean_sample_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def transfer_seconds(nbytes: float, rate_bps: float) -> float:
    if float(nbytes) < 0 or float(rate_bps) <= 0:
        raise ValueError("bytes must be non-negative and rate must be positive")
    return 8.0 * float(nbytes) / float(rate_bps)


def compute_seconds(cycles_per_sample: float, n_samples: int, frequency_hz: float) -> float:
    if float(cycles_per_sample) < 0 or int(n_samples) < 0 or float(frequency_hz) <= 0:
        raise ValueError("invalid compute-clock input")
    return float(cycles_per_sample) * int(n_samples) / float(frequency_hz)


def _read_csv_map(path: Path, value_key: str) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {str(row["client_id"]): int(row[value_key]) for row in csv.DictReader(handle)}


def _read_truth(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {str(row["client_id"]): str(row["true_modality_name"]) for row in csv.DictReader(handle)}


def load_stage_profiles(path: Path = STAGE_PROFILE) -> dict[tuple[str, str], list[StageCost]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    grouped: dict[tuple[str, str], list[StageCost]] = {}
    seen: set[tuple[str, str, int]] = set()
    for row in payload["rows"]:
        unique = (str(row["dataset"]), str(row["modality"]), int(row["stage_id"]))
        if unique in seen:
            raise ValueError(f"duplicate formal stage profile {unique}")
        seen.add(unique)
        key = unique[:2]
        grouped.setdefault(key, []).append(
            StageCost(
                stage_id=unique[2],
                name=str(row["stage_name"]),
                forward_cycles=float(row["forward_cycles_per_sample"]),
                backward_cycles=float(row["backward_cycles_per_sample"]),
                activation_bytes=float(row["activation_bytes_per_sample"]),
                gradient_bytes=float(row["gradient_bytes_per_sample"]),
                parameter_bytes=float(row["parameter_bytes"]),
            )
        )
    for key, stages in grouped.items():
        stages.sort(key=lambda stage: stage.stage_id)
        if [stage.stage_id for stage in stages] != list(range(len(stages))):
            raise ValueError(f"non-contiguous stages for {key}")
    return grouped


def load_hdc_profiles(path: Path = HDC_PROFILE) -> dict[tuple[str, str], tuple[float, float]]:
    out = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (str(row["dataset"]), str(row["modality"]))
            if key in out:
                raise ValueError(f"duplicate HDC profile {key}")
            out[key] = (float(row["cycles_per_sample"]), float(row["output_bytes_per_sample"]))
    return out


def _profile_digest(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class ForwardBar:
    client_id: str
    compute_seconds: float
    communication_seconds: float
    arrival_seconds: float
    n_samples: int
    helper_id: str | None = None
    cut: int | None = None


@dataclass(frozen=True)
class AssistPlan:
    owner_id: str
    helper_id: str
    cut: int
    owner_arrival_before_s: float
    owner_arrival_after_s: float
    forward_sync_before_s: float
    forward_sync_after_s: float
    activation_bytes: float


def _local_bar(
    client_id: str,
    stages: list[StageCost],
    n_samples: int,
    frequency_hz: float,
    cs_bps: float,
) -> ForwardBar:
    compute = compute_seconds(sum(stage.forward_cycles for stage in stages), n_samples, frequency_hz)
    communication = transfer_seconds(n_samples * stages[-1].activation_bytes, cs_bps)
    return ForwardBar(client_id, compute, communication, compute + communication, n_samples)


def plan_scheduled_help(
    selected: list[str],
    stages_of: dict[str, list[StageCost]],
    freq: dict[str, float],
    r_cs: dict[str, float],
    r_d2d: dict[tuple[str, str], float],
    n_of: dict[str, int],
) -> tuple[float, dict[str, ForwardBar], list[AssistPlan]]:
    """Greedily reduce forward-sync with already-scheduled cross-modality helpers."""
    bars = {
        client_id: _local_bar(client_id, stages_of[client_id], n_of[client_id], freq[client_id], r_cs[client_id])
        for client_id in selected
    }
    own_arrival = {client_id: bar.arrival_seconds for client_id, bar in bars.items()}
    current = dict(own_arrival)
    available = set(selected)
    plans: list[AssistPlan] = []
    while len(available) >= 2:
        before = max(current.values())
        best: tuple[float, str, str, int, float, float, float, float] | None = None
        for owner in sorted(available):
            stages = stages_of[owner]
            for helper in sorted(available - {owner}):
                if own_arrival[helper] >= own_arrival[owner] - 1e-15:
                    continue
                for cut in range(len(stages) - 1):
                    prefix = compute_seconds(
                        sum(stage.forward_cycles for stage in stages[: cut + 1]), n_of[owner], freq[owner]
                    )
                    activation_bytes = n_of[owner] * stages[cut].activation_bytes
                    activation_time = transfer_seconds(activation_bytes, r_d2d[(owner, helper)])
                    suffix = compute_seconds(
                        sum(stage.forward_cycles for stage in stages[cut + 1 :]), n_of[owner], freq[helper]
                    )
                    upload = transfer_seconds(n_of[owner] * stages[-1].activation_bytes, r_cs[helper])
                    arrival = max(own_arrival[helper], prefix + activation_time) + suffix + upload
                    candidate_arrivals = dict(current)
                    candidate_arrivals[owner] = arrival
                    after = max(candidate_arrivals.values())
                    if after >= before - 1e-15:
                        continue
                    key = (after, owner, helper, cut, arrival, prefix + suffix, activation_time + upload, activation_bytes)
                    if best is None or key[:4] < best[:4]:
                        best = key
        if best is None:
            break
        after, owner, helper, cut, arrival, compute, communication, activation_bytes = best
        plans.append(
            AssistPlan(owner, helper, cut, current[owner], arrival, before, after, activation_bytes)
        )
        current[owner] = arrival
        bars[owner] = ForwardBar(
            owner,
            compute,
            communication,
            arrival,
            n_of[owner],
            helper_id=helper,
            cut=cut,
        )
        available.remove(owner)
        available.remove(helper)
    return max(current.values()), bars, plans


def _normal_backward(
    client_id: str,
    stages: list[StageCost],
    n_samples: int,
    freq: dict[str, float],
    r_cs: dict[str, float],
) -> float:
    down = transfer_seconds(n_samples * stages[-1].gradient_bytes, r_cs[client_id])
    compute = compute_seconds(sum(stage.backward_cycles for stage in stages), n_samples, freq[client_id])
    return down + compute


def _assisted_backward(
    plan: AssistPlan,
    stages: list[StageCost],
    n_samples: int,
    freq: dict[str, float],
    r_cs: dict[str, float],
    r_d2d: dict[tuple[str, str], float],
    helper_stages: list[StageCost],
    helper_samples: int,
) -> tuple[float, float]:
    owner, helper, cut = plan.owner_id, plan.helper_id, plan.cut
    down_owner = transfer_seconds(n_samples * stages[-1].gradient_bytes, r_cs[helper])
    down_helper = transfer_seconds(helper_samples * helper_stages[-1].gradient_bytes, r_cs[helper])
    suffix_bwd = compute_seconds(
        sum(stage.backward_cycles for stage in stages[cut + 1 :]), n_samples, freq[helper]
    )
    prefix_bwd = compute_seconds(
        sum(stage.backward_cycles for stage in stages[: cut + 1]), n_samples, freq[owner]
    )
    helper_bwd = compute_seconds(
        sum(stage.backward_cycles for stage in helper_stages), helper_samples, freq[helper]
    )
    cut_gradient_bytes = n_samples * stages[cut].gradient_bytes
    cut_transfer = transfer_seconds(cut_gradient_bytes, r_d2d[(helper, owner)])
    suffix_gradient_bytes = sum(stage.parameter_bytes for stage in stages[cut + 1 :])
    suffix_gradient_transfer = transfer_seconds(suffix_gradient_bytes, r_d2d[(helper, owner)])

    suffix_done = down_owner + suffix_bwd
    owner_prefix_done = suffix_done + cut_transfer + prefix_bwd
    helper_own_done = suffix_done + cut_transfer + suffix_gradient_transfer + down_helper + helper_bwd
    owner_first = max(owner_prefix_done, helper_own_done)

    suffix_done_after_own = down_helper + helper_bwd + down_owner + suffix_bwd
    owner_prefix_done_after_own = suffix_done_after_own + cut_transfer + prefix_bwd
    gradient_done_after_own = suffix_done_after_own + cut_transfer + suffix_gradient_transfer
    self_first = max(owner_prefix_done_after_own, gradient_done_after_own)
    d2d_bytes = cut_gradient_bytes + suffix_gradient_bytes
    return min(owner_first, self_first), d2d_bytes


def _round_trace(
    dataset: str,
    seed: int,
    round_index: int,
    selected: list[str],
    stages_of: dict[str, list[StageCost]],
    hdc_of: dict[str, tuple[float, float]],
    freq: dict[str, float],
    r_cs: dict[str, float],
    r_d2d: dict[tuple[str, str], float],
    server_profile: dict,
) -> dict[str, dict]:
    batch = int(DATASETS[dataset]["batch_size"])
    full_n = {client_id: batch for client_id in selected}
    lb_n = assign_n_k(freq, selected, batch, n_min_for_dataset(dataset))
    results = {}

    for policy, n_of in (("ours_no_d2d", full_n), ("load_balance", lb_n)):
        bars = {
            client_id: _local_bar(client_id, stages_of[client_id], n_of[client_id], freq[client_id], r_cs[client_id])
            for client_id in selected
        }
        fwd_sync = max(bar.arrival_seconds for bar in bars.values())
        bwd_sync = max(
            _normal_backward(client_id, stages_of[client_id], n_of[client_id], freq, r_cs)
            for client_id in selected
        )
        server_s = float(server_profile[dataset][f"B{len(selected)}"]["neural"]["mean_seconds"])
        results[policy] = {
            "dataset": dataset,
            "seed": seed,
            "round": round_index,
            "policy": policy,
            "selected": list(selected),
            "n_k": n_of,
            "forward_bars": {client_id: asdict(bar) for client_id, bar in bars.items()},
            "plans": [],
            "forward_sync_s": fwd_sync,
            "server_s": server_s,
            "backward_sync_s": bwd_sync,
            "round_s": fwd_sync + server_s + bwd_sync,
            "d2d_bytes": 0.0,
        }

    hdc_bars = {}
    for client_id in selected:
        _, payload_bytes = hdc_of[client_id]
        # The static, deterministic HDC representation is materialized once
        # before training. Per-round latency includes only packed-payload
        # upload and server computation, not repeated offline encoding.
        compute = 0.0
        communication = transfer_seconds(batch * payload_bytes, r_cs[client_id])
        hdc_bars[client_id] = ForwardBar(client_id, compute, communication, compute + communication, batch)
    hdc_fwd = max(bar.arrival_seconds for bar in hdc_bars.values())
    total_hdc_channels = int(round(sum(hdc_of[client_id][1] for client_id in selected) / (HD_DIM // 8)))
    hdc_key = f"B{len(selected)}_C{total_hdc_channels}"
    hdc_server = float(server_profile[dataset][f"B{len(selected)}"]["hdc"][hdc_key]["mean_seconds"])
    results["hdc"] = {
        "dataset": dataset,
        "seed": seed,
        "round": round_index,
        "policy": "hdc",
        "preencoded": True,
        "selected": list(selected),
        "n_k": full_n,
        "forward_bars": {client_id: asdict(bar) for client_id, bar in hdc_bars.items()},
        "plans": [],
        "forward_sync_s": hdc_fwd,
        "server_s": hdc_server,
        "backward_sync_s": 0.0,
        "round_s": hdc_fwd + hdc_server,
        "d2d_bytes": 0.0,
    }

    d2d_fwd, d2d_bars, plans = plan_scheduled_help(selected, stages_of, freq, r_cs, r_d2d, full_n)
    paired = {plan.owner_id for plan in plans} | {plan.helper_id for plan in plans}
    bwd_paths = [
        _normal_backward(client_id, stages_of[client_id], batch, freq, r_cs)
        for client_id in selected
        if client_id not in paired
    ]
    d2d_bytes = sum(plan.activation_bytes for plan in plans)
    for plan in plans:
        assisted, extra_bytes = _assisted_backward(
            plan,
            stages_of[plan.owner_id],
            batch,
            freq,
            r_cs,
            r_d2d,
            stages_of[plan.helper_id],
            batch,
        )
        bwd_paths.append(assisted)
        d2d_bytes += extra_bytes
    d2d_bwd = max(bwd_paths) if bwd_paths else 0.0
    server_s = float(server_profile[dataset][f"B{len(selected)}"]["neural"]["mean_seconds"])
    results["ours_d2d"] = {
        "dataset": dataset,
        "seed": seed,
        "round": round_index,
        "policy": "ours_d2d",
        "selected": list(selected),
        "n_k": full_n,
        "forward_bars": {client_id: asdict(bar) for client_id, bar in d2d_bars.items()},
        "plans": [asdict(plan) for plan in plans],
        "forward_sync_s": d2d_fwd,
        "server_s": server_s,
        "backward_sync_s": d2d_bwd,
        "round_s": d2d_fwd + server_s + d2d_bwd,
        "d2d_bytes": d2d_bytes,
    }
    return results


def _curve_path(output_root: Path, dataset: str, budget: int, seed: int, policy: str) -> Path:
    unit = DATASETS[dataset]["unit"]
    if policy in ("ours_no_d2d", "ours_d2d"):
        dirname = "training"
    elif policy == "load_balance":
        dirname = "load_balance_stratified"
    elif policy == "hdc":
        dirname = HDC_RUN_DIRNAME
    else:  # pragma: no cover
        raise KeyError(policy)
    return output_root / dataset / unit / dirname / f"B{budget}" / f"seed_{seed}" / "isodata" / "convergence.json"


def _reference_curve_path(output_root: Path, dataset: str, budget: int, seed: int) -> Path:
    q = int(DATASETS[dataset]["q"])
    return (
        output_root
        / dataset
        / DATASETS[dataset]["unit"]
        / "training"
        / f"B{budget}"
        / f"seed_{seed}"
        / f"kmeans_{q}"
        / "convergence.json"
    )


def _first_hit(curve: list[dict], threshold: float) -> int | None:
    for row in curve:
        if float(row["macro_f1"]) >= float(threshold):
            return int(row["round"])
    return None


def _audit_seed_trace(by_policy: dict[str, list[dict]]) -> None:
    """Fail before publishing a trace that violates the frozen protocol."""
    if set(by_policy) != set(POLICIES):
        raise ValueError("trace does not contain exactly the four formal policies")
    if any(len(by_policy[policy]) != ROUNDS for policy in POLICIES):
        raise ValueError(f"every policy must contain exactly {ROUNDS} rounds")
    for index in range(ROUNDS):
        rows = {policy: by_policy[policy][index] for policy in POLICIES}
        selected = rows["ours_no_d2d"]["selected"]
        if any(rows[policy]["selected"] != selected for policy in POLICIES):
            raise ValueError(f"policy schedule mismatch at round {index + 1}")
        for policy, row in rows.items():
            expected = float(row["forward_sync_s"]) + float(row["server_s"]) + float(row["backward_sync_s"])
            if abs(float(row["round_s"]) - expected) > 1e-10:
                raise ValueError(f"invalid full-round composition for {policy} at round {index + 1}")
        for plan in rows["ours_d2d"]["plans"]:
            if plan["owner_id"] == plan["helper_id"]:
                raise ValueError("owner cannot help itself")
            if plan["owner_id"] not in selected or plan["helper_id"] not in selected:
                raise ValueError("D2D owner and helper must both be scheduled")
            if not float(plan["forward_sync_after_s"]) < float(plan["forward_sync_before_s"]):
                raise ValueError("accepted D2D plan must strictly reduce forward synchronization")


def simulate_dataset(
    dataset: str,
    budget: int,
    source_root: Path = SOURCE_ROOT,
    hdc_root: Path = RUN_ROOT,
    formal_root: Path = FORMAL_ROOT,
    stage_profile: Path = STAGE_PROFILE,
    server_profile: Path = SERVER_PROFILE,
    hdc_profile: Path = HDC_PROFILE,
) -> dict:
    if int(budget) not in budgets_for(dataset):
        raise ValueError(f"invalid budget for {dataset}: {budget}")
    cfg = load_config()
    profiles = load_stage_profiles(stage_profile)
    hdc_profiles = load_hdc_profiles(hdc_profile)
    server_profiles = json.loads(server_profile.read_text(encoding="utf-8"))["rows"]
    unit = DATASETS[dataset]["unit"]
    source = source_root / dataset / unit
    groups = canonicalize_groups(_read_csv_map(source / "discovery" / "isodata" / "assignments.csv", "pred_cluster"))
    truth = _read_truth(source / "partition" / "true-modality.csv")
    clients = sorted(groups)
    stages_of = {client_id: profiles[(dataset, truth[client_id])] for client_id in clients}
    hdc_of = {client_id: hdc_profiles[(dataset, truth[client_id])] for client_id in clients}
    partition = json.loads((source / "partition" / "partition.json").read_text())
    client_samples = {str(row["client_id"]): len(row["sample_indices"]) for row in partition["clients"]}
    dest = formal_root / dataset / f"B{budget}"
    (dest / "traces").mkdir(parents=True, exist_ok=True)
    (dest / "world").mkdir(parents=True, exist_ok=True)
    all_traces: dict[int, dict[str, list[dict]]] = {}
    hdc_preprocessing_by_seed: dict[int, float] = {}
    for seed in SEEDS:
        freq, r_cs, r_d2d = assign_stratified_world(
            clients,
            groups,
            int(seed),
            float(cfg["f_hz"]["low"]),
            float(cfg["f_hz"]["high"]),
            float(cfg["r_cs_bps"]["low"]),
            float(cfg["r_cs_bps"]["high"]),
            float(cfg["r_d2d_bps"]["low"]),
            float(cfg["r_d2d_bps"]["high"]),
            dataset=dataset,
        )
        world = {
            "dataset": dataset,
            "seed": seed,
            "frequency_hz": freq,
            "client_server_bps": r_cs,
            "d2d_bps": {f"{left}|{right}": value for (left, right), value in r_d2d.items() if left < right},
        }
        # Static HDC training samples are encoded once in parallel on their
        # owning clients.  The startup barrier is the slowest client's full
        # local cache build under the same frozen frequency assignment.
        hdc_preprocessing_by_seed[int(seed)] = max(
            compute_seconds(hdc_of[client_id][0], client_samples[client_id], freq[client_id])
            for client_id in clients
        )
        world["hdc_preprocessing_s"] = hdc_preprocessing_by_seed[int(seed)]
        (dest / "world" / f"seed_{seed}.json").write_text(json.dumps(world, indent=2) + "\n")
        scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, int(seed))
        by_policy = {policy: [] for policy in POLICIES}
        for round_index in range(1, ROUNDS + 1):
            selected = scheduler.sample_round()
            rows = _round_trace(
                dataset,
                int(seed),
                round_index,
                selected,
                stages_of,
                hdc_of,
                freq,
                r_cs,
                r_d2d,
                server_profiles,
            )
            for policy in POLICIES:
                by_policy[policy].append(rows[policy])
        _audit_seed_trace(by_policy)
        all_traces[int(seed)] = by_policy
        trace_path = dest / "traces" / f"seed_{seed}.jsonl"
        with trace_path.open("w", encoding="utf-8") as handle:
            for round_index in range(ROUNDS):
                for policy in POLICIES:
                    handle.write(json.dumps(by_policy[policy][round_index]) + "\n")

    summary = summarize_dataset(
        dataset,
        budget,
        all_traces,
        source_root,
        hdc_root,
        hdc_preprocessing_by_seed,
    )
    summary["config_version"] = cfg["config_version"]
    summary["profile_sha256"] = _profile_digest(stage_profile, server_profile, hdc_profile)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def summarize_dataset(
    dataset: str,
    budget: int,
    traces: dict[int, dict[str, list[dict]]],
    source_root: Path,
    hdc_root: Path,
    hdc_preprocessing_by_seed: dict[int, float],
) -> dict:
    per_seed = {}
    targets = []
    convergence = {policy: [] for policy in POLICIES}
    for seed in SEEDS:
        seed = int(seed)
        reference = json.loads(_reference_curve_path(source_root, dataset, budget, seed).read_text())
        reference_peak = max(float(row["macro_f1"]) for row in reference)
        per_seed[seed] = {"reference_peak": reference_peak, "policies": {}}
        for policy in POLICIES:
            roots = (hdc_root,) if policy == "hdc" else ((hdc_root, source_root) if policy == "load_balance" else (source_root,))
            candidates = [_curve_path(root, dataset, budget, seed, policy) for root in roots]
            curve_path = next((path for path in candidates if path.is_file()), None)
            if curve_path is None:
                raise FileNotFoundError(f"missing {policy} curve: {candidates}")
            curve = json.loads(curve_path.read_text())
            round_times = [float(row["round_s"]) for row in traces[seed][policy]]
            preprocessing_s = float(hdc_preprocessing_by_seed[seed]) if policy == "hdc" else 0.0
            cumulative = [preprocessing_s]
            for value in round_times:
                cumulative.append(cumulative[-1] + value)
            points = [
                {
                    "round": int(row["round"]),
                    "time_s": cumulative[int(row["round"])],
                    "macro_f1": float(row["macro_f1"]),
                }
                for row in curve
            ]
            per_seed[seed]["policies"][policy] = {
                "preprocessing_time_s": preprocessing_s,
                "points": points,
            }
            for level in TARGET_LEVELS:
                threshold = level * reference_peak
                hit_round = _first_hit(curve, threshold)
                targets.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "policy": policy,
                        "target": level,
                        "threshold": threshold,
                        "hit_round": hit_round,
                        "preprocessing_time_s": preprocessing_s,
                        "online_time_to_target_s": None
                        if hit_round is None
                        else cumulative[hit_round] - preprocessing_s,
                        "time_to_target_s": None if hit_round is None else cumulative[hit_round],
                    }
                )
    for policy in POLICIES:
        for round_index in range(0, ROUNDS + 1, EVAL_EVERY):
            points = [
                next(item for item in per_seed[int(seed)]["policies"][policy]["points"] if item["round"] == round_index)
                for seed in SEEDS
            ]
            times = [item["time_s"] for item in points]
            f1s = [item["macro_f1"] for item in points]
            convergence[policy].append(
                {
                    "round": round_index,
                    "time_mean_s": statistics.mean(times),
                    "time_std_s": statistics.stdev(times),
                    "macro_f1_mean": statistics.mean(f1s),
                    "macro_f1_std": statistics.stdev(f1s),
                }
            )
    target_summary = []
    for policy in POLICIES:
        for level in TARGET_LEVELS:
            rows = [row for row in targets if row["policy"] == policy and row["target"] == level]
            hit_times = [float(row["time_to_target_s"]) for row in rows if row["time_to_target_s"] is not None]
            online_times = [
                float(row["online_time_to_target_s"])
                for row in rows
                if row["online_time_to_target_s"] is not None
            ]
            preprocessing_times = [float(row["preprocessing_time_s"]) for row in rows]
            preprocessing_mean, preprocessing_sd = _mean_sample_std(preprocessing_times)
            online_mean, online_sd = _mean_sample_std(online_times)
            time_mean, time_sd = _mean_sample_std(hit_times)
            target_summary.append(
                {
                    "policy": policy,
                    "label": POLICY_LABELS[policy],
                    "target": level,
                    "hits": len(hit_times),
                    "total": len(rows),
                    "preprocessing_time_mean_s": preprocessing_mean,
                    "preprocessing_time_std_s": preprocessing_sd,
                    "online_time_mean_s": online_mean,
                    "online_time_std_s": online_sd,
                    "time_mean_s": time_mean,
                    "time_std_s": time_sd,
                }
            )
    forward_summary = []
    for policy in POLICIES:
        per_seed_means = [
            statistics.mean(float(row["forward_sync_s"]) for row in traces[int(seed)][policy])
            for seed in SEEDS
        ]
        values = [float(row["forward_sync_s"]) for seed in SEEDS for row in traces[int(seed)][policy]]
        ordered = sorted(values)
        p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
        forward_summary.append(
            {
                "policy": policy,
                "label": POLICY_LABELS[policy],
                "mean_s": statistics.mean(per_seed_means),
                "std_s": statistics.stdev(per_seed_means),
                "p95_s": p95,
                "max_s": max(values),
                "seeds": len(per_seed_means),
                "distribution_observations": len(values),
            }
        )
    return {
        "dataset": dataset,
        "budget": budget,
        "target_reference": f"same-seed KMeans-{DATASETS[dataset]['q']} peak at B={budget}",
        "targets_raw": targets,
        "time_to_target": target_summary,
        "convergence": convergence,
        "forward_sync": forward_summary,
        "snapshot": traces[int(SEEDS[0])]["ours_no_d2d"][0]["selected"],
        "per_seed": per_seed,
    }
