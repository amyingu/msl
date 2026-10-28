"""Reusable event-clock core; legacy JSON publication adapter is below.

CSV-native formal publication uses the clock functions through
``scripts/run_formal_d2d_timing.py`` and never calls the legacy adapter.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from msl.d2d.config import load_config
from msl.d2d.frozen_world import (
    FrozenWorld,
    LinkFlow,
    assign_physical_world,
    simulate_client_server_flows,
    simulate_d2d_flows,
)
from msl.d2d.load_balancing import assign_n_k, n_min_for_dataset
from msl.d2d.costs import StageCost
from msl.hdc.config import HD_DIM
from msl.quality_targets import TARGET_LEVELS, dataset_thresholds, load_quality_targets
from msl.protocol import DATASETS, EVAL_EVERY, ROUNDS, SEEDS, scheduling_multipliers
from msl.train.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups
from msl.train.trainer import scheduling_plan

SOURCE_ROOT = Path("local/results/runs/scheduling")
RUN_ROOT = Path("local/results/runs/d2d")
STAGE_PROFILE = RUN_ROOT / "profiles/client_stages.json"
SERVER_PROFILE = RUN_ROOT / "profiles/server.json"
HDC_PROFILE = RUN_ROOT / "profiles/hdc.csv"
FORMAL_ROOT = RUN_ROOT
POLICIES = ("ours_no_d2d", "load_balance", "hdc", "ours_d2d")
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


def _read_csv_map(path: Path, value_key: str, method: str | None = None) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            str(row["client_id"]): int(row[value_key])
            for row in csv.DictReader(handle)
            if method is None or row.get("method") == method
        }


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
                buffer_bytes=float(row.get("buffer_bytes", 0.0)),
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
    suffix_state_bytes: float
    reverse_parameter_gradient_bytes: float
    reverse_buffer_bytes: float
    protocol_bytes: float
    distance_m: float


@dataclass(frozen=True)
class PairingStats:
    reachable_candidates: int
    rejected_no_edge: int
    accepted_pairs: int


D2D_STATE_PROTOCOL_BYTES = 128.0
D2D_REVERSE_PROTOCOL_BYTES = 128.0


def suffix_state_bytes(stages: list[StageCost], cut: int) -> float:
    return D2D_STATE_PROTOCOL_BYTES + sum(
        stage.parameter_bytes + stage.buffer_bytes for stage in stages[cut + 1 :]
    )


def suffix_gradient_return_bytes(stages: list[StageCost], cut: int, n_samples: int) -> tuple[float, float, float]:
    parameter_gradients = sum(stage.parameter_bytes for stage in stages[cut + 1 :])
    buffers = sum(stage.buffer_bytes for stage in stages[cut + 1 :])
    total = (float(n_samples) * stages[cut].gradient_bytes + parameter_gradients + buffers + D2D_REVERSE_PROTOCOL_BYTES)
    return total, parameter_gradients, buffers


def _forward_schedule(
    selected: list[str],
    stages_of: dict[str, list[StageCost]],
    n_of: dict[str, int],
    world: FrozenWorld,
    round_index: int,
    assignments: list[tuple[str, str, int]],
) -> tuple[float, dict[str, ForwardBar], list[AssistPlan]]:
    """Simulate forward compute, event-level D2D, and shared-FDMA uploads."""
    frequency = world.frequency_hz
    full_compute = {
        client_id: compute_seconds(
            sum(stage.forward_cycles for stage in stages_of[client_id]),
            n_of[client_id],
            frequency[client_id],
        )
        for client_id in selected
    }
    baseline_flows = [
        LinkFlow(
            f"baseline:{client_id}",
            client_id,
            "server",
            full_compute[client_id],
            n_of[client_id] * stages_of[client_id][-1].activation_bytes,
        )
        for client_id in selected
    ]
    baseline_completion = simulate_client_server_flows(
        world, baseline_flows, round_index, "uplink"
    )
    baseline_arrival = {
        client_id: baseline_completion[f"baseline:{client_id}"] for client_id in selected
    }
    if not assignments:
        bars = {
            client_id: ForwardBar(
                client_id,
                full_compute[client_id],
                baseline_arrival[client_id] - full_compute[client_id],
                baseline_arrival[client_id],
                n_of[client_id],
            )
            for client_id in selected
        }
        return max(baseline_arrival.values()), bars, []

    owner_assignment = {owner: (helper, cut) for owner, helper, cut in assignments}
    d2d_flows = []
    prefix_compute = {}
    activation_bytes = {}
    for owner, helper, cut in assignments:
        stages = stages_of[owner]
        prefix_compute[owner] = compute_seconds(
            sum(stage.forward_cycles for stage in stages[: cut + 1]),
            n_of[owner],
            frequency[owner],
        )
        activation_bytes[owner] = n_of[owner] * stages[cut].activation_bytes
        # State and activation are serialized on the owner->helper D2D link.
        # A helper has no suffix execution event before this completes.
        d2d_flows.append(
            LinkFlow(
                f"prepare:{owner}",
                owner,
                helper,
                max(prefix_compute[owner], baseline_arrival[helper]),
                activation_bytes[owner] + suffix_state_bytes(stages, cut),
            )
        )
    d2d_completion = simulate_d2d_flows(world, d2d_flows)

    upload_flows = []
    suffix_compute = {}
    upload_release = {}
    for client_id in selected:
        if client_id in owner_assignment:
            helper, cut = owner_assignment[client_id]
            stages = stages_of[client_id]
            suffix_compute[client_id] = compute_seconds(
                sum(stage.forward_cycles for stage in stages[cut + 1 :]),
                n_of[client_id],
                frequency[helper],
            )
            upload_release[client_id] = (
                d2d_completion[f"prepare:{client_id}"] + suffix_compute[client_id]
            )
            transmitter = helper
        else:
            upload_release[client_id] = full_compute[client_id]
            transmitter = client_id
        upload_flows.append(
            LinkFlow(
                f"upload:{client_id}",
                transmitter,
                "server",
                upload_release[client_id],
                n_of[client_id] * stages_of[client_id][-1].activation_bytes,
            )
        )
    upload_completion = simulate_client_server_flows(world, upload_flows, round_index, "uplink")

    bars = {}
    plans = []
    forward_sync = max(upload_completion.values())
    for client_id in selected:
        arrival = upload_completion[f"upload:{client_id}"]
        if client_id in owner_assignment:
            helper, cut = owner_assignment[client_id]
            compute = prefix_compute[client_id] + suffix_compute[client_id]
            plans.append(
                AssistPlan(
                    client_id,
                    helper,
                    cut,
                    baseline_arrival[client_id],
                    arrival,
                    max(baseline_arrival.values()),
                    forward_sync,
                    activation_bytes[client_id],
                    suffix_state_bytes(stages_of[client_id], cut),
                    suffix_gradient_return_bytes(stages_of[client_id], cut, n_of[client_id])[1],
                    suffix_gradient_return_bytes(stages_of[client_id], cut, n_of[client_id])[2],
                    D2D_STATE_PROTOCOL_BYTES + D2D_REVERSE_PROTOCOL_BYTES,
                    math.dist(world.positions_m[client_id], world.positions_m[helper]),
                )
            )
            bars[client_id] = ForwardBar(
                client_id,
                compute,
                max(0.0, arrival - compute),
                arrival,
                n_of[client_id],
                helper_id=helper,
                cut=cut,
            )
        else:
            bars[client_id] = ForwardBar(
                client_id,
                full_compute[client_id],
                max(0.0, arrival - full_compute[client_id]),
                arrival,
                n_of[client_id],
            )
    return forward_sync, bars, plans


def plan_scheduled_help(
    selected: list[str],
    stages_of: dict[str, list[StageCost]],
    n_of: dict[str, int],
    world: FrozenWorld,
    round_index: int,
) -> tuple[float, dict[str, ForwardBar], list[AssistPlan], PairingStats]:
    """Greedily add reachable pairs only when recomputed makespan decreases."""
    current_sync, bars, _ = _forward_schedule(
        selected, stages_of, n_of, world, round_index, []
    )
    current_backward, _ = _backward_schedule(
        selected, stages_of, n_of, world, round_index, []
    )
    current_total = current_sync + current_backward
    own_arrival = {client_id: bars[client_id].arrival_seconds for client_id in selected}
    available = set(selected)
    assignments: list[tuple[str, str, int]] = []
    reachable_candidates = 0
    rejected_no_edge = 0
    while len(available) >= 2:
        best = None
        for owner in sorted(available):
            stages = stages_of[owner]
            for helper in sorted(available - {owner}):
                if own_arrival[helper] >= own_arrival[owner] - 1e-15:
                    continue
                if not world.has_d2d_edge(owner, helper):
                    rejected_no_edge += 1
                    continue
                reachable_candidates += 1
                for cut in range(len(stages) - 1):
                    trial = [*assignments, (owner, helper, cut)]
                    after, trial_bars, trial_plans = _forward_schedule(
                        selected, stages_of, n_of, world, round_index, trial
                    )
                    if after >= current_sync - 1e-12:
                        continue
                    trial_backward, _ = _backward_schedule(
                        selected, stages_of, n_of, world, round_index, trial_plans
                    )
                    trial_total = after + trial_backward
                    if trial_total >= current_total - 1e-12:
                        continue
                    key = (trial_total, after, owner, helper, cut)
                    if best is None or key < best[0]:
                        best = (key, trial, trial_bars, trial_plans, trial_backward)
        if best is None:
            break
        (_total, current_sync, owner, helper, _cut), assignments, bars, plans, current_backward = best
        current_total = current_sync + current_backward
        available.remove(owner)
        available.remove(helper)
    return current_sync, bars, plans if assignments else [], PairingStats(
        reachable_candidates=reachable_candidates,
        rejected_no_edge=rejected_no_edge,
        accepted_pairs=len(assignments),
    )


def _backward_schedule(
    selected: list[str],
    stages_of: dict[str, list[StageCost]],
    n_of: dict[str, int],
    world: FrozenWorld,
    round_index: int,
    plans: list[AssistPlan],
) -> tuple[float, float]:
    """Simulate FDMA gradient delivery and concurrent reverse D2D transfers."""
    by_owner = {plan.owner_id: plan for plan in plans}
    down_flows = []
    for client_id in selected:
        receiver = by_owner[client_id].helper_id if client_id in by_owner else client_id
        down_flows.append(
            LinkFlow(
                f"gradient:{client_id}",
                "server",
                receiver,
                0.0,
                n_of[client_id] * stages_of[client_id][-1].gradient_bytes,
            )
        )
    down_done = simulate_client_server_flows(world, down_flows, round_index, "downlink")
    paired = {plan.owner_id for plan in plans} | {plan.helper_id for plan in plans}
    completion = [
        down_done[f"gradient:{client_id}"]
        + compute_seconds(
            sum(stage.backward_cycles for stage in stages_of[client_id]),
            n_of[client_id],
            world.frequency_hz[client_id],
        )
        for client_id in selected
        if client_id not in paired
    ]
    reverse_flows = []
    helper_own_done = {}
    prefix_compute = {}
    total_d2d_bytes = 0.0
    for plan in plans:
        owner, helper, cut = plan.owner_id, plan.helper_id, plan.cut
        owner_stages, helper_stages = stages_of[owner], stages_of[helper]
        helper_own_compute = compute_seconds(
            sum(stage.backward_cycles for stage in helper_stages),
            n_of[helper],
            world.frequency_hz[helper],
        )
        suffix_compute = compute_seconds(
            sum(stage.backward_cycles for stage in owner_stages[cut + 1 :]),
            n_of[owner],
            world.frequency_hz[helper],
        )
        owner_first_suffix_done = down_done[f"gradient:{owner}"] + suffix_compute
        self_first_done = down_done[f"gradient:{helper}"] + helper_own_compute
        self_first_suffix_done = max(self_first_done, down_done[f"gradient:{owner}"]) + suffix_compute
        owner_first_helper_done = max(
            owner_first_suffix_done,
            down_done[f"gradient:{helper}"],
        ) + helper_own_compute
        if max(owner_first_suffix_done, owner_first_helper_done) <= max(self_first_suffix_done, self_first_done):
            suffix_done = owner_first_suffix_done
            helper_own_done[owner] = owner_first_helper_done
        else:
            suffix_done = self_first_suffix_done
            helper_own_done[owner] = self_first_done
        payload, _parameter_gradients, _buffers = suffix_gradient_return_bytes(
            owner_stages, cut, n_of[owner]
        )
        total_d2d_bytes += payload
        reverse_flows.append(
            LinkFlow(f"reverse:{owner}", helper, owner, suffix_done, payload)
        )
        prefix_compute[owner] = compute_seconds(
            sum(stage.backward_cycles for stage in owner_stages[: cut + 1]),
            n_of[owner],
            world.frequency_hz[owner],
        )
    if reverse_flows:
        reverse_done = simulate_d2d_flows(world, reverse_flows)
        for plan in plans:
            completion.append(
                max(
                    reverse_done[f"reverse:{plan.owner_id}"] + prefix_compute[plan.owner_id],
                    helper_own_done[plan.owner_id],
                )
            )
    return max(completion, default=0.0), total_d2d_bytes


def _round_trace(
    dataset: str,
    seed: int,
    round_index: int,
    selected: list[str],
    stages_of: dict[str, list[StageCost]],
    hdc_of: dict[str, tuple[float, float]],
    world: FrozenWorld,
    server_profile: dict,
    multiplier: int,
    q_hat: int,
) -> dict[str, dict]:
    batch = int(DATASETS[dataset]["batch_size"])
    full_n = {client_id: batch for client_id in selected}
    lb_n = assign_n_k(world.frequency_hz, selected, batch, n_min_for_dataset(dataset))
    results = {}

    for policy, n_of in (("ours_no_d2d", full_n), ("load_balance", lb_n)):
        fwd_sync, bars, _ = _forward_schedule(
            selected, stages_of, n_of, world, round_index, []
        )
        bwd_sync, _ = _backward_schedule(
            selected, stages_of, n_of, world, round_index, []
        )
        server_s = float(server_profile[dataset][f"M{multiplier}"]["neural"]["mean_seconds"])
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
            "pairing": asdict(PairingStats(0, 0, 0)),
        }

    hdc_flows = [
        LinkFlow(
            f"hdc:{client_id}",
            client_id,
            "server",
            0.0,
            batch * hdc_of[client_id][1],
        )
        for client_id in selected
    ]
    hdc_completion = simulate_client_server_flows(world, hdc_flows, round_index, "uplink")
    hdc_bars = {
        client_id: ForwardBar(
            client_id,
            0.0,
            hdc_completion[f"hdc:{client_id}"],
            hdc_completion[f"hdc:{client_id}"],
            batch,
        )
        for client_id in selected
    }
    hdc_fwd = max(hdc_completion.values())
    total_hdc_channels = int(round(sum(hdc_of[client_id][1] for client_id in selected) / (HD_DIM // 8)))
    hdc_key = f"B{len(selected)}_C{total_hdc_channels}"
    hdc_server = float(server_profile[dataset][f"M{multiplier}"]["hdc"][hdc_key]["mean_seconds"])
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
        "pairing": asdict(PairingStats(0, 0, 0)),
    }

    d2d_fwd, d2d_bars, plans, pairing = plan_scheduled_help(
        selected, stages_of, full_n, world, round_index
    )
    d2d_bwd, reverse_bytes = _backward_schedule(
        selected, stages_of, full_n, world, round_index, plans
    )
    # Forward preparation contains both the owner's live suffix state and the
    # cut activation. Reverse transfer contains cut input gradients, suffix
    # parameter gradients, changed buffers and its fixed protocol header.
    d2d_bytes = (
        sum(plan.activation_bytes + plan.suffix_state_bytes for plan in plans)
        + reverse_bytes
    )
    server_s = float(server_profile[dataset][f"M{multiplier}"]["neural"]["mean_seconds"])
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
        "pairing": asdict(pairing),
    }
    for row in results.values():
        row["multiplier"] = int(multiplier)
        row["q_hat"] = int(q_hat)
        row["budget"] = len(selected)
        row["world_sha256"] = world.digest()
    return results


# ---------------------------------------------------------------------------
# Historical JSON adapter (archival reproduction only; not a formal publisher)
# ---------------------------------------------------------------------------

def _curve_path(output_root: Path, dataset: str, multiplier: int, seed: int, policy: str) -> Path:
    if policy in ("ours_no_d2d", "ours_d2d"):
        return output_root / dataset / "training" / f"M{multiplier}" / f"seed_{seed}" / "isodata.json"
    elif policy == "load_balance":
        return output_root / dataset / f"M{multiplier}" / f"seed_{seed}" / "load_balance.json"
    elif policy == "hdc":
        return output_root / dataset / f"M{multiplier}" / f"seed_{seed}" / "hdc.json"
    else:  # pragma: no cover
        raise KeyError(policy)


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
        if len({rows[policy]["world_sha256"] for policy in POLICIES}) != 1:
            raise ValueError(f"policy world mismatch at round {index + 1}")
        for policy, row in rows.items():
            expected = float(row["forward_sync_s"]) + float(row["server_s"]) + float(row["backward_sync_s"])
            if abs(float(row["round_s"]) - expected) > 1e-10:
                raise ValueError(f"invalid full-round composition for {policy} at round {index + 1}")
        plans = rows["ours_d2d"]["plans"]
        if len(plans) > len(selected) // 2:
            raise ValueError("D2D pair count exceeds floor(B/2)")
        endpoints = [value for plan in plans for value in (plan["owner_id"], plan["helper_id"])]
        if len(endpoints) != len(set(endpoints)):
            raise ValueError("a scheduled client belongs to multiple D2D pairs")
        if plans and not float(rows["ours_d2d"]["round_s"]) < float(rows["ours_no_d2d"]["round_s"]):
            raise ValueError("accepted D2D plans must strictly reduce full-round makespan")
        for plan in plans:
            if plan["owner_id"] == plan["helper_id"]:
                raise ValueError("owner cannot help itself")
            if plan["owner_id"] not in selected or plan["helper_id"] not in selected:
                raise ValueError("D2D owner and helper must both be scheduled")
            if not float(plan["forward_sync_after_s"]) < float(plan["forward_sync_before_s"]):
                raise ValueError("accepted D2D plan must strictly reduce forward synchronization")
            if float(plan["distance_m"]) > 4.0 + 1e-12:
                raise ValueError("accepted D2D plan exceeds the frozen 4 m radius")


def simulate_dataset(
    dataset: str,
    multiplier: int,
    source_root: Path = SOURCE_ROOT,
    hdc_root: Path = RUN_ROOT,
    formal_root: Path = FORMAL_ROOT,
    stage_profile: Path = STAGE_PROFILE,
    server_profile: Path = SERVER_PROFILE,
    hdc_profile: Path = HDC_PROFILE,
) -> dict:
    multiplier = int(multiplier)
    if multiplier not in scheduling_multipliers():
        raise ValueError(f"invalid multiplier for {dataset}: {multiplier}")
    cfg = load_config()
    profiles = load_stage_profiles(stage_profile)
    hdc_profiles = load_hdc_profiles(hdc_profile)
    server_profiles = json.loads(server_profile.read_text(encoding="utf-8"))["rows"]
    source = source_root / dataset
    groups = canonicalize_groups(
        _read_csv_map(source / "clustering" / "assignments.csv", "pred_cluster", method="isodata")
    )
    q_hat, budget = scheduling_plan("isodata", multiplier, groups)
    truth = _read_truth(source / "partition" / "true-modality.csv")
    clients = sorted(groups)
    stages_of = {client_id: profiles[(dataset, truth[client_id])] for client_id in clients}
    hdc_of = {client_id: hdc_profiles[(dataset, truth[client_id])] for client_id in clients}
    partition = json.loads((source / "partition" / "partition.json").read_text())
    client_samples = {str(row["client_id"]): len(row["sample_indices"]) for row in partition["clients"]}
    dest = formal_root / dataset / f"M{multiplier}"
    dest.mkdir(parents=True, exist_ok=True)
    all_traces: dict[int, dict[str, list[dict]]] = {}
    hdc_preprocessing_by_seed: dict[int, float] = {}
    topology_by_seed: dict[int, dict[str, float]] = {}
    for seed in SEEDS:
        world = assign_physical_world(clients, int(seed), cfg, dataset=dataset)
        possible_pairs = len(clients) * (len(clients) - 1) / 2
        topology_by_seed[int(seed)] = {
            "edges": len(world.d2d_edges),
            "mean_node_degree": 2.0 * len(world.d2d_edges) / len(clients),
            "reachable_pair_ratio": 0.0 if possible_pairs == 0 else len(world.d2d_edges) / possible_pairs,
        }
        # Static HDC training samples are encoded once in parallel on their
        # owning clients.  The startup barrier is the slowest client's full
        # local cache build under the same frozen frequency assignment.
        hdc_preprocessing_by_seed[int(seed)] = max(
            compute_seconds(
                hdc_of[client_id][0], client_samples[client_id], world.frequency_hz[client_id]
            )
            for client_id in clients
        )
        world_payload = world.to_dict()
        world_payload.update(
            {
                "multiplier": multiplier,
                "q_hat": q_hat,
                "budget": budget,
                "hdc_preprocessing_s": hdc_preprocessing_by_seed[int(seed)],
            }
        )
        seed_root = dest / f"seed_{seed}"
        seed_root.mkdir(parents=True, exist_ok=True)
        (seed_root / "world.json").write_text(json.dumps(world_payload, indent=2) + "\n")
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
                world,
                server_profiles,
                multiplier,
                q_hat,
            )
            for policy in POLICIES:
                by_policy[policy].append(rows[policy])
        _audit_seed_trace(by_policy)
        all_traces[int(seed)] = by_policy
        trace_path = seed_root / "trace.jsonl"
        with trace_path.open("w", encoding="utf-8") as handle:
            for round_index in range(ROUNDS):
                for policy in POLICIES:
                    handle.write(json.dumps(by_policy[policy][round_index]) + "\n")

    summary = summarize_dataset(
        dataset,
        multiplier,
        q_hat,
        budget,
        all_traces,
        source_root,
        hdc_root,
        hdc_preprocessing_by_seed,
        topology_by_seed,
    )
    summary["config_version"] = cfg["config_version"]
    summary["profile_sha256"] = _profile_digest(stage_profile, server_profile, hdc_profile)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def summarize_dataset(
    dataset: str,
    multiplier: int,
    q_hat: int,
    budget: int,
    traces: dict[int, dict[str, list[dict]]],
    source_root: Path,
    hdc_root: Path,
    hdc_preprocessing_by_seed: dict[int, float],
    topology_by_seed: dict[int, dict[str, float]],
) -> dict:
    per_seed = {}
    targets = []
    convergence = {policy: [] for policy in POLICIES}
    quality_targets = load_quality_targets(source_root)
    thresholds = dataset_thresholds(quality_targets, dataset)
    reference_f1 = float(quality_targets["datasets"][dataset]["reference_macro_f1"])
    for seed in SEEDS:
        seed = int(seed)
        per_seed[seed] = {"reference_macro_f1": reference_f1, "policies": {}}
        for policy in POLICIES:
            roots = (hdc_root,) if policy == "hdc" else ((hdc_root, source_root) if policy == "load_balance" else (source_root,))
            candidates = [_curve_path(root, dataset, multiplier, seed, policy) for root in roots]
            curve_path = next((path for path in candidates if path.is_file()), None)
            if curve_path is None:
                raise FileNotFoundError(f"missing {policy} curve: {candidates}")
            curve = json.loads(curve_path.read_text())["convergence"]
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
                threshold = thresholds[level]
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
    systems_by_seed = []
    for seed in SEEDS:
        rows = traces[int(seed)]["ours_d2d"]
        accepted = sum(int(row["pairing"]["accepted_pairs"]) for row in rows)
        reachable = sum(int(row["pairing"]["reachable_candidates"]) for row in rows)
        rejected_no_edge = sum(int(row["pairing"]["rejected_no_edge"]) for row in rows)
        rounds_with_pair = sum(int(row["pairing"]["accepted_pairs"] > 0) for row in rows)
        scheduled_slots = sum(len(row["selected"]) for row in rows)
        systems_by_seed.append(
            {
                "seed": int(seed),
                **topology_by_seed[int(seed)],
                "rounds_with_legal_helper": rounds_with_pair,
                "rounds_with_legal_helper_ratio": rounds_with_pair / len(rows),
                "accepted_pairs": accepted,
                "reachable_candidates_evaluated": reachable,
                "accepted_offload_rate": 0.0 if reachable == 0 else accepted / reachable,
                "helper_utilization": 0.0 if scheduled_slots == 0 else 2.0 * accepted / scheduled_slots,
                "rejected_no_edge": rejected_no_edge,
            }
        )
    systems_summary = {
        key: statistics.mean(float(row[key]) for row in systems_by_seed)
        for key in (
            "mean_node_degree",
            "reachable_pair_ratio",
            "rounds_with_legal_helper_ratio",
            "accepted_offload_rate",
            "helper_utilization",
        )
    }
    systems_summary["per_seed"] = systems_by_seed
    return {
        "dataset": dataset,
        "multiplier": multiplier,
        "q_hat": q_hat,
        "budget": budget,
        "target_reference": "dataset-level Centralized-Weak final-five mean across seeds",
        "reference_macro_f1": reference_f1,
        "targets_raw": targets,
        "time_to_target": target_summary,
        "convergence": convergence,
        "forward_sync": forward_summary,
        "d2d_systems": systems_summary,
        "snapshot": traces[int(SEEDS[0])]["ours_no_d2d"][0]["selected"],
        "per_seed": per_seed,
    }
