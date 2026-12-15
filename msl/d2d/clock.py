"""CSV-native D2D event-clock core for the frozen formal protocol."""

from __future__ import annotations

import csv
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from msl.d2d.wireless import (
    FrozenWorld,
    LinkFlow,
    simulate_client_server_flows,
    simulate_d2d_flows,
)
from msl.baselines.load_balance.allocation import assign_n_k, n_min_for_dataset
from msl.baselines.hdc.config import HD_DIM
from msl.protocol import (DATASETS, ENCODER_TRIALS, FUSION_TRIALS, OPTIMIZED_METHODS,
                          PROTOTYPE_TRIALS, RELIABILITY_TRIALS)
POLICIES = ("ours_no_d2d", "load_balance", "hdc", "ours_d2d")
POLICY_LABELS = {
    "ours_no_d2d": "Ours-no-D2D",
    "load_balance": "LB",
    "hdc": "HDC",
    "ours_d2d": "Ours-D2D",
}


@dataclass(frozen=True)
class StageCost:
    """Measured cycles and protocol bytes for one legal encoder stage."""
    stage_id: int
    name: str
    forward_cycles: float
    backward_cycles: float
    activation_bytes: float
    gradient_bytes: float
    parameter_bytes: float
    buffer_bytes: float = 0.0
    optimizer_cycles: float = 0.0
    optimizer_batch: int = 0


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


def optimizer_seconds(stages: list[StageCost], n_samples: int, frequency_hz: float) -> float:
    """One local AdamW step over every parameter. The step does not shrink with n_k.

    Profiled cycles are stored per measurement sample. Multiplying by that
    measurement batch recovers the full update. Callers without a recorded
    batch keep the previous per-sample scaling.
    """
    cycles = sum(stage.optimizer_cycles for stage in stages)
    batches = {int(stage.optimizer_batch) for stage in stages if float(stage.optimizer_cycles) > 0.0}
    if not batches:
        counted = int(n_samples)
    elif len(batches) == 1:
        counted = batches.pop()
        if counted <= 0:
            raise ValueError("optimizer batch size must be positive")
    else:
        raise ValueError("optimizer stages disagree on the measurement batch size")
    return compute_seconds(cycles, counted, frequency_hz)


def _read_csv_map(path: Path, value_key: str, method: str | None = None) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            str(row["client_id"]): int(row[value_key])
            for row in csv.DictReader(handle)
            if method is None or row.get("method") == method
        }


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
DEFAULT_TRAFFIC_WEIGHT = 0.02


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
    *,
    middle_cut_only: bool = False,
    traffic_weight: float = 0.0,
) -> tuple[float, dict[str, ForwardBar], list[AssistPlan], PairingStats]:
    """Greedily reduce the barrier plus an optional price on D2D bytes.

    A two-way transfer of all selected encoders costs traffic_weight times
    the standalone device barrier. Each candidate pays only its additional
    bytes. Both scales use the current round and stay fixed across its pairs.
    """
    if not math.isfinite(traffic_weight) or traffic_weight < 0:
        raise ValueError("traffic_weight must be finite and non-negative")
    current_sync, bars, _ = _forward_schedule(
        selected, stages_of, n_of, world, round_index, []
    )
    current_backward, _ = _backward_schedule(
        selected, stages_of, n_of, world, round_index, []
    )
    current_total = current_sync + current_backward
    price = 0.0
    if traffic_weight:
        reference_bytes = 2 * sum(s.parameter_bytes + s.buffer_bytes
                                  for cid in selected for s in stages_of[cid])
        if reference_bytes <= 0:
            raise ValueError("traffic pricing requires measured encoder sizes")
        price = traffic_weight * current_total / reference_bytes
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
                cuts = range(len(stages) - 1)
                if middle_cut_only and cuts:
                    cuts = [cuts[(len(cuts)-1)//2]]
                for cut in cuts:
                    penalty = 0.0
                    if price:
                        reverse, _, _ = suffix_gradient_return_bytes(stages, cut, n_of[owner])
                        penalty = price * (n_of[owner] * stages[cut].activation_bytes
                                           + suffix_state_bytes(stages, cut) + reverse)
                    trial = [*assignments, (owner, helper, cut)]
                    after, trial_bars, trial_plans = _forward_schedule(
                        selected, stages_of, n_of, world, round_index, trial
                    )
                    trial_backward, _ = _backward_schedule(
                        selected, stages_of, n_of, world, round_index, trial_plans
                    )
                    trial_total = after + trial_backward
                    if trial_total + penalty >= current_total - 1e-12:
                        continue
                    key = (trial_total + penalty, after, owner, helper, cut)
                    if best is None or key < best[0]:
                        best = (key, trial, trial_bars, trial_plans, trial_backward)
        if best is None:
            break
        (_total, current_sync, owner, helper, _cut), assignments, bars, plans, current_backward = best
        current_total = current_sync + current_backward
        # The next greedy decision sees the candidate-specific event clock,
        # never the stale baseline completion times.
        own_arrival = {client_id: bars[client_id].arrival_seconds for client_id in selected}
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
        ) + optimizer_seconds(stages_of[client_id], n_of[client_id], world.frequency_hz[client_id])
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
        ) + optimizer_seconds(helper_stages, n_of[helper], world.frequency_hz[helper])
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
            owner = plan.owner_id
            owner_stages = stages_of[owner]
            completion.append(
                max(
                    reverse_done[f"reverse:{owner}"]
                    + prefix_compute[owner]
                    + optimizer_seconds(owner_stages, n_of[owner], world.frequency_hz[owner]),
                    helper_own_done[owner],
                )
            )
    return max(completion, default=0.0), total_d2d_bytes


def plan_csfl_g(
    selected: list[str],
    stages_of: dict[str, list[StageCost]],
    n_of: dict[str, int],
    world: FrozenWorld,
    round_index: int,
) -> tuple[float, dict[str, ForwardBar], list[AssistPlan], PairingStats]:
    """CSFL-G adaptation: earliest helper first, maximize isolated two-device savings.

    Score cuts on the two devices alone, including both transfer directions.
    Replay accepted pairs together to measure actual contention. A local gain
    need not reduce the global barrier and is never filtered on that basis.
    """
    def pair_cost(pair, assignment):
        forward, _, plans = _forward_schedule(pair, stages_of, n_of, world, round_index, assignment)
        backward, _ = _backward_schedule(pair, stages_of, n_of, world, round_index, plans)
        return forward + backward

    _, bars, _ = _forward_schedule(selected, stages_of, n_of, world, round_index, [])
    arrival = {cid: bars[cid].arrival_seconds for cid in selected}
    used = set()
    assignments = []
    reachable = rejected = 0
    for helper in sorted(selected, key=lambda cid: (arrival[cid], cid)):
        if helper in used:
            continue
        best = None
        for owner in sorted(selected):
            if owner in used or arrival[owner] <= arrival[helper] + 1e-15:
                continue
            if not world.has_d2d_edge(owner, helper):
                rejected += 1
                continue
            reachable += 1
            pair = [helper, owner]
            standalone = pair_cost(pair, [])
            for cut in range(len(stages_of[owner]) - 1):
                saving = standalone - pair_cost(pair, [(owner, helper, cut)])
                key = (-saving, owner, cut)
                if saving > 1e-12 and (best is None or key < best):
                    best = key
        if best is not None:
            _, owner, cut = best
            assignments.append((owner, helper, cut))
            used.update((owner, helper))
    forward, bars, plans = _forward_schedule(selected, stages_of, n_of, world, round_index, assignments)
    return forward, bars, plans, PairingStats(reachable, rejected, len(plans))


def neural_trace(policy, selected, stages_of, n_of, world, round_index, server_s, *,
                 traffic_weight=DEFAULT_TRAFFIC_WEIGHT):
    """One shared event clock for full-batch SL, ragged LB and device pairing."""
    if policy in ("ours_no_d2d", "load_balance"):
        forward, bars, plans = _forward_schedule(selected, stages_of, n_of, world, round_index, [])
        pairing = PairingStats(0, 0, 0)
    elif policy in (*OPTIMIZED_METHODS, *PROTOTYPE_TRIALS, *FUSION_TRIALS, *RELIABILITY_TRIALS, *ENCODER_TRIALS):
        forward, bars, plans, pairing = plan_scheduled_help(
            selected, stages_of, n_of, world, round_index, traffic_weight=traffic_weight)
    else:
        planner = {"ours_d2d": plan_scheduled_help, "csfl_g": plan_csfl_g}[policy]
        forward, bars, plans, pairing = planner(selected, stages_of, n_of, world, round_index)
    backward, reverse_bytes = _backward_schedule(selected, stages_of, n_of, world, round_index, plans)
    return {
        "dataset": world.dataset, "seed": world.seed, "round": round_index,
        "policy": policy, "selected": list(selected), "n_k": n_of,
        "forward_bars": {cid: asdict(bar) for cid, bar in bars.items()},
        "plans": [asdict(plan) for plan in plans],
        "forward_sync_s": forward, "server_s": server_s, "backward_sync_s": backward,
        "round_s": forward + server_s + backward,
        "d2d_bytes": sum(plan.activation_bytes + plan.suffix_state_bytes for plan in plans) + reverse_bytes,
        "pairing": asdict(pairing),
    }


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

    server_s = float(server_profile[dataset][f"M{multiplier}"]["neural"]["mean_seconds"])
    for policy, n_of in (("ours_no_d2d", full_n), ("load_balance", lb_n), ("ours_d2d", full_n)):
        results[policy] = neural_trace(policy, selected, stages_of, n_of, world, round_index, server_s)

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

    for row in results.values():
        row["multiplier"] = int(multiplier)
        row["q_hat"] = int(q_hat)
        row["budget"] = len(selected)
        row["world_sha256"] = world.digest()
    return results
