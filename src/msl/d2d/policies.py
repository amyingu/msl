"""Ours-no-D2D and Ours-D2D (Algorithm 2). Helpers are unscheduled, same cluster, faster."""

from __future__ import annotations

from dataclasses import dataclass

from msl.d2d.latency import LinkRates, StageCost, path_d2d, path_no_d2d


@dataclass
class OffloadPlan:
    policy: str
    owner_id: str | None
    helper_id: str | None
    cut: int | None
    expected_no_d2d: float
    expected_policy: float
    expected_d2d_bytes: float
    accepted: bool
    reason: str


def no_d2d_makespan(
    selected: list[str],
    stages_of: dict[str, list[StageCost]],
    freq: dict[str, float],
    n_of: dict[str, int],
    smash_of: dict[str, float],
    grad_of: dict[str, float],
    link: LinkRates,
) -> dict[str, float]:
    return {
        cid: path_no_d2d(stages_of[cid], n_of[cid], freq[cid], smash_of[cid], grad_of[cid], link) for cid in selected
    }


def greedy_d2d(
    selected: list[str],
    all_clients: list[str],
    groups: dict[str, int],
    stages_of: dict[str, list[StageCost]],
    freq: dict[str, float],
    n_of: dict[str, int],
    smash_of: dict[str, float],
    grad_of: dict[str, float],
    link: LinkRates,
    adamw_state_multiplier: float,
    max_pairs: int,
) -> tuple[float, list[OffloadPlan]]:
    local = no_d2d_makespan(selected, stages_of, freq, n_of, smash_of, grad_of, link)
    makespan = max(local.values()) if local else 0.0
    plans: list[OffloadPlan] = []
    reserved_helpers: set[str] = set()
    remaining = set(selected)
    pairs = 0
    while pairs < int(max_pairs) and remaining:
        owner = max(remaining, key=lambda cid: local[cid])
        remaining.remove(owner)
        helpers = [
            hid
            for hid in all_clients
            if hid not in selected
            and hid not in reserved_helpers
            and groups[hid] == groups[owner]
            and freq[hid] > freq[owner]
        ]
        best: OffloadPlan | None = None
        for helper in helpers:
            for cut in range(len(stages_of[owner]) - 1):
                owner_path, assist, d2d_bytes = path_d2d(
                    stages_of[owner],
                    cut,
                    n_of[owner],
                    freq[owner],
                    freq[helper],
                    smash_of[owner],
                    link,
                    adamw_state_multiplier,
                )
                helper_own = local.get(helper, 0.0)
                candidate = max(
                    [owner_path, helper_own + assist] + [local[c] for c in selected if c != owner]
                )
                gain = makespan - candidate
                plan = OffloadPlan(
                    "ours_d2d",
                    owner,
                    helper,
                    cut,
                    makespan,
                    candidate,
                    d2d_bytes,
                    gain > 1e-12,
                    "positive_gain" if gain > 1e-12 else "no_gain",
                )
                if not plan.accepted:
                    continue
                if best is None or candidate < best.expected_policy - 1e-15:
                    best = plan
                elif best is not None and abs(candidate - best.expected_policy) <= 1e-15:
                    if d2d_bytes < best.expected_d2d_bytes or (
                        d2d_bytes == best.expected_d2d_bytes and helper < str(best.helper_id)
                    ):
                        best = plan
        if best is None:
            plans.append(
                OffloadPlan("ours_d2d", owner, None, None, makespan, makespan, 0.0, False, "no_feasible_helper")
            )
            break
        plans.append(best)
        reserved_helpers.add(str(best.helper_id))
        local[owner] = best.expected_policy  # not exact path split; round makespan becomes expected_policy
        makespan = best.expected_policy
        pairs += 1
        break  # max_pairs==1 frozen: stop after first accepted or rejected straggler attempt
    if not plans:
        plans.append(OffloadPlan("ours_d2d", None, None, None, makespan, makespan, 0.0, False, "empty"))
    final = min((p.expected_policy for p in plans), default=makespan)
    accepted = [p for p in plans if p.accepted]
    if accepted:
        final = accepted[-1].expected_policy
    else:
        final = max(no_d2d_makespan(selected, stages_of, freq, n_of, smash_of, grad_of, link).values())
    return final, plans
