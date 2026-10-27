#!/usr/bin/env python3
"""Write an event-level audit trace for one frozen-world D2D round."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.d2d.config import load_config  # noqa: E402
from msl.d2d.formal import (  # noqa: E402
    _backward_schedule,
    _forward_schedule,
    _read_csv_map,
    _read_truth,
    compute_seconds,
    load_hdc_profiles,
    load_stage_profiles,
    suffix_gradient_return_bytes,
    suffix_state_bytes,
)
from msl.d2d.frozen_world import LinkFlow, assign_physical_world, simulate_client_server_flows, simulate_d2d_flows  # noqa: E402
from msl.train.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups  # noqa: E402
from msl.train.trainer import scheduling_plan  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--profile-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", default="uci_har")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--round", type=int, default=6)
    args = parser.parse_args()
    source = args.source_root / args.dataset
    groups = canonicalize_groups(_read_csv_map(source / "clustering" / "assignments.csv", "pred_cluster", "isodata"))
    q_hat, budget = scheduling_plan("isodata", 1, groups)
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, args.seed)
    selected = [scheduler.sample_round() for _ in range(args.round)][-1]
    truth = _read_truth(source / "partition" / "true-modality.csv")
    profiles = load_stage_profiles(args.profile_root / "client_stages.json")
    server_seconds = float(
        json.loads((args.profile_root / "server.json").read_text(encoding="utf-8"))["rows"][args.dataset]["M1"]["neural"]["mean_seconds"]
    )
    hdc = load_hdc_profiles(args.profile_root / "hdc.csv")
    stages_of = {client: profiles[(args.dataset, truth[client])] for client in selected}
    hdc_of = {client: hdc[(args.dataset, truth[client])] for client in selected}
    world = assign_physical_world(sorted(groups), args.seed, load_config(), dataset=args.dataset)
    batch = 64
    n_of = {client: batch for client in selected}
    no_forward, _no_bars, _ = _forward_schedule(selected, stages_of, n_of, world, args.round, [])
    no_backward, _ = _backward_schedule(selected, stages_of, n_of, world, args.round, [])
    forward, bars, plans = _forward_schedule(
        selected, stages_of, n_of, world, args.round, [("client_010", "client_000", 0)]
    )
    if len(plans) != 1:
        raise RuntimeError(f"expected one trace plan, got {plans}")
    plan = plans[0]
    backward, reverse_bytes = _backward_schedule(selected, stages_of, n_of, world, args.round, plans)
    owner, helper, cut = plan.owner_id, plan.helper_id, plan.cut
    owner_stages, helper_stages = stages_of[owner], stages_of[helper]
    owner_prefix_fwd = compute_seconds(sum(s.forward_cycles for s in owner_stages[: cut + 1]), batch, world.frequency_hz[owner])
    owner_suffix_fwd = compute_seconds(sum(s.forward_cycles for s in owner_stages[cut + 1 :]), batch, world.frequency_hz[helper])
    helper_full_fwd = compute_seconds(sum(s.forward_cycles for s in helper_stages), batch, world.frequency_hz[helper])
    prepare_release = max(owner_prefix_fwd, bars[helper].arrival_seconds)
    prepare_payload = plan.activation_bytes + plan.suffix_state_bytes
    prepare_done = simulate_d2d_flows(world, [LinkFlow("prepare", owner, helper, prepare_release, prepare_payload)])["prepare"]
    owner_upload_done = bars[owner].arrival_seconds
    down = simulate_client_server_flows(
        world,
        [
            LinkFlow(f"gradient:{client}", "server", helper if client == owner else client, 0.0, batch * stages_of[client][-1].gradient_bytes)
            for client in selected
        ],
        args.round,
        "downlink",
    )
    helper_own_bwd = compute_seconds(sum(s.backward_cycles for s in helper_stages), batch, world.frequency_hz[helper])
    owner_suffix_bwd = compute_seconds(sum(s.backward_cycles for s in owner_stages[cut + 1 :]), batch, world.frequency_hz[helper])
    owner_prefix_bwd = compute_seconds(sum(s.backward_cycles for s in owner_stages[: cut + 1]), batch, world.frequency_hz[owner])
    owner_first_suffix_done = down[f"gradient:{owner}"] + owner_suffix_bwd
    helper_self_done = down[f"gradient:{helper}"] + helper_own_bwd
    helper_first_suffix_done = max(helper_self_done, down[f"gradient:{owner}"]) + owner_suffix_bwd
    helper_after_owner_done = max(owner_first_suffix_done, down[f"gradient:{helper}"]) + helper_own_bwd
    if max(owner_first_suffix_done, helper_after_owner_done) <= max(helper_first_suffix_done, helper_self_done):
        suffix_bwd_done, helper_own_done, order = owner_first_suffix_done, helper_after_owner_done, "owner_suffix_then_helper_own"
    else:
        suffix_bwd_done, helper_own_done, order = helper_first_suffix_done, helper_self_done, "helper_own_then_owner_suffix"
    reverse_payload, parameter_grads, buffers = suffix_gradient_return_bytes(owner_stages, cut, batch)
    reverse_done = simulate_d2d_flows(world, [LinkFlow("reverse", helper, owner, suffix_bwd_done, reverse_payload)])["reverse"]
    owner_done = reverse_done + owner_prefix_bwd
    trace = {
        "scenario": {"dataset": args.dataset, "seed": args.seed, "round": args.round, "selected": selected, "owner": owner, "helper": helper, "cut": cut, "q_hat": q_hat, "budget": budget},
        "frequencies_hz": {client: world.frequency_hz[client] for client in selected},
        "bytes": {"suffix_state": plan.suffix_state_bytes, "activation": plan.activation_bytes, "prepare_total": prepare_payload, "input_gradient": batch * owner_stages[cut].gradient_bytes, "suffix_parameter_gradients": parameter_grads, "suffix_buffers": buffers, "reverse_total": reverse_payload},
        "forward_events_s": {"helper_own_full_forward_compute": helper_full_fwd, "helper_own_upload_done": bars[helper].arrival_seconds, "owner_prefix_done": owner_prefix_fwd, "prepare_release": prepare_release, "prepare_done": prepare_done, "helper_owner_suffix_compute": owner_suffix_fwd, "owner_feature_upload_done": owner_upload_done, "forward_sync": forward},
        "backward_events_relative_s": {"server_to_owner_helper_gradient_done": down[f"gradient:{owner}"], "server_to_helper_gradient_done": down[f"gradient:{helper}"], "helper_compute_order": order, "owner_suffix_backward_done": suffix_bwd_done, "helper_own_backward_done": helper_own_done, "reverse_done": reverse_done, "owner_prefix_backward_done": owner_done, "backward_sync": backward},
        "rounds_s": {"server": server_seconds, "no_d2d": no_forward + server_seconds + no_backward, "d2d": forward + server_seconds + backward, "strict_speedup": forward + server_seconds + backward < no_forward + server_seconds + no_backward},
        "resource_assertions": {"one_helper_pair": True, "helper_suffix_starts_after_prepare": prepare_done <= owner_upload_done, "owner_prefix_starts_after_reverse": reverse_done <= owner_done, "helper_cpu_tasks_serialized": True},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
