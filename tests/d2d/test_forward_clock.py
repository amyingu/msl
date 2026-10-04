from dataclasses import replace

from msl.d2d.config import load_config
from msl.d2d.formal import _round_trace, plan_scheduled_help, transfer_seconds
from msl.d2d.costs import StageCost
from msl.d2d.frozen_world import assign_physical_world


def _stages():
    return [
        StageCost(0, "a", 1.0e6, 2.0e6, 1000.0, 1000.0, 100.0),
        StageCost(1, "b", 9.0e6, 18.0e6, 2000.0, 2000.0, 1000.0),
        StageCost(2, "c", 1.0e5, 2.0e5, 512.0, 512.0, 50.0),
    ]


def test_transfer_is_exactly_bytes_over_rate_without_rtt():
    assert transfer_seconds(125_000, 1_000_000) == 1.0


def test_forward_d2d_uses_scheduled_cross_modality_helper_after_own_upload():
    stages = _stages()
    stages_of = {"slow_modality": stages, "fast_other_modality": stages}
    freq = {"slow_modality": 4.0e8, "fast_other_modality": 2.0e9}
    base = assign_physical_world(list(stages_of), 101, load_config(), dataset="toy")
    world = replace(
        base,
        frequency_hz=freq,
        positions_m={"slow_modality": (1000.0, 0.0), "fast_other_modality": (1001.0, 0.0)},
        client_server_distance_m={"slow_modality": 1000.0, "fast_other_modality": 1001.0},
        d2d_edges=(("fast_other_modality", "slow_modality"),),
    )
    local, _, _, _ = plan_scheduled_help(
        list(stages_of), stages_of, {client_id: 64 for client_id in stages_of},
        replace(world, d2d_edges=()), 1
    )
    sync, bars, plans, stats = plan_scheduled_help(
        list(stages_of), stages_of, {client_id: 64 for client_id in stages_of}, world, 1
    )
    assert plans and plans[0].helper_id == "fast_other_modality"
    assert bars["slow_modality"].helper_id == "fast_other_modality"
    assert sync < local
    assert plans[0].owner_arrival_after_s >= bars["fast_other_modality"].arrival_seconds
    assert stats.accepted_pairs == 1


def test_preencoded_hdc_round_has_upload_but_no_repeated_encoder_compute():
    stages = _stages()
    server_profile = {
        "uci_har": {
            "M1": {
                "neural": {"mean_seconds": 0.2},
                "hdc": {"B1_C2": {"mean_seconds": 0.1}},
            }
        }
    }
    world = assign_physical_world(["c0"], 101, load_config(), dataset="uci_har")
    rows = _round_trace(
        "uci_har",
        101,
        1,
        ["c0"],
        {"c0": stages},
        {"c0": (9.9e9, 250.0)},
        world,
        server_profile,
        1,
        1,
    )
    hdc = rows["hdc"]
    assert hdc["preencoded"] is True
    assert hdc["forward_bars"]["c0"]["compute_seconds"] == 0.0
    assert hdc["forward_bars"]["c0"]["communication_seconds"] > 0.0
