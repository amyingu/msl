import copy
import math

import pytest

from msl.d2d.config import load_config, validate_config
from msl.d2d.frozen_world import (
    LinkFlow,
    assign_physical_world,
    client_server_rate_bps,
    simulate_released_flows,
    spherical_cap_gain,
)


def test_formal_config_uses_physical_cited_parameters():
    config = load_config()
    assert config["config_version"] == "d2d-physical-links-3.0"
    assert config["scheduling_multipliers"] == [1, 2, 3]
    assert config["f_hz"]["low"] == 3.0e8
    assert config["f_hz"]["high"] == 2.0e9
    assert config["client_server"]["uplink"] == {
        "bandwidth_hz": 1.0e6,
        "transmit_power_w": 0.2,
    }
    assert config["client_server"]["downlink"] == {
        "bandwidth_hz": 2.0e7,
        "transmit_power_w": 1.0,
    }
    assert config["d2d"]["radius_m"] == 4.0
    assert config["d2d"]["carrier_frequency_hz"] == 60.0e9
    assert config["d2d"]["bandwidth_hz"] == 1.0e9
    assert config["d2d"]["noise_psd_dbm_hz"] == -163.0


def test_invalid_physical_parameter_is_rejected():
    config = copy.deepcopy(load_config())
    config["d2d"]["bandwidth_hz"] = 0.0
    with pytest.raises(ValueError, match="bandwidth_hz"):
        validate_config(config)


def test_protocol_drift_is_rejected():
    config = copy.deepcopy(load_config())
    config["scheduling_multipliers"] = [1, 2]
    with pytest.raises(ValueError, match="scheduling_multipliers"):
        validate_config(config)


def test_physical_world_is_reproducible_and_respects_geometry():
    config = load_config()
    clients = [f"c{index}" for index in range(20)]
    world = assign_physical_world(clients, 101, config, dataset="toy")
    repeated = assign_physical_world(clients, 101, config, dataset="toy")
    assert world.digest() == repeated.digest()
    assert min(world.frequency_hz.values()) == config["f_hz"]["low"]
    assert max(world.frequency_hz.values()) == config["f_hz"]["high"]
    assert all(1000.0 <= distance <= 2000.0 for distance in world.client_server_distance_m.values())
    assert all(
        math.dist(world.positions_m[left], world.positions_m[right]) <= 4.0 + 1e-12
        for left, right in world.d2d_edges
    )


def test_fdma_rate_is_positive_and_uses_independent_link_directions():
    world = assign_physical_world(["a", "b"], 101, load_config(), dataset="toy")
    up = client_server_rate_bps(world, "a", 1, 2, "uplink")
    down = client_server_rate_bps(world, "a", 1, 2, "downlink")
    assert up > 0.0 and down > 0.0 and up != down


def test_spherical_cap_gain_matches_r3_equation():
    theta = math.pi / 9.0
    assert spherical_cap_gain(theta) == pytest.approx(2.0 / (1.0 - math.cos(theta / 2.0)))


def test_event_simulator_recomputes_rate_when_active_set_changes():
    flows = [
        LinkFlow("early", "a", "s", 0.0, 1.0),
        LinkFlow("late", "b", "s", 4.0, 1.0),
    ]

    def rates(active):
        return {flow.flow_id: 8.0 / len(active) for flow in active}

    completed = simulate_released_flows(flows, rates)
    assert completed["early"] == pytest.approx(1.0)
    assert completed["late"] == pytest.approx(5.0)
