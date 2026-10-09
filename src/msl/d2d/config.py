"""Validated configuration for the physical-link D2D protocol."""

from __future__ import annotations

import math
from pathlib import Path

from msl.config import DEFAULT_D2D_CONFIG, d2d_config
from msl.protocol import D2D_POLICIES, ROUNDS, SEEDS, scheduling_multipliers


CONFIG_PATH = DEFAULT_D2D_CONFIG


def _positive(mapping: dict, key: str, owner: str) -> float:
    try:
        value = float(mapping[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{owner}.{key} must be numeric") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{owner}.{key} must be positive, got {value}")
    return value


def validate_config(config: dict) -> dict:
    """Reject incomplete physical parameters and protocol drift."""
    if config.get("config_version") != "d2d-physical-links-3.0":
        raise ValueError("unsupported D2D config_version")
    if config.get("discovery") != "isodata":
        raise ValueError("D2D discovery must be isodata")
    multipliers = tuple(int(value) for value in config.get("scheduling_multipliers", ()))
    if multipliers != scheduling_multipliers():
        raise ValueError(f"D2D scheduling_multipliers must be {scheduling_multipliers()}")
    if tuple(int(value) for value in config.get("seeds", ())) != tuple(SEEDS):
        raise ValueError(f"D2D seeds must be {SEEDS}")
    if int(config.get("rounds", -1)) != ROUNDS:
        raise ValueError(f"D2D rounds must be {ROUNDS}")
    if tuple(config.get("policies", ())) != D2D_POLICIES:
        raise ValueError(f"D2D policies must be {D2D_POLICIES}")

    frequency = config.get("f_hz", {})
    low = _positive(frequency, "low", "f_hz")
    high = _positive(frequency, "high", "f_hz")
    if low > high:
        raise ValueError(f"invalid f_hz range: low={low}, high={high}")

    topology = config.get("topology", {})
    distance_range = topology.get("cluster_center_distance_m")
    if not isinstance(distance_range, list) or len(distance_range) != 2:
        raise ValueError("topology.cluster_center_distance_m must contain two values")
    distance_low, distance_high = (float(value) for value in distance_range)
    local_radius = _positive(topology, "local_disk_radius_m", "topology")
    if distance_low <= local_radius or distance_low > distance_high:
        raise ValueError("invalid topology center-distance range")
    if topology.get("sampling") != "area_uniform_disk":
        raise ValueError("topology sampling must be area_uniform_disk")

    client_server = config.get("client_server", {})
    _positive(client_server, "reference_distance_m", "client_server")
    _positive(client_server, "path_loss_exponent", "client_server")
    float(client_server["reference_gain_db"])
    float(client_server["noise_psd_dbm_hz"])
    for direction in ("uplink", "downlink"):
        radio = client_server.get(direction, {})
        _positive(radio, "bandwidth_hz", f"client_server.{direction}")
        _positive(radio, "transmit_power_w", f"client_server.{direction}")

    d2d = config.get("d2d", {})
    for key in (
        "radius_m",
        "carrier_frequency_hz",
        "bandwidth_hz",
        "half_power_beamwidth_rad",
        "receiver_gain_linear",
        "speed_of_light_m_s",
    ):
        _positive(d2d, key, "d2d")
    float(d2d["transmit_power_dbm"])
    float(d2d["noise_psd_dbm_hz"])
    if float(d2d["half_power_beamwidth_rad"]) >= math.pi:
        raise ValueError("d2d half-power beamwidth must be below pi")
    if abs(float(d2d["radius_m"]) - local_radius) > 1e-12:
        raise ValueError("D2D radius and topology local radius must match")
    return config


def load_config(path: str | Path | None = None) -> dict:
    return validate_config(d2d_config(path))
