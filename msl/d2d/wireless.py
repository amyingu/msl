"""Frozen physical world and event-level wireless-link equations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import random
from typing import Callable, Iterable


def stable_seed(*parts: object) -> int:
    text = "\n".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def db_to_linear(value_db: float) -> float:
    return 10.0 ** (float(value_db) / 10.0)


def dbm_to_watts(value_dbm: float) -> float:
    return 10.0 ** ((float(value_dbm) - 30.0) / 10.0)


def euclidean_distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return math.hypot(float(left[0]) - float(right[0]), float(left[1]) - float(right[1]))


@dataclass(frozen=True)
class LinkFlow:
    flow_id: str
    transmitter: str
    receiver: str
    release_s: float
    payload_bytes: float


@dataclass(frozen=True)
class FrozenWorld:
    dataset: str
    seed: int
    frequency_hz: dict[str, float]
    positions_m: dict[str, tuple[float, float]]
    client_server_distance_m: dict[str, float]
    d2d_edges: tuple[tuple[str, str], ...]
    uplink_fading_power: dict[int, dict[str, float]]
    downlink_fading_power: dict[int, dict[str, float]]
    config: dict

    def has_d2d_edge(self, left: str, right: str) -> bool:
        return tuple(sorted((str(left), str(right)))) in self.d2d_edges

    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["positions_m"] = {key: list(value) for key, value in self.positions_m.items()}
        payload["d2d_edges"] = [list(value) for value in self.d2d_edges]
        payload["world_sha256"] = self.digest()
        return payload


def round_fading(dataset, seed, direction, round_index, ids):
    """Generate one deterministic channel draw without a fixed horizon."""
    return {cid: random.Random(stable_seed(dataset, seed, direction, round_index, cid)
                               ).expovariate(1.0) for cid in ids}


def assign_physical_world(
    client_ids: list[str], seed: int, config: dict, dataset: str = ""
) -> FrozenWorld:
    """Generate a method- and modality-independent dataset--seed world."""
    ids = sorted(str(client_id) for client_id in client_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("client_ids must be non-empty and unique")
    rng = random.Random(stable_seed(dataset, seed, "physical_world"))

    low, high = float(config["f_hz"]["low"]), float(config["f_hz"]["high"])
    frequencies = [low if len(ids) == 1 else low + (high - low) * i / (len(ids) - 1) for i in range(len(ids))]
    rng.shuffle(frequencies)
    frequency_hz = dict(zip(ids, frequencies))

    topology = config["topology"]
    center_low, center_high = (float(value) for value in topology["cluster_center_distance_m"])
    center_distance = rng.uniform(center_low, center_high)
    center_angle = rng.uniform(0.0, 2.0 * math.pi)
    center = (center_distance * math.cos(center_angle), center_distance * math.sin(center_angle))
    disk_radius = float(topology["local_disk_radius_m"])
    positions = {}
    for client_id in ids:
        radius = disk_radius * math.sqrt(rng.random())
        angle = rng.uniform(0.0, 2.0 * math.pi)
        positions[client_id] = (
            center[0] + radius * math.cos(angle),
            center[1] + radius * math.sin(angle),
        )
    distances = {client_id: math.hypot(*positions[client_id]) for client_id in ids}
    radius = float(config["d2d"]["radius_m"])
    edges = tuple(
        (left, right)
        for index, left in enumerate(ids)
        for right in ids[index + 1 :]
        if euclidean_distance(positions[left], positions[right]) <= radius + 1e-12
    )

    def fading(direction: str) -> dict[int, dict[str, float]]:
        return {
            round_index: round_fading(dataset, seed, direction, round_index, ids)
            for round_index in range(1, int(config["rounds"]) + 1)
        }

    return FrozenWorld(
        dataset=str(dataset),
        seed=int(seed),
        frequency_hz=frequency_hz,
        positions_m=positions,
        client_server_distance_m=distances,
        d2d_edges=edges,
        uplink_fading_power=fading("uplink"),
        downlink_fading_power=fading("downlink"),
        config=config,
    )


def client_server_rate_bps(
    world: FrozenWorld,
    client_id: str,
    round_index: int,
    active_links: int,
    direction: str,
) -> float:
    """Equal-FDMA Shannon rate under distance loss and Rayleigh fading."""
    if direction not in ("uplink", "downlink"):
        raise ValueError(f"invalid client-server direction: {direction}")
    if int(active_links) <= 0:
        raise ValueError("active_links must be positive")
    cfg = world.config["client_server"]
    radio = cfg[direction]
    bandwidth = float(radio["bandwidth_hz"]) / int(active_links)
    fading = (
        world.uplink_fading_power if direction == "uplink" else world.downlink_fading_power
    )[int(round_index)][str(client_id)]
    distance = world.client_server_distance_m[str(client_id)]
    gain = db_to_linear(cfg["reference_gain_db"]) * fading * (
        float(cfg["reference_distance_m"]) / distance
    ) ** float(cfg["path_loss_exponent"])
    noise = dbm_to_watts(cfg["noise_psd_dbm_hz"]) * bandwidth
    snr = float(radio["transmit_power_w"]) * gain / noise
    return bandwidth * math.log2(1.0 + snr)


def spherical_cap_gain(beamwidth_rad: float) -> float:
    """R3 directivity approximation: 2/(1-cos(theta/2))."""
    return 2.0 / (1.0 - math.cos(float(beamwidth_rad) / 2.0))


def _angle_between(first: tuple[float, float], second: tuple[float, float]) -> float:
    denominator = math.hypot(*first) * math.hypot(*second)
    if denominator <= 0.0:
        return 0.0
    cosine = (first[0] * second[0] + first[1] * second[1]) / denominator
    return math.acos(max(-1.0, min(1.0, cosine)))


def _in_main_lobe(world: FrozenWorld, interferer: LinkFlow, victim_receiver: str) -> bool:
    tx = world.positions_m[interferer.transmitter]
    intended = world.positions_m[interferer.receiver]
    victim = world.positions_m[victim_receiver]
    intended_vector = (intended[0] - tx[0], intended[1] - tx[1])
    victim_vector = (victim[0] - tx[0], victim[1] - tx[1])
    half_angle = float(world.config["d2d"]["half_power_beamwidth_rad"]) / 2.0
    return _angle_between(intended_vector, victim_vector) <= half_angle + 1e-12


def _d2d_received_power_w(world: FrozenWorld, transmitter: str, receiver: str) -> float:
    cfg = world.config["d2d"]
    distance = euclidean_distance(world.positions_m[transmitter], world.positions_m[receiver])
    if distance <= 0.0:
        raise ValueError("D2D endpoints must have distinct coordinates")
    free_space = float(cfg["speed_of_light_m_s"]) / (
        4.0 * math.pi * float(cfg["carrier_frequency_hz"]) * distance
    )
    return (
        dbm_to_watts(cfg["transmit_power_dbm"])
        * spherical_cap_gain(cfg["half_power_beamwidth_rad"])
        * float(cfg["receiver_gain_linear"])
        * free_space**2
    )


def d2d_rates_bps(world: FrozenWorld, active_flows: Iterable[LinkFlow]) -> dict[str, float]:
    """Concurrent D2D rates with aligned desired beams and main-lobe interference."""
    flows = tuple(active_flows)
    cfg = world.config["d2d"]
    bandwidth = float(cfg["bandwidth_hz"])
    noise = dbm_to_watts(cfg["noise_psd_dbm_hz"]) * bandwidth
    rates = {}
    for flow in flows:
        if not world.has_d2d_edge(flow.transmitter, flow.receiver):
            raise ValueError(f"non-neighbor D2D flow: {flow.transmitter}->{flow.receiver}")
        signal = _d2d_received_power_w(world, flow.transmitter, flow.receiver)
        interference = sum(
            _d2d_received_power_w(world, other.transmitter, flow.receiver)
            for other in flows
            if other.flow_id != flow.flow_id and _in_main_lobe(world, other, flow.receiver)
        )
        rates[flow.flow_id] = bandwidth * math.log2(1.0 + signal / (noise + interference))
    return rates


def simulate_released_flows(
    flows: Iterable[LinkFlow], rate_function: Callable[[tuple[LinkFlow, ...]], dict[str, float]]
) -> dict[str, float]:
    """Recompute rates whenever a flow is released or completes."""
    ordered = tuple(sorted(flows, key=lambda item: (item.release_s, item.flow_id)))
    if len({flow.flow_id for flow in ordered}) != len(ordered):
        raise ValueError("flow_id values must be unique")
    if any(flow.release_s < 0.0 or flow.payload_bytes < 0.0 for flow in ordered):
        raise ValueError("flow release and payload must be non-negative")
    remaining = {flow.flow_id: 8.0 * float(flow.payload_bytes) for flow in ordered}
    completed: dict[str, float] = {}
    current = min((flow.release_s for flow in ordered), default=0.0)
    epsilon = 1e-8
    while len(completed) < len(ordered):
        for flow in ordered:
            if flow.flow_id not in completed and flow.release_s <= current and remaining[flow.flow_id] <= epsilon:
                completed[flow.flow_id] = current
        if len(completed) == len(ordered):
            break
        active = [
            flow for flow in ordered
            if flow.flow_id not in completed and flow.release_s <= current + 1e-15
        ]
        if not active:
            current = min(flow.release_s for flow in ordered if flow.flow_id not in completed)
            continue
        rates = rate_function(tuple(active))
        if set(rates) != {flow.flow_id for flow in active} or any(value <= 0.0 for value in rates.values()):
            raise ValueError("rate_function must return one positive rate per active flow")
        next_release = min(
            (flow.release_s for flow in ordered if flow.flow_id not in completed and flow.release_s > current + 1e-15),
            default=math.inf,
        )
        completion_times = {
            flow.flow_id: current + remaining[flow.flow_id] / rates[flow.flow_id]
            for flow in active
        }
        next_completion = min(completion_times.values())
        next_event = min(next_release, next_completion)
        if next_event <= current:
            if next_completion <= next_release:
                for flow in active:
                    if completion_times[flow.flow_id] <= next_completion:
                        remaining[flow.flow_id] = 0.0
            else:  # pragma: no cover - guarded by the strict next-release search
                current = next_release
            continue
        elapsed = next_event - current
        for flow in active:
            remaining[flow.flow_id] = max(0.0, remaining[flow.flow_id] - rates[flow.flow_id] * elapsed)
            if completion_times[flow.flow_id] <= next_event + 1e-15:
                remaining[flow.flow_id] = 0.0
        current = next_event
    return completed


def simulate_client_server_flows(
    world: FrozenWorld,
    flows: Iterable[LinkFlow],
    round_index: int,
    direction: str,
) -> dict[str, float]:
    def rates(active: tuple[LinkFlow, ...]) -> dict[str, float]:
        return {
            flow.flow_id: client_server_rate_bps(
                world,
                flow.receiver if direction == "downlink" else flow.transmitter,
                round_index,
                len(active),
                direction,
            )
            for flow in active
        }

    return simulate_released_flows(flows, rates)


def simulate_d2d_flows(world: FrozenWorld, flows: Iterable[LinkFlow]) -> dict[str, float]:
    return simulate_released_flows(flows, lambda active: d2d_rates_bps(world, active))
