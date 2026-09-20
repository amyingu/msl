"""No-D2D and D2D path times. Communication is included, not optimized. Energy excluded."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LinkRates:
    client_server_uplink_bps: float
    client_server_downlink_bps: float
    d2d_bps: float
    base_rtt_s: float
    payload_efficiency: float
    provenance: str


def transfer_seconds(nbytes: float, rate_bps: float, rtt_s: float, efficiency: float) -> float:
    if rate_bps <= 0 or efficiency <= 0:
        raise ValueError("rate and efficiency must be positive")
    return float(rtt_s) + 8.0 * float(nbytes) / (float(rate_bps) * float(efficiency))


def compute_seconds(cycles: float, n_samples: int, frequency_hz: float) -> float:
    if frequency_hz <= 0:
        raise ValueError("frequency_hz must be positive")
    return float(n_samples) * float(cycles) / float(frequency_hz)


@dataclass
class StageCost:
    stage_id: int
    name: str
    forward_cycles: float
    backward_cycles: float
    activation_bytes: float
    gradient_bytes: float
    parameter_bytes: float


def prefix_suffix(stages: list[StageCost], cut: int) -> tuple[list[StageCost], list[StageCost]]:
    if cut < 0 or cut >= len(stages) - 1:
        raise ValueError("cut must leave a non-empty suffix and a non-empty prefix")
    return stages[: cut + 1], stages[cut + 1 :]


def path_no_d2d(
    stages: list[StageCost],
    n_samples: int,
    frequency_hz: float,
    smash_bytes: float,
    grad_bytes: float,
    link: LinkRates,
) -> float:
    fwd = sum(compute_seconds(s.forward_cycles, n_samples, frequency_hz) for s in stages)
    bwd = sum(compute_seconds(s.backward_cycles, n_samples, frequency_hz) for s in stages)
    up = transfer_seconds(n_samples * smash_bytes, link.client_server_uplink_bps, link.base_rtt_s, link.payload_efficiency)
    down = transfer_seconds(n_samples * grad_bytes, link.client_server_downlink_bps, link.base_rtt_s, link.payload_efficiency)
    return fwd + bwd + up + down


def path_d2d(
    stages: list[StageCost],
    cut: int,
    n_samples: int,
    f_owner: float,
    f_helper: float,
    smash_bytes: float,
    link: LinkRates,
    adamw_state_multiplier: float,
) -> tuple[float, float, float]:
    """Return (owner_path, helper_assist, d2d_payload_bytes)."""
    pre, suf = prefix_suffix(stages, cut)
    cut_act = pre[-1].activation_bytes
    cut_grad = pre[-1].gradient_bytes
    suf_params = sum(s.parameter_bytes for s in suf)
    sync_bytes = suf_params * (1.0 + float(adamw_state_multiplier))
    owner_fwd = sum(compute_seconds(s.forward_cycles, n_samples, f_owner) for s in pre)
    owner_bwd = sum(compute_seconds(s.backward_cycles, n_samples, f_owner) for s in pre)
    helper_fwd = sum(compute_seconds(s.forward_cycles, n_samples, f_helper) for s in suf)
    helper_bwd = sum(compute_seconds(s.backward_cycles, n_samples, f_helper) for s in suf)
    d2d_act = transfer_seconds(n_samples * cut_act, link.d2d_bps, link.base_rtt_s, link.payload_efficiency)
    d2d_grad = transfer_seconds(n_samples * cut_grad, link.d2d_bps, link.base_rtt_s, link.payload_efficiency)
    smash_up = transfer_seconds(n_samples * smash_bytes, link.client_server_uplink_bps, link.base_rtt_s, link.payload_efficiency)
    smash_down = transfer_seconds(n_samples * smash_bytes, link.client_server_downlink_bps, link.base_rtt_s, link.payload_efficiency)
    sync = transfer_seconds(sync_bytes, link.d2d_bps, link.base_rtt_s, link.payload_efficiency)
    owner_path = owner_fwd + d2d_act + helper_fwd + smash_up + smash_down + helper_bwd + d2d_grad + owner_bwd + sync
    helper_assist = helper_fwd + helper_bwd
    d2d_bytes = n_samples * (cut_act + cut_grad) + sync_bytes
    return owner_path, helper_assist, d2d_bytes
