"""Forward-sync and accounted round clocks from measured forward cycles and smash bytes.

T_fwd_sync = max_i (T_enc_fwd + T_upload). T_round_accounted adds downlink with g_i = a_i.
Client backward and server compute are omitted until measured.
"""

from __future__ import annotations

from dataclasses import dataclass

from msl.d2d.latency import LinkRates, transfer_seconds
from msl.d2d.world import LayerCost


def compute_s(cycles_per_sample: float, n_samples: int, frequency_hz: float) -> float:
    return float(n_samples) * float(cycles_per_sample) / float(frequency_hz)


def total_fwd_cycles(layers: list[LayerCost]) -> float:
    return float(sum(layer.cycles_per_sample for layer in layers))


def smash_bytes(layers: list[LayerCost]) -> float:
    return float(layers[-1].output_bytes_per_sample)


@dataclass
class ClientBar:
    client_id: str
    t_cm: float
    t_tm: float
    t_arrival: float
    n_samples: int
    helper_id: str | None = None
    cut: int | None = None


def local_forward_bar_rates(
    client_id: str,
    layers: list[LayerCost],
    n_samples: int,
    frequency_hz: float,
    uplink_bps: float,
    rtt_s: float = 0.002,
    efficiency: float = 1.0,
) -> ClientBar:
    t_cm = compute_s(total_fwd_cycles(layers), n_samples, frequency_hz)
    t_tm = transfer_seconds(n_samples * smash_bytes(layers), uplink_bps, rtt_s, efficiency)
    return ClientBar(client_id, t_cm, t_tm, t_cm + t_tm, n_samples)


def local_forward_bar(
    client_id: str,
    layers: list[LayerCost],
    n_samples: int,
    frequency_hz: float,
    link: LinkRates,
) -> ClientBar:
    return local_forward_bar_rates(
        client_id,
        layers,
        n_samples,
        frequency_hz,
        link.client_server_uplink_bps,
        link.base_rtt_s,
        link.payload_efficiency,
    )


def d2d_forward_arrival(
    layers: list[LayerCost],
    cut: int,
    n_samples: int,
    f_owner: float,
    f_helper: float,
    link: LinkRates,
) -> tuple[float, float, float]:
    """Return (owner_arrival, helper_assist_compute, d2d_plus_upload_bytes). cut is last owner layer."""
    if cut < 0 or cut >= len(layers) - 1:
        raise ValueError("cut must leave a local prefix and a helper suffix")
    prefix = sum(layer.cycles_per_sample for layer in layers[: cut + 1])
    suffix = sum(layer.cycles_per_sample for layer in layers[cut + 1 :])
    cut_bytes = layers[cut].output_bytes_per_sample
    t_prefix = compute_s(prefix, n_samples, f_owner)
    t_d2d = transfer_seconds(n_samples * cut_bytes, link.d2d_bps, link.base_rtt_s, link.payload_efficiency)
    t_suffix = compute_s(suffix, n_samples, f_helper)
    t_up = transfer_seconds(n_samples * smash_bytes(layers), link.client_server_uplink_bps, link.base_rtt_s, link.payload_efficiency)
    d2d_bytes = n_samples * cut_bytes + n_samples * smash_bytes(layers)
    return t_prefix + t_d2d + t_suffix + t_up, t_suffix, d2d_bytes


def greedy_forward_d2d(
    selected: list[str],
    all_clients: list[str],
    groups: dict[str, int],
    layers_of: dict[str, list[LayerCost]],
    freq: dict[str, float],
    n_of: dict[str, int],
    link: LinkRates,
    max_pairs: int = 1,
) -> tuple[float, dict[str, ClientBar], list[tuple[str, str, int]]]:
    bars = {
        cid: local_forward_bar(cid, layers_of[cid], n_of[cid], freq[cid], link) for cid in selected
    }
    makespan = max(bar.t_arrival for bar in bars.values())
    accepted: list[tuple[str, str, int]] = []
    reserved: set[str] = set()
    remaining = set(selected)
    while len(accepted) < int(max_pairs) and remaining:
        owner = max(remaining, key=lambda cid: bars[cid].t_arrival)
        remaining.remove(owner)
        helpers = [
            hid
            for hid in all_clients
            if hid not in selected
            and hid not in reserved
            and groups[hid] == groups[owner]
            and freq[hid] > freq[owner]
        ]
        best: tuple[float, str, int, float] | None = None
        for helper in helpers:
            for cut in range(len(layers_of[owner]) - 1):
                arrival, assist, _bytes = d2d_forward_arrival(
                    layers_of[owner], cut, n_of[owner], freq[owner], freq[helper], link
                )
                candidate = max([arrival, assist] + [bars[cid].t_arrival for cid in selected if cid != owner])
                if candidate >= makespan - 1e-15:
                    continue
                if best is None or candidate < best[0] or (candidate == best[0] and helper < best[1]):
                    best = (candidate, helper, cut, arrival)
        if best is None:
            break
        makespan, helper, cut, arrival = best
        reserved.add(helper)
        prefix = compute_s(
            sum(layer.cycles_per_sample for layer in layers_of[owner][: cut + 1]),
            n_of[owner],
            freq[owner],
        )
        t_d2d = transfer_seconds(
            n_of[owner] * layers_of[owner][cut].output_bytes_per_sample,
            link.d2d_bps,
            link.base_rtt_s,
            link.payload_efficiency,
        )
        suffix = compute_s(
            sum(layer.cycles_per_sample for layer in layers_of[owner][cut + 1 :]),
            n_of[owner],
            freq[helper],
        )
        t_up = transfer_seconds(
            n_of[owner] * smash_bytes(layers_of[owner]),
            link.client_server_uplink_bps,
            link.base_rtt_s,
            link.payload_efficiency,
        )
        bars[owner] = ClientBar(owner, prefix + suffix, t_d2d + t_up, arrival, n_of[owner], helper, cut)
        accepted.append((owner, helper, cut))
    return makespan, bars, accepted


def helped_smash_arrival(
    owner: str,
    helper: str,
    cut: int,
    layers: list[LayerCost],
    n_samples: int,
    freq: dict[str, float],
    r_cs: dict[str, float],
    r_d2d: dict[tuple[str, str], float],
    t_own: dict[str, float],
    rtt_s: float = 0.002,
    efficiency: float = 1.0,
) -> float:
    """Helper finishes own forward+upload first, then suffix+upload for the owner."""
    if cut < 0 or cut >= len(layers) - 1:
        raise ValueError("cut must leave a local prefix and a helper suffix")
    prefix = sum(layer.cycles_per_sample for layer in layers[: cut + 1])
    suffix = sum(layer.cycles_per_sample for layer in layers[cut + 1 :])
    t_prefix = compute_s(prefix, n_samples, freq[owner])
    t_d2d = transfer_seconds(n_samples * layers[cut].output_bytes_per_sample, r_d2d[(owner, helper)], rtt_s, efficiency)
    t_suffix = compute_s(suffix, n_samples, freq[helper])
    t_up = transfer_seconds(n_samples * smash_bytes(layers), r_cs[helper], rtt_s, efficiency)
    start = max(t_own[helper], t_prefix)
    return start + t_d2d + t_suffix + t_up


def scheduled_finish_help(
    selected: list[str],
    layers_of: dict[str, list[LayerCost]],
    freq: dict[str, float],
    r_cs: dict[str, float],
    r_d2d: dict[tuple[str, str], float],
    n_of: dict[str, int],
    rtt_s: float = 0.002,
    max_pairs: int = 1,
) -> tuple[float, dict[str, ClientBar], list[tuple[str, str, int]]]:
    bars = {
        cid: local_forward_bar_rates(cid, layers_of[cid], n_of[cid], freq[cid], r_cs[cid], rtt_s)
        for cid in selected
    }
    t_own = {cid: bars[cid].t_arrival for cid in selected}
    makespan = max(t_own.values())
    accepted: list[tuple[str, str, int]] = []
    busy: set[str] = set()
    remaining = set(selected)
    while len(accepted) < int(max_pairs) and remaining:
        owner = max(remaining, key=lambda cid: t_own[cid])
        remaining.remove(owner)
        helpers = [hid for hid in selected if hid != owner and hid not in busy and t_own[hid] < t_own[owner]]
        best: tuple[float, str, int, float] | None = None
        for helper in helpers:
            for cut in range(len(layers_of[owner]) - 1):
                arrival = helped_smash_arrival(
                    owner, helper, cut, layers_of[owner], n_of[owner], freq, r_cs, r_d2d, t_own, rtt_s
                )
                candidate = max([arrival] + [t_own[cid] for cid in selected if cid != owner])
                if candidate >= makespan - 1e-15:
                    continue
                if best is None or candidate < best[0] or (candidate == best[0] and helper < best[1]):
                    best = (candidate, helper, cut, arrival)
        if best is None:
            break
        makespan, helper, cut, arrival = best
        busy.add(helper)
        prefix = compute_s(
            sum(layer.cycles_per_sample for layer in layers_of[owner][: cut + 1]),
            n_of[owner],
            freq[owner],
        )
        t_d2d = transfer_seconds(
            n_of[owner] * layers_of[owner][cut].output_bytes_per_sample,
            r_d2d[(owner, helper)],
            rtt_s,
            1.0,
        )
        suffix = compute_s(
            sum(layer.cycles_per_sample for layer in layers_of[owner][cut + 1 :]),
            n_of[owner],
            freq[helper],
        )
        t_up = transfer_seconds(n_of[owner] * smash_bytes(layers_of[owner]), r_cs[helper], rtt_s, 1.0)
        bars[owner] = ClientBar(owner, prefix + suffix, t_d2d + t_up, arrival, n_of[owner], helper, cut)
        t_own[owner] = arrival
        accepted.append((owner, helper, cut))
    return makespan, bars, accepted


def downlink_sync(bars: dict[str, ClientBar], layers_of: dict[str, list[LayerCost]], link: LinkRates) -> float:
    times = []
    for cid, bar in bars.items():
        times.append(
            transfer_seconds(
                bar.n_samples * smash_bytes(layers_of[cid]),
                link.client_server_downlink_bps,
                link.base_rtt_s,
                link.payload_efficiency,
            )
        )
    return max(times) if times else 0.0


def accounted_round(t_fwd_sync: float, t_down_sync: float) -> float:
    return float(t_fwd_sync) + float(t_down_sync)
