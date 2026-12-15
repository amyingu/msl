"""Communication-limited offloading for one active encoder per group.

A direct handoff replaces two server transfers. Only completed savings fund
extra messages. The history prioritizes large reductions in time per byte,
without looking at future batches or requiring labels or accuracy estimates.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math

from msl.d2d.clock import (DEFAULT_TRAFFIC_WEIGHT, D2D_STATE_PROTOCOL_BYTES, StageCost,
                           _forward_schedule, _backward_schedule)
from msl.d2d.wireless import LinkFlow, simulate_client_server_flows, simulate_d2d_flows

# Each participating client reports the batch's sum of valid lengths. The
# reply identifies the selected endpoints, cut and encoding (or no assist).
REPORT_BYTES = 8
DECISION_BYTES = 32


def _barrier(world, ids, sizes, r, direction):
    jobs = [LinkFlow(c, c if direction == "uplink" else "server",
                     "server" if direction == "uplink" else c, 0., sizes[c]) for c in ids]
    return max(simulate_client_server_flows(world, jobs, r, direction).values(), default=0.)


@dataclass(frozen=True)
class Handoff:
    direct: tuple[tuple[str, str], ...]
    server_bytes: int
    peer_bytes: int
    saved_bytes: int
    seconds: float


def handoff(previous, selected, groups, sizes, world, r, *, direct=True):
    """Resolve an incoming transition, always starting with a full server download
    after a checkpoint (previous=None). Non-neighbors relay via the server.

    The preceding upload uses the previous round's channel. D2D links share
    one phase and both server barriers are charged serially with it.
    """
    slots = {groups[c]: c for c in selected}
    if not selected or len(slots) != len(selected) or set(slots) != set(groups.values()):
        raise ValueError("expected one active owner per group")
    size = sum(sizes[c] for c in selected)
    if previous is None:
        return Handoff((), size, 0, 0, _barrier(world, selected, sizes, r, "downlink"))
    old = {groups[c]: c for c in previous}
    if r < 2 or len(old) != len(previous) or old.keys() != slots.keys():
        raise ValueError("invalid prior owners")
    uploads, downloads, links = [], [], []
    for group, dst in slots.items():
        src = old[group]
        if sizes[src] != sizes[dst] or sizes[src] <= 0:
            raise ValueError("incompatible encoder states")
        if direct and src == dst:
            continue
        if direct and world.has_d2d_edge(src, dst) and sizes[src] > D2D_STATE_PROTOCOL_BYTES:
            links.append(LinkFlow(src, src, dst, 0., sizes[src] + int(D2D_STATE_PROTOCOL_BYTES)))
        else:
            uploads.append(src)
            downloads.append(dst)
    elapsed = (_barrier(world, uploads, sizes, r - 1, "uplink")
               + max(simulate_d2d_flows(world, links).values(), default=0.)
               + _barrier(world, downloads, sizes, r, "downlink"))
    server = sum(sizes[c] for c in uploads + downloads)
    peers = sum(link.payload_bytes for link in links)
    return Handoff(tuple((j.transmitter, j.receiver) for j in links), server, peers,
                   2 * size - server - peers, elapsed)


def checkpoint_upload(world, selected, sizes, r):
    """Make the latest full states available to central evaluation and recovery."""
    return _barrier(world, selected, sizes, r, "uplink")


def control_cost(world, selected, r):
    return (_barrier(world, selected, dict.fromkeys(selected, REPORT_BYTES), r, "uplink")
            + _barrier(world, selected, dict.fromkeys(selected, DECISION_BYTES), r, "downlink"))


def packed_stages(stages: list[StageCost], n: int, frames: int, padded_steps: int):
    """Match a length-aware encoder's FP32 payload, keeping padded compute costs."""
    if not 0 < n <= frames <= n * padded_steps or not isinstance(frames, int):
        raise ValueError("invalid valid-frame count")
    updated = []
    for stage in stages:
        if stage.name in ("conv", "gru"):
            width = stage.gradient_bytes / padded_steps
            if stage.activation_bytes != stage.gradient_bytes + 8 or width <= 0 or width % 4:
                raise ValueError("expected length-bearing FP32 stages")
            # StageCost stores per-sample wire bytes. A whole batch transmits
            # exactly one int64 length per example and no lengths in reverse.
            nb = frames * width / n
            stage = replace(stage, activation_bytes=nb + 8, gradient_bytes=nb)
        updated.append(stage)
    return updated


@dataclass(frozen=True)
class Proposal:
    owner: str
    helper: str
    cut: int
    elapsed_s: float
    codec_s: float
    wire_bytes: int
    saving_s: float

    @property
    def density(self):
        return self.saving_s / self.wire_bytes

    def execution_plan(self):
        from msl.d2d.execution import D2DExecutionPlan
        return D2DExecutionPlan(self.owner, self.helper, self.cut, pack_valid=True)


def propose(selected, stages, n, world, r, codecs, *, traffic_weight=DEFAULT_TRAFFIC_WEIGHT):
    """Search the single-pair M1 panel, pricing both directions and codec CPU.

    stages[c] already contains exact current-batch bytes. codecs[c][stage]
    is the sum of pack and unpack cycles on *one* endpoint. Both endpoints
    pay that cost, conservatively outside other compute / radio phases.
    """
    if len(selected) != 3 or len(set(selected)) != 3:
        raise ValueError("single-pair scheduler requires three different clients")
    if not math.isfinite(traffic_weight) or traffic_weight < 0:
        raise ValueError("invalid traffic weight")
    forward, bars, _ = _forward_schedule(selected, stages, n, world, r, [])
    backward, _ = _backward_schedule(selected, stages, n, world, r, [])
    local = forward + backward
    full = 2 * sum(s.parameter_bytes + s.buffer_bytes for c in selected for s in stages[c])
    if full <= 0:
        raise ValueError("missing encoder sizes")
    best = None
    for owner in sorted(selected):
        for helper in sorted(selected):
            if (bars[helper].arrival_seconds >= bars[owner].arrival_seconds - 1e-15
                    or not world.has_d2d_edge(owner, helper)):
                continue
            for cut, stage in enumerate(stages[owner][:-1]):
                fwd, _, plans = _forward_schedule(selected, stages, n, world, r, [(owner, helper, cut)])
                back, reverse = _backward_schedule(selected, stages, n, world, r, plans)
                wire = plans[0].activation_bytes + plans[0].suffix_state_bytes + reverse
                if not math.isfinite(wire) or wire <= 0 or abs(wire - round(wire)) > 1e-6:
                    raise ValueError("non-integral wire payload")
                wire = round(wire)
                cycles = codecs[owner][stage.name] if stage.name in ("conv", "gru") else 0.
                if not math.isfinite(cycles) or cycles < 0:
                    raise ValueError("invalid codec cost")
                codec = cycles * (1 / world.frequency_hz[owner] + 1 / world.frequency_hz[helper])
                elapsed = fwd + back + codec
                key = (elapsed + traffic_weight * local * wire / full, fwd, owner, helper, cut)
                if key[0] < local - 1e-12 and (best is None or key < best[0]):
                    best = key, Proposal(owner, helper, cut, elapsed, codec, int(wire), local - elapsed)
    return local, None if best is None else best[1]


class TrafficBudget:
    """Online admission with a hard, cumulative byte limit.

    A rolling history estimates the next period's more valuable jobs. Reserve
    only the largest projected shortfall, crediting their past handoff savings.
    Admissions always use realized savings, even if the estimate is wrong.
    A period of 1 disables reservations (first affordable job wins).
    """
    def __init__(self, period: int, clients: int = 3):
        if period < 1 or clients < 1:
            raise ValueError("positive period and client count required")
        self.control = clients * (REPORT_BYTES + DECISION_BYTES)
        self.balance = 0
        self.history = deque(maxlen=period - 1)

    def admit(self, saved_bytes: int, proposal: Proposal | None):
        if not isinstance(saved_bytes, int) or saved_bytes < 0:
            raise ValueError("invalid realized handoff saving")
        if proposal is not None and (proposal.wire_bytes <= 0 or not math.isfinite(proposal.saving_s)
                                     or proposal.saving_s <= 0):
            raise ValueError("invalid proposal")
        self.balance += saved_bytes
        # No credit means local execution, with no lengths solicited.
        poll = self.balance >= self.control
        if poll:
            self.balance -= self.control
        else:
            proposal = None
        accept = False
        if proposal is not None and proposal.wire_bytes <= self.balance:
            reserve = deficit = 0
            for funds, past in self.history:
                deficit += self.control - funds
                if past is not None and past.density > proposal.density:
                    deficit += past.wire_bytes
                reserve = max(reserve, deficit)
            if self.balance - proposal.wire_bytes >= reserve:
                self.balance -= proposal.wire_bytes
                accept = True
        self.history.append((saved_bytes, proposal))
        return poll, accept
