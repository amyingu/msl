"""Small developer regression suite for the D2D execution and event clock."""
from __future__ import annotations

import copy
from dataclasses import replace

import torch

from msl.d2d.clock import StageCost, plan_scheduled_help, suffix_gradient_return_bytes, suffix_state_bytes
from msl.d2d.execution import D2DExecutionPlan, d2d_split_learning_step
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world
from msl.models.encoders import create_encoder
from msl.models.server import Stage3Server
from msl.split_learning.binding import WeakBatch
from msl.split_learning.common import ClientState
from msl.split_learning.step import split_learning_step


def _equal(left, right) -> None:
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError("state dictionary keys differ")
        for key in left:
            _equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise AssertionError("state sequence lengths differ")
        for first, second in zip(left, right):
            _equal(first, second)
    elif torch.is_tensor(left):
        if not torch.equal(left, right):
            raise AssertionError("tensor state differs")
    elif left != right:
        raise AssertionError(f"state differs: {left!r} != {right!r}")


def _branch(states: dict, server_state: dict, channels: int):
    clients = {}
    for client_id, state in states.items():
        encoder = create_encoder("uci_har", "temporal_conv_gru", [channels, 16])
        encoder.load_state_dict(state)
        clients[client_id] = ClientState(
            client_id=client_id, samples=torch.empty(0), labels=torch.empty(0, dtype=torch.long),
            encoder=encoder, optimizer=torch.optim.AdamW(encoder.parameters(), lr=2e-4, weight_decay=1e-4),
        )
    server = Stage3Server(num_classes=2, dropout=0.2, num_slots=2)
    server.load_state_dict(server_state)
    return clients, server, torch.optim.AdamW(server.parameters(), lr=2e-4, weight_decay=1e-4)


def _weak(samples: list[torch.Tensor]) -> WeakBatch:
    return WeakBatch(
        client_ids=["owner", "helper"], common_labels=[0, 1], per_label_counts={0: 2, 1: 2},
        samples=[sample.clone() for sample in samples], labels=torch.tensor([0, 0, 1, 1]),
        sequence_lengths=[None, None], mask=torch.ones((4, 2), dtype=torch.bool),
    )


def check_execution_equivalence() -> None:
    """Check all six UCI-HAR Owner/Cut paths against unsplit AdamW execution."""
    for channels, cut in ((6, 0), (6, 1), (6, 2), (3, 0), (3, 1), (3, 2)):
        torch.manual_seed(17 + channels)
        initial = {name: create_encoder("uci_har", "temporal_conv_gru", [channels, 16]).state_dict() for name in ("owner", "helper")}
        server_state = Stage3Server(2, 0.2, num_slots=2).state_dict()
        samples = [torch.randn(4, channels, 16, generator=torch.Generator().manual_seed(seed)) for seed in (91, 92)]
        plain_clients, plain_server, plain_optimizer = _branch(copy.deepcopy(initial), copy.deepcopy(server_state), channels)
        d2d_clients, d2d_server, d2d_optimizer = _branch(copy.deepcopy(initial), copy.deepcopy(server_state), channels)
        torch.manual_seed(404)
        plain = split_learning_step(plain_server, plain_optimizer, plain_clients, _weak(samples), None, 5.0, group_ids=torch.tensor([0, 1]))
        torch.manual_seed(404)
        offloaded = d2d_split_learning_step(d2d_server, d2d_optimizer, d2d_clients, _weak(samples), None, 5.0, D2DExecutionPlan("owner", "helper", cut), group_ids=torch.tensor([0, 1]))
        if plain is None or offloaded is None or plain.loss != offloaded.split.loss or not torch.equal(plain.logits, offloaded.split.logits):
            raise AssertionError(f"numerical split mismatch for channels={channels}, cut={cut}")
        for client_id in plain_clients:
            _equal(plain_clients[client_id].encoder.state_dict(), d2d_clients[client_id].encoder.state_dict())
            _equal(plain_clients[client_id].optimizer.state_dict(), d2d_clients[client_id].optimizer.state_dict())
        _equal(plain_server.state_dict(), d2d_server.state_dict())
        _equal(plain_optimizer.state_dict(), d2d_optimizer.state_dict())
        trace = offloaded.trace
        if trace.activation_bytes != trace.cut_gradient_bytes or trace.suffix_state_bytes != trace.suffix_parameter_gradient_bytes + trace.suffix_buffer_bytes:
            raise AssertionError(f"D2D byte accounting mismatch for channels={channels}, cut={cut}")


def check_clock_invariants() -> None:
    stages = [StageCost(0, "prefix", 1, 1, 4, 8, 16, 2), StageCost(1, "suffix", 1, 1, 4, 8, 32, 6)]
    if suffix_state_bytes(stages, 0) != 128 + 32 + 6 or suffix_gradient_return_bytes(stages, 0, 3) != (3 * 8 + 32 + 6 + 128, 32, 6):
        raise AssertionError("state, buffer, gradient, or protocol bytes are incomplete")
    expensive = [StageCost(0, "prefix", 1e6, 1e6, 64, 64, 1), StageCost(1, "suffix", 2e6, 2e6, 64, 64, 1e12)]
    ids = ["slow", "fast", "other"]
    base = assign_physical_world(ids, 101, load_config(), dataset="validation")
    world = replace(base, frequency_hz={"slow": 3e8, "fast": 2e9, "other": 1.5e9}, positions_m={"slow": (1000, 0), "fast": (1001, 0), "other": (1002, 0)}, client_server_distance_m={"slow": 1000, "fast": 1001, "other": 1002}, d2d_edges=(("fast", "slow"), ("other", "slow"), ("fast", "other")))
    _sync, _bars, plans, stats = plan_scheduled_help(ids, {name: expensive for name in ids}, {name: 4 for name in ids}, world, 1)
    if plans or stats.accepted_pairs:
        raise AssertionError("clock accepted a collaboration that cannot reduce the complete round")


def main() -> int:
    check_execution_equivalence()
    check_clock_invariants()
    print("D2D validation passed: 6 execution paths and clock/byte invariants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
