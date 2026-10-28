from dataclasses import replace

import torch

from msl.d2d.config import load_config
from msl.d2d.costs import StageCost
from msl.d2d.formal import plan_scheduled_help, suffix_gradient_return_bytes, suffix_state_bytes
from msl.d2d.frozen_world import assign_physical_world
from msl.d2d.offload import (
    make_helper_replica,
    suffix_gradient_bytes,
    suffix_modules,
    suffix_state_bytes as tensor_suffix_state_bytes,
)
from msl.models.encoders import create_encoder


def test_suffix_state_and_gradient_byte_accounting_matches_actual_tensors():
    encoder = create_encoder("uci_har", "temporal_conv_gru", [3, 128])
    cut = 0
    expected_state = sum(
        value.numel() * value.element_size()
        for module in suffix_modules(encoder, cut)
        for value in module.state_dict().values()
    )
    expected_grads = sum(
        parameter.numel() * parameter.element_size()
        for module in suffix_modules(encoder, cut)
        for parameter in module.parameters()
    )
    assert tensor_suffix_state_bytes(encoder, cut) == expected_state
    assert suffix_gradient_bytes(encoder, cut) == expected_grads


def test_helper_receives_current_owner_suffix_before_execution():
    owner = create_encoder("uci_har", "temporal_conv_gru", [3, 128])
    with torch.no_grad():
        next(owner.gru.parameters()).fill_(0.314159)
    helper = make_helper_replica(owner, 0)
    assert all(
        torch.equal(left, right)
        for left, right in zip(owner.gru.state_dict().values(), helper.gru.state_dict().values())
    )


def test_large_required_state_rejects_non_saving_help_and_preserves_single_cpu_assignment():
    # The very large suffix state makes owner->helper preparation dominate any
    # compute reduction. The strict complete-round rule must reject it.
    stages = [
        StageCost(0, "prefix", 1.0e6, 1.0e6, 64.0, 64.0, 1.0),
        StageCost(1, "suffix", 2.0e6, 2.0e6, 64.0, 64.0, 1.0e12),
    ]
    selected = ["slow", "fast", "other"]
    base = assign_physical_world(selected, 101, load_config(), dataset="toy")
    world = replace(
        base,
        frequency_hz={"slow": 3.0e8, "fast": 2.0e9, "other": 1.5e9},
        positions_m={"slow": (1000.0, 0.0), "fast": (1001.0, 0.0), "other": (1002.0, 0.0)},
        client_server_distance_m={"slow": 1000.0, "fast": 1001.0, "other": 1002.0},
        d2d_edges=(("fast", "slow"), ("other", "slow"), ("fast", "other")),
    )
    _sync, _bars, plans, stats = plan_scheduled_help(
        selected, {client_id: stages for client_id in selected}, {client_id: 4 for client_id in selected}, world, 1
    )
    assert plans == []
    assert stats.accepted_pairs == 0


def test_profile_state_and_return_payload_include_headers_and_buffers():
    stages = [
        StageCost(0, "prefix", 1.0, 1.0, 4.0, 8.0, 16.0, 2.0),
        StageCost(1, "suffix", 1.0, 1.0, 4.0, 8.0, 32.0, 6.0),
    ]
    assert suffix_state_bytes(stages, 0) == 128.0 + 32.0 + 6.0
    total, parameters, buffers = suffix_gradient_return_bytes(stages, 0, 3)
    assert (total, parameters, buffers) == (3 * 8.0 + 32.0 + 6.0 + 128.0, 32.0, 6.0)
