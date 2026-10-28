from dataclasses import replace

import torch

from msl.d2d.config import load_config
from msl.d2d.formal import plan_scheduled_help
from msl.d2d.frozen_world import assign_physical_world
from msl.d2d.costs import StageCost
from msl.baselines.load_balance.allocation import assign_n_k, interleaved_targets, token_coverage
from msl.d2d.stages import legal_cuts, run_all_stages
from msl.models.encoders import create_encoder


def test_interleaved_prefix_class_counts_differ_by_at_most_one():
    labels = interleaved_targets([0, 1, 2], 64)
    assert len(labels) == 64
    prefix = labels[:12]
    counts = [prefix.count(c) for c in (0, 1, 2)]
    assert max(counts) - min(counts) <= 1


def test_assign_n_k_strongest_keeps_full_batch():
    n = assign_n_k({"a": 0.4e9, "b": 2e9}, ["a", "b"], 64, n_min=6)
    assert n["b"] == 64
    assert 6 <= n["a"] < 64


def test_token_coverage_between_zero_and_one():
    cov = token_coverage(64, {"a": 16, "b": 64})
    assert 0.5 < cov < 1.0


def test_legal_cut_is_not_before_first_stage():
    enc = create_encoder("uci_har", "temporal_conv_gru", [3, 128])
    cuts = legal_cuts(enc)
    assert min(cuts) == 0
    assert max(cuts) < 4


def test_stages_match_encoder_in_eval():
    enc = create_encoder("uci_har", "temporal_conv_gru", [3, 128])
    enc.eval()
    x = torch.randn(4, 3, 128)
    assert torch.allclose(enc(x), run_all_stages(enc, x, None), atol=1e-5, rtol=1e-5)


def test_greedy_allows_scheduled_cross_cluster_helper():
    stages = [
        StageCost(0, "conv", 1e6, 1e6, 1000, 1000, 100),
        StageCost(1, "gru", 9e6, 9e6, 2000, 2000, 1000),
        StageCost(2, "pool", 1e5, 1e5, 512, 512, 50),
        StageCost(3, "proj", 1e4, 1e4, 512, 512, 20),
    ]
    selected = ["slow", "fast"]
    freq = {"slow": 4e8, "fast": 2e9}
    stages_of = {"slow": stages, "fast": stages}
    base = assign_physical_world(selected, 101, load_config(), dataset="toy")
    world = replace(
        base,
        frequency_hz=freq,
        positions_m={"slow": (1000.0, 0.0), "fast": (1001.0, 0.0)},
        client_server_distance_m={"slow": 1000.0, "fast": 1001.0},
        d2d_edges=(("fast", "slow"),),
    )
    t, _bars, plans, stats = plan_scheduled_help(
        selected,
        stages_of,
        {"slow": 64, "fast": 64},
        world,
        1,
    )
    assert t > 0 and plans and plans[0].helper_id == "fast"
    assert stats.accepted_pairs == 1
