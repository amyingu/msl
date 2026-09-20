import torch

from msl.d2d.latency import LinkRates, StageCost
from msl.d2d.load_balancing import assign_n_k, interleaved_targets, token_coverage
from msl.d2d.policies import greedy_d2d
from msl.d2d.stages import legal_cuts, run_all_stages
from msl.encoders import create_encoder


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


def test_greedy_requires_unscheduled_faster_same_cluster_helper():
    stages = [
        StageCost(0, "conv", 1e6, 1e6, 1000, 1000, 100),
        StageCost(1, "gru", 9e6, 9e6, 2000, 2000, 1000),
        StageCost(2, "pool", 1e5, 1e5, 512, 512, 50),
        StageCost(3, "proj", 1e4, 1e4, 512, 512, 20),
    ]
    link = LinkRates(1e9, 1e9, 1e9, 0.0, 1.0, "test")
    selected = ["slow"]
    freq = {"slow": 4e8, "fast": 2e9}
    groups = {"slow": 0, "fast": 0}
    n_of = {"slow": 64}
    smash = {"slow": 512}
    grad = {"slow": 512}
    stages_of = {"slow": stages, "fast": stages}
    t, plans = greedy_d2d(
        selected, ["slow", "fast"], groups, stages_of, freq, n_of, smash, grad, link, 2.0, 1
    )
    accepted = [p for p in plans if p.accepted]
    assert accepted and accepted[0].helper_id == "fast"
    t2, plans2 = greedy_d2d(
        ["slow", "fast"],
        ["slow", "fast"],
        groups,
        stages_of,
        {"slow": 4e8, "fast": 2e9},
        {"slow": 64, "fast": 64},
        {"slow": 512, "fast": 512},
        {"slow": 512, "fast": 512},
        link,
        2.0,
        1,
    )
    assert not any(p.accepted for p in plans2)
