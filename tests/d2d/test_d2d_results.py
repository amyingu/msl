import json

from openpyxl import load_workbook

from msl.d2d.formal import POLICIES, POLICY_LABELS, _mean_sample_std
from msl.d2d.server_profile import _budget_channel_configs
from msl.results.d2d import _broken_axis_limits, _round_time_rows, export_multiplier


def test_forward_sync_broken_axis_uses_largest_scale_gap():
    limits = _broken_axis_limits({"small": [0.03, 0.05], "large": [1.8, 4.9]})
    assert limits is not None
    lower, upper = limits
    assert lower[0] == 0.0
    assert 0.05 < lower[1] < upper[0] < 1.8
    assert upper[1] > 4.9
    assert _broken_axis_limits({"same_scale": [1.0, 1.5, 2.0]}) is None


def test_round_time_rows_summarize_complete_trace(tmp_path):
    policies = tuple(POLICIES)
    trace_dir = tmp_path / "uci_har" / "M1" / "traces"
    trace_dir.mkdir(parents=True)
    with (trace_dir / "seed_101.jsonl").open("w") as handle:
        for round_index in (1, 2):
            for policy_index, policy in enumerate(policies):
                handle.write(
                    json.dumps(
                        {
                            "policy": policy,
                            "round_s": 2 + round_index + policy_index,
                            "multiplier": 1,
                            "q_hat": 2,
                            "budget": 2,
                        }
                    )
                    + "\n"
                )
    rows = _round_time_rows(tmp_path, "uci_har", 1)
    assert len(rows) == 4
    first = next(row for row in rows if row["policy"] == "ours_no_d2d")
    assert first["round_time_mean_s"] == 3.5
    assert first["round_time_std_s"] is None
    assert first["observations"] == 2
    assert first["seeds"] == 1
    assert first["rounds_per_seed"] == 2
    assert all(row["ours_d2d_round_reduction_pct"] < 0.0 for row in rows)


def test_seed_summary_uses_sample_sd_and_singleton_is_missing():
    mean, sample_sd = _mean_sample_std([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert sample_sd == 1.0
    assert _mean_sample_std([2.0]) == (2.0, None)
    assert _mean_sample_std([]) == (None, None)


def test_budget_channel_configs_cover_rotating_extra_modality():
    configs = _budget_channel_configs([40, 384, 768], 4)
    assert {sum(row) for row in configs} == {1232, 1576, 1960}
    assert _budget_channel_configs([40, 384, 768], 6) == [[40, 40, 384, 384, 768, 768]]


def test_d2d_export_is_multiplier_scoped_and_one_table_per_workbook(tmp_path):
    trace_root = tmp_path / "traces"
    source = trace_root / "uci_har" / "M1"
    (source / "traces").mkdir(parents=True)
    convergence = {
        policy: [
            {"round": 0, "time_mean_s": 0.0, "time_std_s": 0.0, "macro_f1_mean": 0.1, "macro_f1_std": 0.0},
            {"round": 200, "time_mean_s": 2.0, "time_std_s": 0.1, "macro_f1_mean": 0.7, "macro_f1_std": 0.01},
        ]
        for policy in POLICIES
    }
    per_seed = {
        str(seed): {
            "policies": {
                policy: {"points": [{"round": 0, "time_s": 0.0, "macro_f1": 0.1}, {"round": 200, "time_s": 2.0, "macro_f1": 0.7}]}
                for policy in POLICIES
            }
        }
        for seed in (101, 202, 303)
    }
    summary = {
        "dataset": "uci_har",
        "multiplier": 1,
        "q_hat": 2,
        "budget": 2,
        "time_to_target": [
            {"policy": policy, "label": POLICY_LABELS[policy], "target": target, "hits": 3, "total": 3, "time_mean_s": 1.0, "time_std_s": 0.1}
            for policy in POLICIES
            for target in (0.60, 0.75, 0.90)
        ],
        "convergence": convergence,
        "forward_sync": [
            {"policy": policy, "label": POLICY_LABELS[policy], "mean_s": 1.0, "std_s": 0.1, "p95_s": 1.1, "max_s": 1.2, "seeds": 3, "distribution_observations": 3}
            for policy in POLICIES
        ],
        "d2d_systems": {
            "per_seed": [
                {
                    "seed": seed,
                    "edges": 1,
                    "mean_node_degree": 1.0,
                    "reachable_pair_ratio": 1.0,
                    "rounds_with_legal_helper": 1,
                    "rounds_with_legal_helper_ratio": 1.0,
                    "accepted_pairs": 1,
                    "reachable_candidates_evaluated": 1,
                    "accepted_offload_rate": 1.0,
                    "helper_utilization": 1.0,
                    "rejected_no_edge": 0,
                }
                for seed in (101, 202, 303)
            ]
        },
        "per_seed": per_seed,
    }
    (source / "summary.json").write_text(json.dumps(summary))
    for seed in (101, 202, 303):
        with (source / "traces" / f"seed_{seed}.jsonl").open("w") as handle:
            for policy in POLICIES:
                arrival = 10.0 if policy == "hdc" else 1.0
                row = {
                    "dataset": "uci_har",
                    "seed": seed,
                    "round": 1,
                    "policy": policy,
                    "multiplier": 1,
                    "q_hat": 2,
                    "budget": 2,
                    "selected": ["c0", "c1"],
                    "forward_sync_s": arrival,
                    "round_s": arrival + 0.5,
                    "forward_bars": {
                        client: {"arrival_seconds": arrival, "compute_seconds": 0.7, "communication_seconds": 0.3, "helper_id": None, "cut": None}
                        for client in ("c0", "c1")
                    },
                }
                handle.write(json.dumps(row) + "\n")
    output = tmp_path / "output"
    export_multiplier(trace_root, output, "uci_har", 1)
    dest = output / "uci_har" / "M1"
    assert {path.name for path in dest.glob("*.xlsx")} == {
        "time_to_target.xlsx",
        "convergence_round.xlsx",
        "final_metrics.xlsx",
        "forward_sync_summary.xlsx",
        "forward_sync_clients.xlsx",
        "round_time_comparison.xlsx",
        "round_time_by_seed.xlsx",
        "final_metrics_summary.xlsx",
        "d2d_systems_by_seed.xlsx",
    }
    for path in dest.glob("*.xlsx"):
        assert load_workbook(path, read_only=True).sheetnames == ["data"]
    assert (dest / "figures/macro_f1_vs_round.pdf").is_file()
    assert (dest / "figures/macro_f1_vs_time.pdf").is_file()
    assert (dest / "figures/forward_sync_clients.pdf").is_file()
    assert (dest / "figures/round_time_comparison.pdf").is_file()
