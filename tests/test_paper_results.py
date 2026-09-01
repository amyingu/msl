from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "mytools" / "paper-related" / "summarize_paper_results.py"
SPEC = importlib.util.spec_from_file_location("summarize_paper_results", SCRIPT)
paper = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = paper
SPEC.loader.exec_module(paper)


def test_cli_default_paths():
    args = paper.parse_args([])
    assert args.results_root == Path("results")
    assert args.output_root == Path("mytools/paper-related/paper_results")
    assert args.datasets == list(paper.DATASETS)
    assert args.fusions == list(paper.FUSIONS)
    assert args.fig3_y_axis == "auto"


def test_cli_custom_roots_and_filters():
    args = paper.parse_args(
        [
            "--results-root",
            "custom_results",
            "--output-root",
            "custom_output",
            "--datasets",
            "mhealth",
            "--fusions",
            "attention",
            "--main-discovery-method",
            "auto_kmeans",
        ]
    )
    assert args.results_root == Path("custom_results")
    assert args.output_root == Path("custom_output")
    assert args.datasets == ["mhealth"]
    assert args.fusions == ["attention"]
    assert args.main_discovery_method == "auto_kmeans"


def test_clients_per_round_can_be_global_or_dataset_specific():
    global_args = paper.parse_args(["--clients-per-round", "6"])
    global_ctx = paper.build_context(global_args)
    assert paper.expected_b(global_ctx, "uci_har") == 6
    assert paper.training_run_dir(global_ctx, "uci_har", "repeat_01", "random", "mean").as_posix().endswith(
        "training/uci_har/clients_per_modality_10/B6/repeat_01/random/mean/seed_101"
    )

    dataset_args = paper.parse_args(["--clients-per-round", "uci_har=4", "mhealth=6"])
    dataset_ctx = paper.build_context(dataset_args)
    assert paper.expected_b(dataset_ctx, "uci_har") == 4
    assert paper.expected_b(dataset_ctx, "mhealth") == 6
    assert paper.expected_b(dataset_ctx, "pamap2") == paper.FORMAL["pamap2"]["clients_per_round"]
    assert paper.training_run_dir(dataset_ctx, "mhealth", "fold_01", "ours_isodata", "attention").as_posix().endswith(
        "training/mhealth/clients_per_modality_10/B6/fold_01/ours_isodata/attention/seed_101"
    )


def test_clients_per_round_rejects_mixed_or_invalid_values():
    for argv in [
        ["--clients-per-round", "uci_har=4", "6"],
        ["--clients-per-round", "unknown=4"],
        ["--clients-per-round", "uci_har=0"],
    ]:
        args = paper.parse_args(argv)
        try:
            paper.build_context(args)
        except (paper.argparse.ArgumentTypeError, ValueError):
            pass
        else:
            raise AssertionError(f"invalid clients-per-round accepted: {argv}")


def test_fig3_y_axis_modes():
    rows = [
        {"macro_f1_mean": 0.80, "macro_f1_std": 0.02},
        {"macro_f1_mean": 0.88, "macro_f1_std": 0.01},
    ]
    auto_low, auto_high = paper.fig3_ylim(rows, "auto", 0.1)
    assert 0.0 <= auto_low < 0.78
    assert 0.89 < auto_high <= 1.02
    assert paper.fig3_ylim(rows, "zero_one", 0.1) == (0.0, 1.02)


def test_output_path_safety(tmp_path):
    root = tmp_path / "out"
    inside = root / "tables" / "x.csv"
    paper.assert_under(inside, root)
    try:
        paper.assert_under(tmp_path / "elsewhere" / "x.csv", root)
    except paper.AuditError:
        pass
    else:
        raise AssertionError("path escape should fail")


def test_abs_q_error_and_q_hat_values_order():
    rows = [
        {"dataset": "pamap2", "unit": "fold_01", "method": "isodata", "prior_q_required": False, "true_q": 3, "q_hat": 4, "q_correct": False, "abs_q_error": 1, "ari": 0.1, "nmi": 0.2, "h_acc": 0.3, "exact_partition": False},
        {"dataset": "pamap2", "unit": "fold_02", "method": "isodata", "prior_q_required": False, "true_q": 3, "q_hat": 7, "q_correct": False, "abs_q_error": 4, "ari": 0.3, "nmi": 0.4, "h_acc": 0.5, "exact_partition": False},
    ]
    summary = paper.build_table2_summary(rows)
    row = summary[0]
    assert row["abs_q_error_mean"] == 2.5
    assert row["q_hat_values"] == "4;7"
    assert row["q_hat_std"] == 1.5


def test_population_std():
    assert paper.pstdev([1.0, 3.0]) == 1.0


def test_per_unit_speedup_matching_and_unreached_null():
    rows = [
        {"dataset": "d", "unit": "u1", "fusion": "mean", "condition": "random", "display_method": "RandomSL", "target_ratio": 0.9, "target_reached": True, "first_round": 100, "speedup_vs_random_round": 1.0},
        {"dataset": "d", "unit": "u1", "fusion": "mean", "condition": "ours_isodata", "display_method": "Ours-ISODATA", "target_ratio": 0.9, "target_reached": True, "first_round": 50, "speedup_vs_random_round": 2.0},
        {"dataset": "d", "unit": "u2", "fusion": "mean", "condition": "ours_isodata", "display_method": "Ours-ISODATA", "target_ratio": 0.9, "target_reached": False, "first_round": None, "speedup_vs_random_round": None},
    ]
    summary = paper.build_table4_summary(rows)
    ours = [row for row in summary if row["condition"] == "ours_isodata"][0]
    assert ours["speedup_vs_random_mean"] == 2.0
    assert ours["speedup_valid_pairs"] == 1
    assert ours["n_units"] == 2
    assert ours["n_reached"] == 1


def test_main_discovery_selection_only_changes_view():
    assert paper.display_method("ours_auto_kmeans", "auto_kmeans") == "Ours-Auto-KMeans"
    assert paper.display_method("random", "auto_kmeans") == "RandomSL"
    assert paper.display_method("oracle", "auto_kmeans") == "Oracle-SL"


def test_main_discovery_must_be_in_requested_methods():
    args = paper.parse_args(["--discovery-methods", "isodata", "--main-discovery-method", "auto_kmeans"])
    try:
        paper.build_context(args)
    except paper.AuditError:
        pass
    else:
        raise AssertionError("main discovery method outside requested methods should fail")
