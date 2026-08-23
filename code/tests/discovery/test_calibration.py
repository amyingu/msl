import json

import numpy as np

from experiments.discovery.calibrate_isodata import (
    Unit,
    build_parameter_grid,
    frozen_params,
    select_parameter,
    structural_parameter_metadata,
    write_dry_run_aggregate,
)


def _unit(name, values, labels):
    return Unit(
        dataset="synthetic",
        fold=1,
        seed=42,
        fp_path=None,
        x=np.asarray(values, dtype=np.float32),
        true=np.asarray(labels, dtype=int),
    )


def test_frozen_structural_parameters_match_protocol():
    params = frozen_params(split=0.7, merge=1.2)
    assert params.initial_clusters == 1
    assert params.bootstrap_min_clusters == 2
    assert params.min_cluster_size == 2
    assert params.max_iter == 20
    assert params.q_max == 8
    assert params.split_std_threshold == 0.7
    assert params.merge_center_distance_threshold == 1.2


def test_only_two_scale_sensitive_parameters_are_calibrated():
    meta = structural_parameter_metadata()
    assert meta["calibrated_parameters"] == ["split_std_threshold", "merge_center_distance_threshold"]
    assert meta["bootstrap_is_true_q_hint"] is False
    assert meta["bootstrap_is_universal_multimodal_lower_bound"] is True
    assert meta["q_max_role"] == "safety_cap_only"


def test_grid_definition_uses_unlabeled_geometry_and_regular_resolution():
    units = [
        _unit("a", [[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]], [0, 0, 1]),
        _unit("b", [[0.0, 1.0], [2.0, 1.0], [6.0, 1.0]], [1, 1, 0]),
    ]
    grid, definition = build_parameter_grid(units, grid_size=4)
    assert len(grid) == 16
    assert definition["labels_used_for_grid_construction"] is False
    assert len(definition["split_std_threshold"]["values"]) == 4
    assert len(definition["merge_center_distance_threshold"]["values"]) == 4
    assert sorted({row["grid_i"] for row in grid}) == [0, 1, 2, 3]
    assert sorted({row["grid_j"] for row in grid}) == [0, 1, 2, 3]


def test_selection_criterion_and_deterministic_lexicographic_tiebreak():
    rows = [
        {
            "grid_i": 0,
            "grid_j": 0,
            "split_std_threshold": 0.4,
            "merge_center_distance_threshold": 0.9,
            "mean_exact_partition": 1.0,
            "mean_q_accuracy": 1.0,
            "mean_ARI": 0.8,
        },
        {
            "grid_i": 0,
            "grid_j": 1,
            "split_std_threshold": 0.5,
            "merge_center_distance_threshold": 1.0,
            "mean_exact_partition": 1.0,
            "mean_q_accuracy": 1.0,
            "mean_ARI": 0.8,
        },
        {
            "grid_i": 1,
            "grid_j": 0,
            "split_std_threshold": 0.6,
            "merge_center_distance_threshold": 0.8,
            "mean_exact_partition": 0.5,
            "mean_q_accuracy": 1.0,
            "mean_ARI": 1.0,
        },
    ]
    selected = select_parameter(rows)
    assert selected["split_std_threshold"] == 0.4
    assert selected["merge_center_distance_threshold"] == 0.9


def test_dry_run_aggregate_records_leakage_and_no_formal_grid(tmp_path):
    payloads = [
        {
            "dataset": "uci_har",
            "example_grid_definition": {
                "grid_size": 2,
                "grid_points": 4,
                "labels_used_for_grid_construction": False,
            },
        }
    ]
    summary = write_dry_run_aggregate(tmp_path, payloads)
    assert summary["formal_grid_not_executed"] is True
    leakage = json.loads((tmp_path / "paper" / "discovery" / "isodata_calibration_dry_run" / "leakage_audit.json").read_text())
    assert leakage["status"] == "passed"
    assert leakage["heldout_labels_used_for_calibration"] is False
    assert leakage["bootstrap_is_true_q_hint"] is False
