from pathlib import Path

import numpy as np

from experiments.c1_dataset_specific_isodata_calibration import (
    SIMPLE_ISODATA_PARAMS,
    Unit,
    build_parameter_grid,
    outer_splits,
    select_parameter,
    simple_params,
)


def unit(dataset="iemocap", fold=1, seed=42, offset=0.0):
    x = np.asarray(
        [
            [0.0 + offset, 0.1],
            [0.2 + offset, -0.1],
            [2.0 + offset, 2.1],
            [2.2 + offset, 1.9],
        ],
        dtype=np.float32,
    )
    true = np.asarray([0, 0, 1, 1], dtype=int)
    return Unit(dataset, fold, seed, Path(f"/tmp/{dataset}_{fold}_{seed}.npy"), x, true)


def test_parameter_grid_is_regular_and_geometry_based():
    units = [unit(fold=1, offset=0.0), unit(fold=2, offset=0.4)]
    grid, definition = build_parameter_grid(units, grid_size=4)

    split_values = definition["split_std_threshold"]["values"]
    merge_values = definition["merge_center_distance_threshold"]["values"]
    assert len(grid) == 16
    assert len(split_values) == 4
    assert len(merge_values) == 4
    assert np.allclose(np.diff(split_values), np.diff(split_values)[0])
    assert np.allclose(np.diff(merge_values), np.diff(merge_values)[0])
    assert "development-only standardized fingerprint geometry" in definition["construction_rule"]


def test_simple_params_only_changes_allowed_thresholds():
    params = simple_params(0.7, 1.2)

    changed = {key for key, value in params.items() if SIMPLE_ISODATA_PARAMS[key] != value}
    assert changed == {"split_std_threshold", "merge_center_distance_threshold"}
    assert params["initial_clusters"] == 1
    assert params["q_max"] == 8
    assert params["min_cluster_size"] == 2
    assert params["max_iter"] == 20


def test_outer_splits_exclude_heldout_fold():
    units = [unit(fold=fold) for fold in (1, 2, 3)]
    splits = outer_splits(units)

    assert len(splits) == 3
    for heldout, dev, protocol in splits:
        assert heldout.key not in {item.key for item in dev}
        assert len(dev) == 2
        assert protocol == "leave-one-formal-fold-out nested calibration"


def test_uci_protocol_is_leave_one_formal_seed_out_training_side():
    units = [unit(dataset="uci_har", fold=None, seed=seed) for seed in (42, 123, 2025)]
    splits = outer_splits(units)

    for heldout, dev, protocol in splits:
        assert heldout.key not in {item.key for item in dev}
        assert "official-training-side" in protocol


def test_selection_tie_break_order_is_prefixed():
    rows = [
        {
            "grid_i": 0,
            "grid_j": 0,
            "split_std_threshold": 0.5,
            "merge_center_distance_threshold": 0.5,
            "mean_exact_partition": 1.0,
            "mean_q_accuracy": 1.0,
            "mean_ARI": 0.9,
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
            "split_std_threshold": 1.0,
            "merge_center_distance_threshold": 0.5,
            "mean_exact_partition": 0.5,
            "mean_q_accuracy": 1.0,
            "mean_ARI": 1.0,
        },
    ]

    selected = select_parameter(rows)

    assert selected["grid_i"] == 0
    assert selected["grid_j"] == 0
    assert selected["mean_ARI"] == 0.9
