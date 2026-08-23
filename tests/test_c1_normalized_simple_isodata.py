import inspect

import numpy as np

from experiments.c1_normalized_simple_isodata import (
    _merge_proposals,
    _split_candidates,
    normalized_simple_isodata,
)


def coclustering(labels):
    labels = np.asarray(labels)
    return labels[:, None] == labels[None, :]


def test_clearly_separated_groups_split():
    x = np.asarray(
        [
            [-10.0, -10.0],
            [-10.2, -9.8],
            [-9.8, -10.1],
            [-10.1, -10.2],
            [10.0, -10.0],
            [10.2, -9.9],
            [9.9, -10.2],
            [10.1, -9.8],
            [-10.0, 10.0],
            [-10.2, 9.9],
            [-9.9, 10.2],
            [-10.1, 9.8],
            [10.0, 10.0],
            [10.2, 10.1],
            [9.8, 9.9],
            [10.1, 9.8],
        ],
        dtype=np.float64,
    )
    labels = np.zeros(len(x), dtype=int)
    proposals = _split_candidates(x, labels, seed=7, min_cluster_size=2)

    assert proposals[0]["accepted"] is True
    assert proposals[0]["center_distance"] > proposals[0]["child_radius_sum"]


def test_compact_group_artificially_divided_is_merged_or_rejected():
    x = np.asarray(
        [
            [-0.2, 0.0],
            [-0.1, 0.1],
            [0.1, -0.1],
            [0.0, 0.2],
            [0.15, 0.0],
            [-0.15, -0.05],
        ],
        dtype=np.float64,
    )
    labels = np.asarray([0, 0, 0, 1, 1, 1], dtype=int)
    proposals = _merge_proposals(x, labels)

    assert proposals[0]["accepted"] is True
    assert proposals[0]["center_distance"] <= proposals[0]["radius_sum"]


def test_deterministic_memberships():
    rng = np.random.default_rng(0)
    x = np.vstack(
        [
            rng.normal([-5.0, 0.0], 0.08, size=(6, 2)),
            rng.normal([5.0, 0.0], 0.08, size=(6, 2)),
            rng.normal([0.0, 5.0], 0.08, size=(6, 2)),
        ]
    )

    labels_a, meta_a = normalized_simple_isodata(x, seed=11)
    labels_b, meta_b = normalized_simple_isodata(x, seed=11)

    assert np.array_equal(labels_a, labels_b)
    assert meta_a["final_cluster_sizes"] == meta_b["final_cluster_sizes"]


def test_scale_invariance_positive_scalar():
    x = np.asarray(
        [
            [-4.0, 0.0],
            [-4.2, 0.1],
            [-3.9, -0.1],
            [0.0, 4.0],
            [0.1, 4.2],
            [-0.1, 3.9],
            [4.0, 0.0],
            [4.2, -0.1],
            [3.9, 0.1],
        ],
        dtype=np.float64,
    )

    labels_a, _ = normalized_simple_isodata(x, seed=13)
    labels_b, _ = normalized_simple_isodata(x * 9.5, seed=13)

    assert np.array_equal(coclustering(labels_a), coclustering(labels_b))


def test_no_true_q_input():
    params = inspect.signature(normalized_simple_isodata).parameters

    assert "true_q" not in params
    assert "true_Q" not in params


def test_no_modality_label_input():
    params = inspect.signature(normalized_simple_isodata).parameters

    forbidden = {"modality_labels", "hidden_modality_id", "y_true", "true_labels"}
    assert forbidden.isdisjoint(params)


def test_min_cluster_size_blocks_split():
    x = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    labels = np.zeros(len(x), dtype=int)

    proposals = _split_candidates(x, labels, seed=5, min_cluster_size=2)

    assert proposals == [
        {
            "cluster_id": 0,
            "parent_size": 3,
            "eligible_size": False,
            "accepted": False,
            "reason": "size_below_2_min_cluster_size",
        }
    ]


def test_zero_radius_safe_merge_handling():
    x = np.asarray([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    labels = np.asarray([0, 0, 1, 1], dtype=int)

    proposals = _merge_proposals(x, labels)
    out, metadata = normalized_simple_isodata(x, seed=17)

    assert proposals[0]["accepted"] is True
    assert proposals[0]["normalized_separation"] == 0.0
    assert len(np.unique(out)) == 1
    assert metadata["hit_max_iter"] is False
