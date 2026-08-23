import inspect

import numpy as np

from MSL.discovery.isodata import (
    CanonicalISODATAParams,
    ClusterStats,
    apply_best_split,
    apply_merge_phase,
    assignment_update_phase,
    canonical_isodata,
    compute_cluster_stats,
    eligible_split_stats,
    merge_candidates,
    merge_phase_allowed,
    split_centers,
    split_phase_allowed,
    weighted_merge_centroid,
)


def _stat(cluster_id, size, centroid, delta_j, sigma):
    sigma = np.asarray(sigma, dtype=float)
    return ClusterStats(
        cluster_id=cluster_id,
        size=size,
        centroid=np.asarray(centroid, dtype=float),
        delta_j=delta_j,
        sigma=sigma,
        sigma_max=float(np.max(sigma)),
        sigma_max_index=int(np.argmax(sigma)),
    )


def _same_partition(left, right):
    left = np.asarray(left)
    right = np.asarray(right)
    return np.array_equal(left[:, None] == left[None, :], right[:, None] == right[None, :])


def test_delta_j_calculation_correct():
    x = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 0.0], [14.0, 0.0]])
    labels = np.array([0, 0, 1, 1])
    stats, global_delta = compute_cluster_stats(x, labels)
    assert np.isclose(stats[0].delta_j, 1.0)
    assert np.isclose(stats[1].delta_j, 2.0)
    assert np.isclose(global_delta, 1.5)


def test_global_delta_weighted_calculation_correct():
    x = np.array([[0.0], [2.0], [4.0], [100.0], [104.0]])
    labels = np.array([0, 0, 0, 1, 1])
    stats, global_delta = compute_cluster_stats(x, labels)
    expected = (3 * stats[0].delta_j + 2 * stats[1].delta_j) / 5
    assert np.isclose(global_delta, expected)
    assert not np.isclose(global_delta, np.mean([stats[0].delta_j, stats[1].delta_j]))


def test_split_requires_std_dispersion_and_size_guards():
    params = CanonicalISODATAParams(min_cluster_size=2, split_std_threshold=0.8)
    good = _stat(0, 6, [0.0], 2.0, [1.0])
    low_std = _stat(1, 6, [0.0], 2.0, [0.7])
    small = _stat(2, 5, [0.0], 2.0, [1.0])
    low_delta = _stat(3, 6, [0.0], 1.0, [1.0])
    out = eligible_split_stats([good, low_std, small, low_delta], 1.5, params)
    assert [item["eligible"] for item in out] == [True, False, False, False]
    assert out[0]["std_guard"] and out[0]["size_guard"] and out[0]["dispersion_guard"]


def test_canonical_center_plus_minus_std_perturbation_correct():
    stat = _stat(0, 6, [1.0, 2.0], 2.0, [4.0, 1.0])
    plus, minus = split_centers(stat, gamma=0.5)
    np.testing.assert_allclose(plus, [3.0, 2.0])
    np.testing.assert_allclose(minus, [-1.0, 2.0])


def test_split_followed_by_reassignment():
    x = np.array([[-3.0], [-2.8], [-2.6], [2.6], [2.8], [3.0], [10.0], [10.2]])
    labels = np.array([0, 0, 0, 0, 0, 0, 1, 1])
    params = CanonicalISODATAParams(initial_clusters=2, min_cluster_size=2, split_std_threshold=0.5, q_max=4)
    labels, stats, global_delta = assignment_update_phase(x, labels, params.min_cluster_size)
    split_labels, split_info = apply_best_split(x, labels, stats, global_delta, params)
    assert split_info["accepted"]
    reassigned, reassigned_stats, _ = assignment_update_phase(x, split_labels, params.min_cluster_size)
    assert len(np.unique(reassigned)) == 3
    assert sorted(stat.size for stat in reassigned_stats) == [2, 3, 3]


def test_merge_pair_sorting_correct():
    stats = [_stat(0, 2, [0.0], 0.0, [0.0]), _stat(1, 2, [1.0], 0.0, [0.0]), _stat(2, 2, [3.0], 0.0, [0.0])]
    distances = [item["distance"] for item in merge_candidates(stats, threshold=4.0)]
    assert distances == sorted(distances)
    assert np.allclose(distances, [1.0, 2.0, 3.0])


def test_p_max_enforced():
    labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    stats = [_stat(i, 2, [float(i) * 0.1], 0.0, [0.0]) for i in range(4)]
    params = CanonicalISODATAParams(p_max=1, merge_center_distance_threshold=1.0)
    _, info = apply_merge_phase(labels, stats, params)
    assert len(info["accepted_merges"]) == 1


def test_same_cluster_cannot_merge_twice_in_one_phase():
    labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    stats = [_stat(i, 2, [float(i) * 0.1], 0.0, [0.0]) for i in range(4)]
    params = CanonicalISODATAParams(p_max=3, merge_center_distance_threshold=1.0)
    _, info = apply_merge_phase(labels, stats, params)
    seen = []
    for item in info["accepted_merges"]:
        seen.extend([item["cluster_i"], item["cluster_j"]])
    assert len(seen) == len(set(seen))


def test_weighted_merge_centroid_correct():
    left = _stat(0, 2, [0.0, 0.0], 0.0, [0.0, 0.0])
    right = _stat(1, 6, [8.0, 4.0], 0.0, [0.0, 0.0])
    np.testing.assert_allclose(weighted_merge_centroid(left, right), [6.0, 3.0])


def test_merge_followed_by_reassignment():
    x = np.array([[0.0], [0.1], [0.2], [4.0], [4.1]])
    labels = np.array([0, 0, 1, 2, 2])
    params = CanonicalISODATAParams(min_cluster_size=1, merge_center_distance_threshold=0.5, p_max=1)
    labels, stats, _ = assignment_update_phase(x, labels, params.min_cluster_size)
    merged, info = apply_merge_phase(labels, stats, params)
    assert info["accepted"]
    reassigned, _, _ = assignment_update_phase(x, merged, params.min_cluster_size)
    assert len(np.unique(reassigned)) == 2


def test_deterministic_output():
    x = np.array([[-4.0], [-3.8], [-3.6], [0.0], [0.2], [0.4], [4.0], [4.2], [4.4]])
    params = CanonicalISODATAParams(initial_clusters=2, max_iter=6, split_std_threshold=0.3, merge_center_distance_threshold=0.1)
    labels_a, meta_a = canonical_isodata(x, params)
    labels_b, meta_b = canonical_isodata(x, params)
    assert _same_partition(labels_a, labels_b)
    assert meta_a["estimated_Q"] == meta_b["estimated_Q"]
    assert sorted(meta_a["final_cluster_sizes"].values()) == sorted(meta_b["final_cluster_sizes"].values())


def test_q_max_only_safety_cap():
    x = np.array([[-4.0], [-3.8], [-3.6], [0.0], [0.2], [0.4], [4.0], [4.2], [4.4]])
    params = CanonicalISODATAParams(initial_clusters=2, q_max=2, max_iter=3, split_std_threshold=0.1, merge_center_distance_threshold=0.01)
    labels, meta = canonical_isodata(x, params)
    assert len(np.unique(labels)) <= 2
    assert meta["hit_q_max"]
    assert all(not step["split"].get("accepted", False) for step in meta["trace"])


def test_true_q_not_accepted_as_clustering_argument():
    signature = inspect.signature(canonical_isodata)
    assert "true_Q" not in signature.parameters
    assert "true_q" not in signature.parameters


def test_modality_labels_not_accepted():
    signature = inspect.signature(canonical_isodata)
    for forbidden in ("modality_labels", "modalities", "y_modality", "true_labels"):
        assert forbidden not in signature.parameters


def test_split_merge_phase_scheduler_behaves_as_designed():
    params = CanonicalISODATAParams(q_max=4, schedule="alternate_split_merge")
    assert split_phase_allowed(1, 2, params)
    assert not merge_phase_allowed(1, 2, params)
    assert not split_phase_allowed(2, 2, params)
    assert merge_phase_allowed(2, 2, params)
    assert not split_phase_allowed(3, 4, params)
    assert merge_phase_allowed(3, 4, params)


def test_synthetic_multimodal_case_recovers_multiple_clusters_without_true_q():
    x = np.array(
        [
            [-6.0],
            [-5.8],
            [-5.6],
            [-1.0],
            [-0.8],
            [-0.6],
            [3.0],
            [3.2],
            [3.4],
            [7.0],
            [7.2],
            [7.4],
        ]
    )
    params = CanonicalISODATAParams(
        initial_clusters=2,
        min_cluster_size=2,
        max_iter=6,
        q_max=8,
        split_std_threshold=0.2,
        merge_center_distance_threshold=0.05,
        split_gamma=0.5,
        p_max=1,
    )
    labels, meta = canonical_isodata(x, params)
    assert len(np.unique(labels)) >= 3
    assert not meta["uses_true_Q"]
    assert not meta["uses_modality_labels"]


def test_initial_one_cluster_bootstrap_can_split_without_true_q():
    x = np.array([[-3.0], [-2.8], [-2.6], [3.0], [3.2], [3.4]])
    params = CanonicalISODATAParams(
        initial_clusters=1,
        min_cluster_size=2,
        max_iter=2,
        q_max=4,
        split_std_threshold=0.2,
        merge_center_distance_threshold=0.01,
        bootstrap_min_clusters=2,
    )
    labels, meta = canonical_isodata(x, params)
    assert len(np.unique(labels)) == 2
    assert meta["trace"][0]["split"]["candidates"][0]["bootstrap_cluster_count_guard"]
    assert not meta["uses_true_Q"]
