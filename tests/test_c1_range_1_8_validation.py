from unittest.mock import patch

import numpy as np

from experiments.c1_range_1_8_validation import (
    AUTO_SELECTION_RANGE,
    RANGE_1_8,
    auto_kmeans_candidates_1_8,
)


def toy_matrix():
    rng = np.random.default_rng(123)
    return np.vstack(
        [
            rng.normal([-6.0, -0.3], [0.18, 0.11], size=(3, 2)),
            rng.normal([0.4, 5.7], [0.13, 0.17], size=(3, 2)),
            rng.normal([6.2, 0.4], [0.16, 0.12], size=(3, 2)),
            rng.normal([-0.5, -6.1], [0.12, 0.15], size=(3, 2)),
        ]
    ).astype(np.float64)


def test_candidate_k_exactly_1_to_8():
    _, meta, per_k = auto_kmeans_candidates_1_8(toy_matrix(), seed=42)

    assert RANGE_1_8 == tuple(range(1, 9))
    assert [item["K"] for item in per_k] == list(range(1, 9))
    assert meta["candidate_diagnostic_range"] == list(range(1, 9))


def test_k1_silhouette_safely_unavailable():
    _, _, per_k = auto_kmeans_candidates_1_8(toy_matrix(), seed=42)
    k1 = per_k[0]

    assert k1["K"] == 1
    assert k1["silhouette"] is None
    assert k1["silhouette_available"] is False
    assert k1["reason"] == "silhouette undefined for single cluster"


def test_k1_never_passed_into_silhouette_score():
    calls = []

    def fake_silhouette(x, labels):
        calls.append(len(np.unique(labels)))
        return float(len(calls))

    with patch("experiments.c1_range_1_8_validation.silhouette_score", side_effect=fake_silhouette):
        auto_kmeans_candidates_1_8(toy_matrix(), seed=42)

    assert 1 not in calls
    assert calls == list(range(2, 9))


def test_vanilla_selection_uses_only_valid_k_ge_2():
    _, meta, per_k = auto_kmeans_candidates_1_8(toy_matrix(), seed=42)
    valid = [item for item in per_k if item["silhouette_available"]]
    expected = max(valid, key=lambda item: (item["silhouette"], -item["K"]))

    assert AUTO_SELECTION_RANGE == tuple(range(2, 9))
    assert meta["selection_valid_silhouette_range"] == list(range(2, 9))
    assert meta["selected_k"] == expected["K"]
    assert meta["selected_k"] != 1


def test_k6_k7_k8_actually_evaluated():
    _, _, per_k = auto_kmeans_candidates_1_8(toy_matrix(), seed=42)
    high_k = {item["K"]: item for item in per_k if item["K"] in {6, 7, 8}}

    assert set(high_k) == {6, 7, 8}
    assert all(item["silhouette_available"] for item in high_k.values())
    assert all(item["inertia"] is not None for item in high_k.values())


def test_true_q_not_used_in_selection_metadata():
    _, meta, _ = auto_kmeans_candidates_1_8(toy_matrix(), seed=42)

    assert meta["uses_true_Q"] is False
    assert meta["uses_modality_labels"] is False
    assert "true_Q" not in meta


def test_deterministic_output():
    labels_a, meta_a, per_k_a = auto_kmeans_candidates_1_8(toy_matrix(), seed=7)
    labels_b, meta_b, per_k_b = auto_kmeans_candidates_1_8(toy_matrix(), seed=7)

    assert np.array_equal(labels_a, labels_b)
    assert meta_a["selected_k"] == meta_b["selected_k"]
    assert [item["silhouette"] for item in per_k_a] == [item["silhouette"] for item in per_k_b]
