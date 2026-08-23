import numpy as np

from experiments.c1_encoder_only_sanity import (
    SIMPLE_ISODATA_PARAMS,
    aggregate,
    fingerprint_metadata,
    run_kmeans_q,
    run_simple_isodata,
)


def _three_cluster_features():
    centers = np.asarray([[-5.0, -5.0, 1.0, 0.0], [5.0, -5.0, 0.0, 1.0], [0.0, 5.0, 1.0, 1.0]], dtype=np.float32)
    rows = []
    for center in centers:
        for offset in [(-0.1, 0.0, 0.02, 0.0), (0.1, 0.0, 0.0, 0.02), (0.0, 0.1, -0.02, 0.0), (0.0, -0.1, 0.0, -0.02)]:
            rows.append(center + np.asarray(offset, dtype=np.float32))
    return np.asarray(rows, dtype=np.float32)


def test_fingerprint_metadata_freezes_encoder_only_contract():
    x = np.ones((3, 256), dtype=np.float32)
    meta = fingerprint_metadata(x, {"encoder_hidden_dim": 128}, ["a", "b", "c"])

    assert meta["fingerprint_type"] == "encoder_activation_mean_std"
    assert meta["fixed_dim"] is True
    assert meta["fingerprint_dim"] == 256
    assert meta["uses_signal_statistics"] is False
    assert meta["uses_padding"] is False
    assert meta["uses_input_dimension_hint"] is False
    assert meta["uses_hidden_modality_id"] is False
    assert meta["uses_true_Q"] is False


def test_kmeans_q_uses_known_k_only_as_separability_diagnostic():
    labels, metadata = run_kmeans_q(_three_cluster_features(), true_q=3, seed=42)

    assert len(set(labels.tolist())) == 3
    assert metadata["uses_true_Q_as_K"] is True
    assert metadata["uses_true_labels"] is False
    assert metadata["standardize"] is True


def test_simple_isodata_has_frozen_dataset_independent_parameters():
    first, first_meta = run_simple_isodata(_three_cluster_features(), seed=1)
    second, second_meta = run_simple_isodata(_three_cluster_features(), seed=999)

    assert first.tolist() == second.tolist()
    assert len(set(first.tolist())) == 3
    assert first_meta["parameters"] == SIMPLE_ISODATA_PARAMS
    assert second_meta["uses_true_Q"] is False
    assert second_meta["uses_ari_nmi_selection"] is False
    assert second_meta["uses_multi_seed_consensus"] is False


def test_c1_aggregate_reports_per_dataset_method_metrics():
    rows = [
        {"dataset": "uci_har", "method": "kmeans_q", "status": "success", "Q_hat": 2, "Q_hat_equals_Q": True, "ARI": 1.0, "NMI": 1.0, "hungarian_ACC": 1.0, "abs_Q_error": 0},
        {"dataset": "uci_har", "method": "kmeans_q", "status": "success", "Q_hat": 2, "Q_hat_equals_Q": True, "ARI": 0.5, "NMI": 0.25, "hungarian_ACC": 0.75, "abs_Q_error": 0},
    ]

    summary = aggregate(rows)["uci_har_kmeans_q"]

    assert summary["count"] == 2
    assert summary["Q_hat_values"] == [2, 2]
    assert summary["Q_hat_equals_Q_rate"] == 1.0
    assert summary["ARI_mean"] == 0.75
