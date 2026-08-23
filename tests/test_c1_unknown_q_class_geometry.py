import inspect

import numpy as np

from experiments.c1_unknown_q_class_geometry import (
    AUTO_KMEANS_CANDIDATE_KS,
    GMM_BIC_CANDIDATE_KS,
    GMM_BIC_N_INIT,
    METHODS,
    SIMPLE_ISODATA_PARAMS,
    UNKNOWN_Q_METHODS,
    _method_contract_audit,
    _protocol_payload,
    aggregate,
    preprocess_fingerprint,
    run_adaptive_common_space,
    run_auto_kmeans_common_space,
    run_gmm_bic_common_space,
    run_kmeans_q_common_space,
    run_simple_isodata_common_space,
    run_unknown_q_method,
)


def _four_cluster_fingerprint():
    centers = np.asarray(
        [
            [-8.0, -8.0, 0.0],
            [-8.0, 8.0, 0.5],
            [8.0, -8.0, 1.0],
            [8.0, 8.0, 1.5],
        ],
        dtype=np.float32,
    )
    rows = []
    for center in centers:
        for offset in [
            (-0.12, 0.0, 0.01),
            (0.0, 0.12, -0.01),
            (0.12, -0.12, 0.02),
            (0.05, 0.05, -0.02),
            (-0.05, -0.05, 0.0),
        ]:
            rows.append(center + np.asarray(offset, dtype=np.float32))
    return np.asarray(rows, dtype=np.float32)


def test_all_methods_are_declared_to_read_same_frozen_artifact():
    audit = _method_contract_audit()

    assert audit["status"] == "passed"
    assert tuple(audit["methods"]) == METHODS
    for method, meta in audit["methods"].items():
        assert meta["reads_same_frozen_fingerprint_artifact"] is True
        assert meta["input_fingerprint"] == "class_centroid_distance"
        assert meta["uses_common_feature_wise_standardization"] is True


def test_unknown_q_methods_do_not_accept_or_select_with_truth():
    signature = inspect.signature(run_unknown_q_method)

    forbidden = {
        "true_q",
        "true_Q",
        "true_labels",
        "hidden_modality_id",
        "hidden_modality_name",
        "ari",
        "nmi",
        "acc",
    }
    assert forbidden.isdisjoint(signature.parameters)

    protocol = _protocol_payload()
    for method in UNKNOWN_Q_METHODS:
        meta = protocol["methods"][method]
        assert meta["unknown_Q_method"] is True
        assert meta["uses_true_Q"] is False


def test_kmeans_q_is_the_only_true_q_diagnostic():
    signature = inspect.signature(run_kmeans_q_common_space)
    audit = _method_contract_audit()

    assert "true_q" in signature.parameters
    assert audit["methods"]["kmeans_q"]["uses_true_Q_for_model_selection"] is True
    for method in UNKNOWN_Q_METHODS:
        assert audit["methods"][method]["uses_true_Q_for_model_selection"] is False


def test_simple_isodata_parameters_are_dataset_independent():
    first, first_meta = run_simple_isodata_common_space(preprocess_fingerprint(_four_cluster_fingerprint())[0])
    second, second_meta = run_simple_isodata_common_space(preprocess_fingerprint(_four_cluster_fingerprint() * 2.0)[0])

    assert first_meta["parameters"] == SIMPLE_ISODATA_PARAMS
    assert second_meta["parameters"] == SIMPLE_ISODATA_PARAMS
    assert first_meta["uses_true_Q"] is False
    assert second_meta["uses_hidden_modality_id"] is False
    assert len(np.unique(first)) >= 1
    assert len(np.unique(second)) >= 1


def test_adaptive_common_space_uses_no_pca_or_extra_filtering():
    x, preprocessing = preprocess_fingerprint(_four_cluster_fingerprint())
    labels, meta = run_adaptive_common_space(x, seed=42)

    assert preprocessing["pca"] is False
    assert preprocessing["extra_feature_filtering"] is False
    assert meta["preprocessing"]["pca_enabled"] is False
    assert meta["preprocessing"]["extra_feature_filtering"] is False
    assert meta["preprocessing"]["clustering_space_shape"] == [20, 3]
    assert meta["uses_true_Q"] is False
    assert meta["uses_true_labels"] is False
    assert meta["uses_hidden_modality_id"] is False
    assert meta["uses_hidden_modality_name"] is False
    assert meta["uses_pca"] is False
    assert len(labels) == 20


def test_auto_kmeans_candidate_set_exactly_2_3_4_5():
    x, _ = preprocess_fingerprint(_four_cluster_fingerprint())
    labels, meta = run_auto_kmeans_common_space(x, seed=7)

    assert AUTO_KMEANS_CANDIDATE_KS == (2, 3, 4, 5)
    assert meta["candidate_ks"] == [2, 3, 4, 5]
    assert [row["k"] for row in meta["candidates"]] == [2, 3, 4, 5]
    assert meta["selection_metric"] == "silhouette"
    assert meta["uses_true_Q"] is False
    assert meta["selected_k"] == len(np.unique(labels))


def test_gmm_bic_candidate_set_exactly_2_3_4_5_and_n_init_10():
    x, _ = preprocess_fingerprint(_four_cluster_fingerprint())
    labels, meta = run_gmm_bic_common_space(x, seed=7)

    assert GMM_BIC_CANDIDATE_KS == (2, 3, 4, 5)
    assert GMM_BIC_N_INIT >= 10
    assert meta["candidate_ks"] == [2, 3, 4, 5]
    assert [row["k"] for row in meta["candidates"]] == [2, 3, 4, 5]
    assert meta["selection_metric"] == "BIC"
    assert meta["uses_true_Q"] is False
    assert meta["n_init"] >= 10
    assert meta["selected_k"] == len(np.unique(labels))


def test_metrics_truth_is_represented_as_post_clustering_only_in_protocol():
    protocol = _protocol_payload()
    assert "after clustering" in protocol["truth_usage"]
    for method in UNKNOWN_Q_METHODS:
        assert protocol["methods"][method]["uses_true_Q"] is False


def test_aggregate_verdict_selects_simplest_successful_unknown_q_method():
    rows = []
    for method in METHODS:
        for dataset in ["uci_har", "mhealth"]:
            rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "status": "success",
                    "abs_Q_error": 0,
                    "ARI": 1.0,
                    "NMI": 1.0,
                    "Hungarian_ACC": 1.0,
                    "exact_partition": True,
                    "runtime_seconds": 0.1,
                }
            )

    summary = aggregate(rows)

    assert summary["verdict"]["simple_isodata_sufficient"] is True
    assert summary["verdict"]["adaptive_needed"] is False
    assert summary["verdict"]["simplest_successful_unknown_q_method"] == "simple_isodata"
