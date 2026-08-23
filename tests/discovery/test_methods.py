import inspect

import numpy as np

from experiments.discovery.evaluate import aggregate, main as discovery_evaluate_main
from MSL.discovery import run_auto_kmeans, run_gmm_bic
from MSL.discovery.config import AUTO_KMEANS_CANDIDATE_KS, DISCOVERY_METHODS


def _four_cluster_fingerprints():
    centers = np.asarray(
        [
            [-8.0, -8.0],
            [-8.0, 8.0],
            [8.0, -8.0],
            [8.0, 8.0],
        ],
        dtype=np.float32,
    )
    rows = []
    for center in centers:
        for offset in [(-0.15, 0.0), (0.0, 0.15), (0.15, -0.15), (0.08, 0.08), (-0.08, -0.08)]:
            rows.append(center + np.asarray(offset, dtype=np.float32))
    return np.asarray(rows, dtype=np.float32)


def test_auto_kmeans_candidate_search_and_metadata():
    labels, metadata = run_auto_kmeans(_four_cluster_fingerprints(), seed=11)

    assert metadata["candidate_ks"] == list(AUTO_KMEANS_CANDIDATE_KS)
    assert metadata["selection_metric"] == "silhouette"
    assert metadata["tie_break"] == "smaller_k"
    assert metadata["selected_Q_hat"] == len(set(labels.tolist()))
    assert metadata["selected_k"] == 4
    assert [row["k"] for row in metadata["candidates"]] == list(range(1, 9))
    assert metadata["candidates"][0]["k"] == 1
    assert metadata["candidates"][0]["silhouette"] is None
    assert metadata["candidates"][0]["status"] == "skipped"


def test_auto_kmeans_has_no_true_q_dependency_and_is_deterministic():
    signature = inspect.signature(run_auto_kmeans)
    assert "true_q" not in signature.parameters
    assert "true_modality" not in signature.parameters

    x = _four_cluster_fingerprints()
    first, first_meta = run_auto_kmeans(x, seed=19)
    second, second_meta = run_auto_kmeans(x, seed=19)

    assert first.tolist() == second.tolist()
    assert first_meta["selected_k"] == second_meta["selected_k"]


def test_gmm_bic_candidate_search_and_metadata():
    labels, metadata = run_gmm_bic(_four_cluster_fingerprints(), seed=11)

    assert metadata["candidate_ks"] == list(range(1, 9))
    assert metadata["selection_metric"] == "bic"
    assert metadata["tie_break"] == "smaller_k"
    assert metadata["selected_Q_hat"] == len(set(labels.tolist()))
    assert metadata["selected_k"] == 4
    assert [row["k"] for row in metadata["candidates"]] == list(range(1, 9))
    assert metadata["candidates"][0]["status"] == "skipped"
    assert all(isinstance(row["bic"], float) for row in metadata["candidates"] if row["status"] == "success")


def test_gmm_bic_has_no_true_q_dependency_and_is_deterministic():
    signature = inspect.signature(run_gmm_bic)
    assert "true_q" not in signature.parameters
    assert "true_modality" not in signature.parameters

    x = _four_cluster_fingerprints()
    first, first_meta = run_gmm_bic(x, seed=23)
    second, second_meta = run_gmm_bic(x, seed=23)

    assert first.tolist() == second.tolist()
    assert first_meta["selected_k"] == second_meta["selected_k"]


def test_discovery_registry_and_runner_support_new_methods():
    assert DISCOVERY_METHODS == (
        "isodata",
        "auto_kmeans",
        "gmm_bic",
        "kmeans_2",
        "kmeans_3",
        "kmeans_4",
        "kmeans_5",
    )
    payload = discovery_evaluate_main(["--dataset", "mhealth", "--dry-run"])
    assert tuple(payload["allowed_methods"]) == DISCOVERY_METHODS
    assert set(payload["paths"]["mhealth"]) == set(DISCOVERY_METHODS)
    assert payload["paths"]["mhealth"]["auto_kmeans"]["implementation_source"].endswith("src/MSL/discovery/auto_kmeans.py")
    assert payload["paths"]["mhealth"]["gmm_bic"]["implementation_source"].endswith("src/MSL/discovery/gmm_bic.py")


def test_discovery_aggregation_table_ii_fields_keep_per_run_q():
    rows = [
        {
            "dataset": "mhealth",
            "fold": 1,
            "seed": 42,
            "method": "auto_kmeans",
            "status": "success",
            "estimated_Q": 4,
            "abs_Q_error": 0,
            "ARI": 1.0,
            "NMI": 1.0,
            "hungarian_ACC": 1.0,
        },
        {
            "dataset": "mhealth",
            "fold": 2,
            "seed": 42,
            "method": "auto_kmeans",
            "status": "success",
            "estimated_Q": 3,
            "abs_Q_error": 1,
            "ARI": 0.5,
            "NMI": 0.6,
            "hungarian_ACC": 0.7,
        },
    ]

    summary = aggregate(rows)["mhealth_auto_kmeans"]

    assert summary["estimated_Q_values"] == [4, 3]
    assert summary["estimated_Q_mean"] == 3.5
    assert summary["abs_Q_error_mean"] == 0.5
    assert summary["ARI_mean"] == 0.75
    assert summary["NMI_mean"] == 0.8
    assert summary["hungarian_ACC_mean"] == 0.85
