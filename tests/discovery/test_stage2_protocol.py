from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from MSL.config.paths import development_search_root, discovery_unit_root, partition_unit_root
from MSL.discovery import FORMAL_METHODS
from MSL.discovery.clustering.auto_kmeans import run_auto_kmeans
from MSL.discovery.clustering.gmm_bic import run_gmm_bic
from MSL.discovery.clustering.isodata import ISODATAParams, apply_merge, cluster_stats, run_isodata
from MSL.discovery.clustering.kmeans import run_fixed_kmeans
from MSL.discovery.fingerprints import class_centroid_distance, class_pair_columns, standardize_fingerprints, write_fingerprint_csv
from MSL.discovery.metrics import discovery_metrics, hungarian_acc
from MSL.discovery.pretrain import BASE_SEED, PRETRAIN_CONFIGS, set_client_seed
from MSL.discovery.search.isodata import build_grid, local_8_neighbor_stability, stratified_development_indices
from MSL.discovery.stage2 import discover
import MSL.discovery.visualization as visualization
from MSL.models.encoders import LATENT_DIM, create_encoder


def _load_search_runner():
    path = Path(__file__).resolve().parents[2] / "tools" / "discovery" / "search_isodata.py"
    spec = importlib.util.spec_from_file_location("search_isodata_runner", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_encoder_output_shape_and_sequence_lengths_path():
    model = create_encoder("iemocap", "gru", [7, 11])
    x = torch.randn(4, 7, 11)
    lengths = torch.tensor([7, 5, 3, 1])
    out = model(x, lengths)
    assert tuple(out.shape) == (4, LATENT_DIM)


def test_temporal_encoder_alias_for_current_stage1_payload():
    model = create_encoder("pamap2", "time_series", [9, 200])
    out = model(torch.randn(2, 9, 200))
    assert tuple(out.shape) == (2, 128)


def test_deterministic_client_seed_controls_numpy_and_torch():
    first = set_client_seed(3)
    np_first = np.random.rand(3)
    torch_first = torch.rand(3)
    second = set_client_seed(3)
    assert first == second == BASE_SEED + 3
    assert np.allclose(np_first, np.random.rand(3))
    assert torch.allclose(torch_first, torch.rand(3))


def test_pretrain_configs_are_formal_fixed_values():
    assert PRETRAIN_CONFIGS["uci_har"].epochs == 5
    assert PRETRAIN_CONFIGS["pamap2"].lr == 3e-4
    assert PRETRAIN_CONFIGS["iemocap"].batch_size == 32


def test_class_centroid_distance_dimension_and_order():
    z = np.array([[0.0], [2.0], [5.0], [9.0]], dtype=np.float32)
    labels = np.array([0, 1, 2, 3])
    fp = class_centroid_distance(z, labels, 4)
    assert class_pair_columns(4) == ["d_0_1", "d_0_2", "d_0_3", "d_1_2", "d_1_3", "d_2_3"]
    assert fp.tolist() == [2.0, 5.0, 9.0, 3.0, 7.0, 4.0]


def test_missing_class_fail_fast():
    with pytest.raises(ValueError, match="missing formal classes"):
        class_centroid_distance(np.ones((3, 2), dtype=np.float32), np.array([0, 0, 1]), 3)


def test_standardization_is_finite_with_constant_feature():
    x = np.array([[1.0, 3.0], [2.0, 3.0], [3.0, 3.0]], dtype=np.float32)
    z, stats = standardize_fingerprints(x)
    assert np.isfinite(z).all()
    assert np.allclose(z[:, 1], 0.0)
    assert stats["std"][1] == 1.0


def test_fixed_kmeans_returns_requested_k():
    x = np.array([[-2.0], [-1.8], [0.0], [0.1], [2.0], [2.2]], dtype=np.float32)
    labels, meta = run_fixed_kmeans(x, 3)
    assert len(np.unique(labels)) == 3
    assert meta["selected_k"] == 3


def test_auto_kmeans_tie_selects_smaller_k(monkeypatch):
    import MSL.discovery.clustering.auto_kmeans as module

    class FakeKMeans:
        def __init__(self, n_clusters, random_state, n_init):
            self.n_clusters = n_clusters

        def fit_predict(self, x):
            return np.arange(len(x)) % self.n_clusters

    monkeypatch.setattr(module, "KMeans", FakeKMeans)
    monkeypatch.setattr(module, "silhouette_score", lambda x, labels: 0.5)
    labels, meta = run_auto_kmeans(np.ones((9, 2), dtype=np.float32), candidate_k=(2, 3, 4))
    assert meta["selected_k"] == 2
    assert len(labels) == 9


def test_gmm_bic_selects_lower_q_on_bic_tie(monkeypatch):
    import MSL.discovery.clustering.gmm_bic as module

    class FakeGMM:
        def __init__(self, n_components, covariance_type, n_init, random_state):
            self.n_components = n_components

        def fit_predict(self, x):
            return np.arange(len(x)) % self.n_components

        def bic(self, x):
            return 10.0

    monkeypatch.setattr(module, "GaussianMixture", FakeGMM)
    _, meta = run_gmm_bic(np.ones((9, 2), dtype=np.float32), candidate_q=(2, 3, 4))
    assert meta["selected_q"] == 2


def test_isodata_initial_q1_bootstrap_split_and_qmax():
    x = np.array([[-3.0], [-2.7], [-2.5], [2.5], [2.7], [3.0]], dtype=np.float32)
    labels, meta = run_isodata(x, ISODATAParams(split_std_threshold=0.01, merge_center_distance_threshold=0.0, q_max=2))
    assert meta["trace"][0] == {"iteration": 0, "q": 1, "event": "initial_q_1"}
    assert any(item["split"]["accepted"] for item in meta["trace"][1:])
    assert len(np.unique(labels)) <= 2


def test_isodata_merge_pmax_and_no_multi_merge_same_phase():
    x = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2]], dtype=np.float32)
    labels = np.array([0, 0, 1, 1, 2, 2])
    stats, _ = cluster_stats(x, labels)
    out, info = apply_merge(labels, stats, ISODATAParams(1.0, 10.0, p_max=1))
    assert info["accepted"]
    assert len(info["accepted_merges"]) == 1
    assert len(np.unique(out)) == 2


def test_hungarian_and_exact_partition_permutation_invariance():
    truth = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([2, 2, 0, 0, 1, 1])
    metrics = discovery_metrics(truth, pred)
    assert hungarian_acc(truth, pred) == 1.0
    assert metrics["exact_partition"] is True
    assert metrics["q_correct"] is True


def test_assignments_schema_and_path_layout(tmp_path: Path):
    results_root = tmp_path / "results"
    part = partition_unit_root(results_root, "pamap2", 10, "fold_01")
    train = part / "train_clients"
    train.mkdir(parents=True)
    for idx, truth in enumerate([0, 0, 1, 1, 2, 2]):
        torch.save(
            {
                "client_id": f"client_{idx:03d}",
                "hidden_modality_id": truth,
                "samples": torch.randn(2, 1, 8),
                "labels": torch.tensor([0, 1]),
                "encoder_type": "time_series",
                "input_shape": [1, 8],
            },
            train / f"client_{idx:03d}.pt",
        )
    (part / "dataset_partition.json").write_text(json.dumps({"num_classes": 12}), encoding="utf-8")
    fp_root = discovery_unit_root(results_root, "pamap2", 10, "fold_01") / "fingerprints"
    x = np.array([[-3.0], [-2.8], [0.0], [0.1], [3.0], [3.1]], dtype=np.float32)
    write_fingerprint_csv(fp_root / "standardized.csv", [f"client_{i:03d}" for i in range(6)], x, 2)
    out = discover("pamap2", 10, "fold_01", "kmeans_3", results_root)
    rows = list(csv.DictReader((out / "assignments.csv").open(newline="", encoding="utf-8")))
    assert rows
    assert set(rows[0]) == {"client_id", "pred_cluster"}
    payload = json.loads((out / "discovery.json").read_text(encoding="utf-8"))
    assert payload["true_q"] == 3
    assert payload["method"] == "kmeans_3"


def test_visualization_uses_discrete_legends_and_keeps_titles(monkeypatch, tmp_path: Path):
    calls = []

    def fake_save(path, coords, labels, legend_names, title):
        calls.append(
            {
                "path": path.name,
                "labels": None if labels is None else np.asarray(labels).tolist(),
                "legend_names": dict(legend_names),
                "title": title,
            }
        )

    monkeypatch.setattr(visualization, "_save_discrete", fake_save)
    coords = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.5]], dtype=np.float32)
    visualization.save_before_clustering(tmp_path, coords, np.array([0, 1, 1]), {0: "acc", 1: "gyro"})
    visualization.save_after_clustering(tmp_path, coords, np.array([2, 2, 5]), "auto_kmeans")

    assert calls[0]["path"] == "before_clustering.png"
    assert calls[0]["title"] == "Before clustering"
    assert calls[0]["legend_names"] == {0: "acc", 1: "gyro"}
    assert calls[2]["path"] == "after_clustering.png"
    assert calls[2]["title"] == "auto_kmeans clusters"
    assert calls[2]["legend_names"] == {2: "Cluster 2", 5: "Cluster 5"}


def test_development_search_grid_and_stratified_subset_reproducibility():
    labels = np.array([0] * 10 + [1] * 10 + [2] * 10)
    first = stratified_development_indices(labels, 0.5, 42)
    second = stratified_development_indices(labels, 0.5, 42)
    assert np.array_equal(first, second)
    assert [int(np.sum(labels[first] == k)) for k in (0, 1, 2)] == [5, 5, 5]
    grid = build_grid([np.random.default_rng(0).normal(size=(15, 6)).astype(np.float32)])
    assert len(grid) == 81
    assert development_search_root("pamap2").as_posix() == "local/development/discovery_search/pamap2"


def _stability_rows(exact_values: dict[tuple[int, int], float]) -> list[dict]:
    return [
        {
            "split_std_threshold": float(i),
            "merge_center_distance_threshold": float(j),
            "exact_partition_rate": float(value),
            "q_accuracy": 0.0,
            "mean_ari": 0.0,
            "neighborhood_stability": 0.0,
        }
        for (i, j), value in sorted(exact_values.items())
    ]


def test_local_8_neighbor_stability_all_success_neighbors():
    rows = _stability_rows({(i, j): 1.0 for i in range(3) for j in range(3)})
    assert local_8_neighbor_stability(rows, 1.0, 1.0) == 1.0


def test_local_8_neighbor_stability_all_failure_neighbors_does_not_reward_stable_failure():
    rows = _stability_rows({(i, j): 0.0 for i in range(3) for j in range(3)})
    assert local_8_neighbor_stability(rows, 1.0, 1.0) == 0.0


def test_local_8_neighbor_stability_averages_neighbor_exact_rates_only():
    rows = _stability_rows(
        {
            (0, 0): 1.0,
            (0, 1): 1.0,
            (0, 2): 0.0,
            (1, 0): 0.0,
            (1, 1): 0.0,
            (1, 2): 1.0,
            (2, 0): 1.0,
            (2, 1): 0.0,
            (2, 2): 0.0,
        }
    )
    assert local_8_neighbor_stability(rows, 1.0, 1.0) == 0.5


def test_local_8_neighbor_stability_boundary_uses_only_existing_neighbors():
    rows = _stability_rows({(0, 0): 0.0, (0, 1): 1.0, (1, 0): 0.0, (1, 1): 1.0})
    assert local_8_neighbor_stability(rows, 0.0, 0.0) == pytest.approx(2.0 / 3.0)


def test_isodata_search_selection_ranking_order_uses_stability_as_fourth_key():
    rows = [
        {
            "split_std_threshold": 0.1,
            "merge_center_distance_threshold": 0.1,
            "exact_partition_rate": 1.0,
            "q_accuracy": 1.0,
            "mean_ari": 0.8,
            "neighborhood_stability": 1.0,
        },
        {
            "split_std_threshold": 0.2,
            "merge_center_distance_threshold": 0.1,
            "exact_partition_rate": 1.0,
            "q_accuracy": 1.0,
            "mean_ari": 0.9,
            "neighborhood_stability": 0.0,
        },
        {
            "split_std_threshold": 0.3,
            "merge_center_distance_threshold": 0.1,
            "exact_partition_rate": 0.0,
            "q_accuracy": 1.0,
            "mean_ari": 1.0,
            "neighborhood_stability": 1.0,
        },
    ]
    selected = max(
        rows,
        key=lambda row: (
            row["exact_partition_rate"],
            row["q_accuracy"],
            row["mean_ari"],
            row["neighborhood_stability"],
            -row["split_std_threshold"],
            -row["merge_center_distance_threshold"],
        ),
    )
    assert selected["split_std_threshold"] == 0.2


def test_formal_runtime_does_not_import_development_search():
    import inspect
    import MSL.discovery.stage2 as stage2

    source = inspect.getsource(stage2)
    assert "MSL.discovery.search" not in source
    assert set(FORMAL_METHODS) == {"isodata", "kmeans_2", "kmeans_3", "kmeans_4", "kmeans_5", "auto_kmeans", "gmm_bic"}


def test_isodata_search_runner_formal_unit_resolution():
    runner = _load_search_runner()
    assert len(runner.formal_units("uci_har")) == 5
    assert len(runner.formal_units("mhealth")) == 5
    assert len(runner.formal_units("pamap2")) == 8
    assert len(runner.formal_units("iemocap")) == 5
    assert runner.formal_units("uci_har")[0] == "repeat_01"
    assert runner.formal_units("pamap2")[-1] == "fold_08"


def _write_runner_unit(results_root: Path, dataset: str, unit: str, clients_per_modality: int, client_ids: list[str]) -> None:
    fp_root = discovery_unit_root(results_root, dataset, clients_per_modality, unit) / "fingerprints"
    matrix = np.arange(len(client_ids) * 3, dtype=np.float32).reshape(len(client_ids), 3)
    write_fingerprint_csv(fp_root / "standardized.csv", client_ids, matrix, 3)
    train_root = partition_unit_root(results_root, dataset, clients_per_modality, unit) / "train_clients"
    train_root.mkdir(parents=True, exist_ok=True)
    for index, client_id in enumerate(client_ids):
        torch.save({"client_id": client_id, "hidden_modality_id": index % 2}, train_root / f"{client_id}.pt")


def test_isodata_search_runner_missing_fingerprint_unit_fail_fast(tmp_path: Path):
    runner = _load_search_runner()
    _write_runner_unit(tmp_path, "uci_har", "repeat_01", 10, ["client_000", "client_001"])
    with pytest.raises(FileNotFoundError, match="repeat_02"):
        runner.load_search_inputs("uci_har", 10, tmp_path)


def test_isodata_search_runner_aligns_truth_by_client_id(tmp_path: Path):
    runner = _load_search_runner()
    for unit in runner.formal_units("uci_har"):
        _write_runner_unit(tmp_path, "uci_har", unit, 10, ["client_001", "client_000"])
    matrices, labels = runner.load_search_inputs("uci_har", 10, tmp_path)
    assert len(matrices) == 5
    assert [item.tolist() for item in labels] == [[0, 1]] * 5


def test_isodata_search_runner_mismatched_client_sets_fail_fast(tmp_path: Path):
    runner = _load_search_runner()
    for unit in runner.formal_units("uci_har"):
        _write_runner_unit(tmp_path, "uci_har", unit, 10, ["client_000", "client_001"])
    bad = partition_unit_root(tmp_path, "uci_har", 10, "repeat_03") / "train_clients" / "client_001.pt"
    bad.unlink()
    torch.save({"client_id": "client_999", "hidden_modality_id": 1}, bad)
    with pytest.raises(ValueError, match="Client ID mismatch"):
        runner.load_search_inputs("uci_har", 10, tmp_path)


def test_isodata_search_runner_calls_existing_search_api(monkeypatch, tmp_path: Path, capsys):
    runner = _load_search_runner()
    for unit in runner.formal_units("uci_har"):
        _write_runner_unit(tmp_path, "uci_har", unit, 10, ["client_000", "client_001"])

    calls = {}

    def fake_search(dataset, unit_matrices, unit_hidden_labels):
        calls["dataset"] = dataset
        calls["num_units"] = len(unit_matrices)
        calls["labels"] = [item.tolist() for item in unit_hidden_labels]
        return {"selected_split_std_threshold": 0.1, "selected_merge_center_distance_threshold": 0.2}

    monkeypatch.setattr(runner, "search_isodata_thresholds", fake_search)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "search_isodata.py",
            "--dataset",
            "uci_har",
            "--clients-per-modality",
            "10",
            "--results-root",
            str(tmp_path),
        ],
    )
    runner.main()
    assert calls == {"dataset": "uci_har", "num_units": 5, "labels": [[0, 1]] * 5}
    assert "local/development/discovery_search/uci_har" in capsys.readouterr().out
