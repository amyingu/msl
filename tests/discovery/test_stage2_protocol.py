from __future__ import annotations

import csv
import inspect
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from MSL.config.paths import development_search_root, discovery_unit_root, partition_unit_root
from MSL.config.device import resolve_device
from MSL.discovery import FORMAL_METHODS
from MSL.discovery.clustering.auto_kmeans import run_auto_kmeans
from MSL.discovery.clustering.gmm_bic import run_gmm_bic
from MSL.discovery.clustering import isodata as isodata_module
from MSL.discovery.clustering.isodata import FROZEN_ISODATA_THRESHOLDS, ISODATAParams, apply_best_split, apply_merge, cluster_stats, frozen_params_for_dataset, initial_labels, run_isodata
from MSL.discovery.clustering.kmeans import run_fixed_kmeans
from MSL.discovery.fingerprints import class_centroid_distance, class_pair_columns, standardize_fingerprints, write_fingerprint_csv
from MSL.discovery.metrics import discovery_metrics, hungarian_acc
from MSL.discovery.pretrain import BASE_SEED, PRETRAIN_CONFIGS, set_client_seed
from MSL.discovery.search.isodata import build_grid, deterministic_development_indices, local_8_neighbor_stability, local_26_neighbor_stability, search_isodata_thresholds, stratified_development_indices
from MSL.discovery.stage2 import build_fingerprints, discover
import MSL.discovery.visualization as visualization
from MSL.models.encoders import LATENT_DIM, create_encoder


def _load_search_runner():
    path = Path(__file__).resolve().parents[2] / "tools" / "discovery" / "search_isodata.py"
    spec = importlib.util.spec_from_file_location("search_isodata_runner", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_iemocap_prepare_runner():
    path = Path(__file__).resolve().parents[2] / "tools" / "preprocessing" / "prepare_iemocap.py"
    spec = importlib.util.spec_from_file_location("prepare_iemocap_runner", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_script(path: str):
    script_path = Path(__file__).resolve().parents[2] / path
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_resolve_device_auto_cpu_when_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")


def test_resolve_device_auto_cuda_when_cuda_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("cuda")


def test_resolve_device_explicit_cpu():
    assert resolve_device("cpu") == torch.device("cpu")


def test_resolve_device_cuda_and_gpu_fail_fast_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("cuda")
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("gpu")


def test_resolve_device_gpu_alias_and_cuda_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert resolve_device("gpu") == torch.device("cuda")
    assert resolve_device("cuda:1") == torch.device("cuda:1")


def test_resolve_device_invalid_string_and_cuda_index(monkeypatch):
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(RuntimeError, match="device index 3 is invalid"):
        resolve_device("cuda:3")


def test_iemocap_prepare_cli_device_default_and_values():
    runner = _load_iemocap_prepare_runner()
    assert runner.parse_args([]).device == "auto"
    for value in ("cpu", "cuda", "gpu", "cuda:1"):
        assert runner.parse_args(["--device", value]).device == value


def test_iemocap_prepare_uses_common_device_resolver(monkeypatch, tmp_path: Path):
    import MSL.preprocessing.iemocap as iemocap

    calls = []

    def fake_resolve(value):
        calls.append(value)
        return torch.device("cpu")

    monkeypatch.setattr(iemocap, "resolve_device", fake_resolve)
    raw_root = tmp_path / "IEMOCAP_full_release"
    processed_root = tmp_path / "processed"
    raw_root.mkdir()
    processed_root.mkdir()
    (processed_root / "manifest.json").write_text(json.dumps({"samples": [{"utterance_id": "utt_001"}], "num_samples": 1}), encoding="utf-8")
    out = iemocap.prepare_iemocap(raw_root, processed_root, cache_dir=tmp_path / "cache", steps=(), device="gpu")
    assert out["status"] == "complete"
    assert calls == ["gpu"]


def test_encoder_output_shape_and_sequence_lengths_path():
    model = create_encoder("iemocap", "gru", [7, 11])
    x = torch.randn(4, 7, 11)
    lengths = torch.tensor([7, 5, 3, 1])
    out = model(x, lengths)
    assert tuple(out.shape) == (4, LATENT_DIM)


def test_conv_gru_sequence_output_shape_and_sequence_lengths_path():
    model = create_encoder("iemocap", "conv_gru", [7, 11])
    x = torch.randn(4, 7, 11)
    lengths = torch.tensor([7, 5, 3, 1])
    out = model(x, lengths)
    assert tuple(out.shape) == (4, LATENT_DIM)


@pytest.mark.parametrize("encoder_type", ["gru", "conv_gru"])
def test_variable_length_sequence_padding_tail_does_not_change_output(encoder_type: str):
    torch.manual_seed(7)
    model = create_encoder("iemocap", encoder_type, [8, 11])
    model.eval()
    valid_length = 4
    prefix = torch.randn(1, valid_length, 11)
    zeros_tail = torch.zeros(1, 8 - valid_length, 11)
    noisy_tail = torch.randn(1, 8 - valid_length, 11) * 10.0
    lengths = torch.tensor([valid_length])
    with torch.no_grad():
        out_zero = model(torch.cat([prefix, zeros_tail], dim=1), lengths)
        out_noisy = model(torch.cat([prefix, noisy_tail], dim=1), lengths)
    assert torch.allclose(out_zero, out_noisy, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("encoder_type", ["gru", "conv_gru"])
def test_variable_length_sequence_mixed_lengths_and_backprop(encoder_type: str):
    model = create_encoder("iemocap", encoder_type, [8, 11])
    x = torch.randn(3, 8, 11)
    lengths = torch.tensor([8, 5, 2])
    out = model(x, lengths)
    assert tuple(out.shape) == (3, LATENT_DIM)
    loss = out.pow(2).mean()
    loss.backward()
    assert any(param.grad is not None for param in model.parameters())


@pytest.mark.parametrize("encoder_type", ["gru", "conv_gru"])
def test_variable_length_sequence_none_lengths_path(encoder_type: str):
    model = create_encoder("iemocap", encoder_type, [8, 11])
    out = model(torch.randn(2, 8, 11), None)
    assert tuple(out.shape) == (2, LATENT_DIM)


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


def test_isodata_initial_clusters_two_uses_kmeans2(monkeypatch):
    calls = []

    class FakeKMeans:
        def __init__(self, n_clusters, random_state, n_init):
            calls.append((n_clusters, random_state, n_init))
            self.n_clusters = n_clusters

        def fit_predict(self, x):
            return np.arange(len(x)) % self.n_clusters

    monkeypatch.setattr(isodata_module, "KMeans", FakeKMeans)
    x = np.ones((6, 2), dtype=np.float32)
    labels = initial_labels(x, ISODATAParams(1.0, 0.0))
    assert calls == [(2, 42, 10)]
    assert labels.tolist() == [0, 1, 0, 1, 0, 1]


def test_isodata_qmax_respected():
    x = np.array([[-3.0], [-2.7], [-2.5], [2.5], [2.7], [3.0]], dtype=np.float32)
    labels, meta = run_isodata(x, ISODATAParams(split_std_threshold=0.01, merge_center_distance_threshold=0.0, q_max=2))
    assert len(np.unique(labels)) <= 2
    assert meta["hit_q_max"]


def test_isodata_inactive_merge_phase_after_split_does_not_immediately_stop():
    x = np.array([[-8.0], [-7.0], [-6.0], [0.0], [0.1], [0.2], [8.0], [8.1], [8.2]], dtype=np.float32)
    labels, meta = run_isodata(x, ISODATAParams(split_std_threshold=0.01, merge_center_distance_threshold=0.0))
    assert meta["trace"][1]["phase"] == "split"
    assert meta["trace"][1]["split_accepted"] is True
    assert meta["trace"][2]["phase"] == "merge"
    assert meta["trace"][2]["merge_accepted"] is False
    assert meta["trace"][2]["stop_reason"] is None
    assert meta["trace"][3]["phase"] == "split"
    assert len(np.unique(labels)) == 3


def test_isodata_does_not_accept_truth_or_expected_q_arguments():
    signature = inspect.signature(run_isodata)
    params_fields = ISODATAParams.__dataclass_fields__
    forbidden = {"true_Q", "true_q", "expected_Q", "expected_q", "desired_Q", "desired_q", "modality_labels", "clients_per_modality"}
    assert forbidden.isdisjoint(signature.parameters)
    assert forbidden.isdisjoint(params_fields)


def test_isodata_has_no_equal_size_or_bootstrap_semantics():
    source = inspect.getsource(isodata_module)
    assert "cluster_sizes_uniform" not in source
    assert "bootstrap" not in source
    assert "clients_per_modality" not in source


def test_isodata_initial_kmeans2_synthetic_structure_reaches_above_q2():
    x = np.array(
        [[-9.0], [-8.0], [-7.0], [-6.0], [-5.0], [-4.0], [0.0], [0.1], [0.2], [0.3], [0.4], [0.5], [6.0], [6.1], [6.2], [6.3], [6.4], [6.5]],
        dtype=np.float32,
    )
    labels, _ = run_isodata(x, ISODATAParams(split_std_threshold=0.01, merge_center_distance_threshold=0.0))
    assert len(np.unique(labels)) > 2


def test_isodata_stable_structure_eventually_terminates_before_max_iter():
    x = np.array([[-8.0], [-7.0], [-6.0], [0.0], [0.1], [0.2], [8.0], [8.1], [8.2]], dtype=np.float32)
    _, meta = run_isodata(x, ISODATAParams(split_std_threshold=0.01, merge_center_distance_threshold=0.0, max_iter=20))
    assert meta["convergence"] == "stable_full_cycle_no_structural_operation"
    assert meta["trace"][-1]["iteration"] < 20
    assert meta["trace"][-1]["full_cycle_complete"]
    assert meta["trace"][-1]["cycle_assignment_stable"]
    assert not meta["trace"][-1]["cycle_had_structural_operation"]


def test_isodata_inactive_split_phase_alone_does_not_stop():
    x = np.array([[-4.0], [-3.9], [-3.8], [4.0], [4.1], [4.2]], dtype=np.float32)
    _, meta = run_isodata(x, ISODATAParams(split_std_threshold=99.0, merge_center_distance_threshold=0.0, max_iter=4))
    assert meta["trace"][1]["phase"] == "split"
    assert meta["trace"][1]["split_accepted"] is False
    assert meta["trace"][1]["stop_reason"] is None
    assert meta["trace"][2]["phase"] == "merge"
    assert meta["trace"][2]["stop_reason"] == "stable_full_cycle_no_structural_operation"


def test_isodata_max_iter_remains_hard_bound():
    x = np.array([[-8.0], [-7.0], [-6.0], [0.0], [0.1], [0.2], [8.0], [8.1], [8.2]], dtype=np.float32)
    _, meta = run_isodata(x, ISODATAParams(split_std_threshold=0.01, merge_center_distance_threshold=0.0, max_iter=1))
    assert meta["convergence"] == "max_iter"
    assert meta["trace"][-1]["iteration"] == 1


def test_isodata_stopping_fix_is_deterministic():
    x = np.array([[-8.0], [-7.0], [-6.0], [0.0], [0.1], [0.2], [8.0], [8.1], [8.2]], dtype=np.float32)
    params = ISODATAParams(split_std_threshold=0.01, merge_center_distance_threshold=0.0, max_iter=20)
    first_labels, first_meta = run_isodata(x, params)
    second_labels, second_meta = run_isodata(x, params)
    assert np.array_equal(first_labels, second_labels)
    assert first_meta["trace"] == second_meta["trace"]


def test_isodata_uci_style_balanced_q2_structure_does_not_over_split():
    x = np.array([[-3.0], [-2.9], [-2.8], [-2.7], [-2.6], [-2.5], [3.0], [3.1], [3.2], [3.3], [3.4], [3.5]], dtype=np.float32)
    labels, meta = run_isodata(x, ISODATAParams(split_std_threshold=10.0, merge_center_distance_threshold=0.0, max_iter=20))
    assert len(np.unique(labels)) == 2
    assert meta["convergence"] == "stable_full_cycle_no_structural_operation"
    assert meta["trace"][-1]["iteration"] == 2


def test_isodata_merge_pmax_and_no_multi_merge_same_phase():
    x = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2]], dtype=np.float32)
    labels = np.array([0, 0, 1, 1, 2, 2])
    stats, _ = cluster_stats(x, labels)
    out, info = apply_merge(labels, stats, ISODATAParams(1.0, 10.0, p_max=1))
    assert info["accepted"]
    assert len(info["accepted_merges"]) == 1
    assert len(np.unique(out)) == 2


def test_isodata_split_construction_is_centroid_plus_minus_gamma_sigma():
    x = np.array([[-3.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [3.0, 0.0], [10.0, 0.0], [10.2, 0.0]], dtype=np.float32)
    labels = np.array([0, 0, 0, 0, 1, 1])
    params = ISODATAParams(split_std_threshold=0.1, merge_center_distance_threshold=0.0, min_cluster_size=1, split_gamma=0.5)
    stats, global_delta = cluster_stats(x, labels)
    split_labels, info = apply_best_split(x, labels, stats, global_delta, params)
    assert info["accepted"]
    assert info["split_dimension"] == 0
    assert info["split_gamma"] == 0.5
    assert len(np.unique(split_labels)) == 3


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
    part.mkdir(parents=True)
    (part / "partition.json").write_text(json.dumps({"dataset": "pamap2", "unit": "fold_01", "num_classes": 12, "clients_per_modality": 2, "modalities": [{"modality_id": 0, "modality_name": "a"}, {"modality_id": 1, "modality_name": "b"}, {"modality_id": 2, "modality_name": "c"}], "clients": [{"client_id": f"client_{idx:03d}", "sample_indices": [0, 1]} for idx in range(6)]}), encoding="utf-8")
    (part / "true-modality.csv").write_text("client_id,true_modality_id,true_modality_name\n" + "".join(f"client_{idx:03d},{truth},m{truth}\n" for idx, truth in enumerate([0, 0, 1, 1, 2, 2])), encoding="utf-8")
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


def test_discovery_writes_clustering_outputs_before_truth_posthoc(tmp_path: Path):
    results_root = tmp_path / "results"
    part = partition_unit_root(results_root, "pamap2", 10, "fold_01")
    part.mkdir(parents=True)
    (part / "partition.json").write_text(json.dumps({"dataset": "pamap2", "unit": "fold_01"}), encoding="utf-8")
    fp_root = discovery_unit_root(results_root, "pamap2", 10, "fold_01") / "fingerprints"
    x = np.array([[-3.0], [-2.8], [0.0], [0.1], [3.0], [3.1]], dtype=np.float32)
    client_ids = [f"client_{idx:03d}" for idx in range(6)]
    write_fingerprint_csv(fp_root / "standardized.csv", client_ids, x, 2)

    with pytest.raises(FileNotFoundError, match="true-modality.csv"):
        discover("pamap2", 10, "fold_01", "kmeans_3", results_root)

    method_root = discovery_unit_root(results_root, "pamap2", 10, "fold_01") / "methods" / "kmeans_3"
    rows = list(csv.DictReader((method_root / "assignments.csv").open(newline="", encoding="utf-8")))
    assert {row["client_id"] for row in rows} == set(client_ids)
    assert (method_root / "after_clustering.pdf").exists()
    assert not (method_root / "discovery.json").exists()


def test_build_fingerprints_resolves_auto_once_and_reuses_device(monkeypatch, tmp_path: Path):
    import MSL.discovery.stage2 as stage2

    results_root = tmp_path / "results"
    part = partition_unit_root(results_root, "pamap2", 10, "fold_01")
    part.mkdir(parents=True)
    (part / "partition.json").write_text(json.dumps({"dataset": "pamap2", "unit": "fold_01", "num_classes": 12, "clients_per_modality": 1, "modalities": [{"modality_id": 0, "modality_name": "a", "encoder_type": "time_series", "input_shape": [1, 8]}, {"modality_id": 1, "modality_name": "b", "encoder_type": "time_series", "input_shape": [1, 8]}], "clients": [{"client_id": "client_000", "sample_indices": list(range(12))}, {"client_id": "client_001", "sample_indices": list(range(12))}]}), encoding="utf-8")

    resolved = torch.device("cpu")
    resolve_calls = []
    pretrain_devices = []
    latent_devices = []

    def fake_resolve(value):
        resolve_calls.append(value)
        return resolved

    def fake_pretrain(dataset, client, index, device):
        pretrain_devices.append(device)
        return torch.nn.Identity(), {"client_id": client["client_id"], "loss": 0.0}

    def fake_latent(encoder, client, batch_size, device):
        latent_devices.append(device)
        labels = np.arange(12, dtype=int)
        offset = int(client["client_id"].split("_")[-1])
        z = np.stack([labels.astype(np.float32), labels.astype(np.float32) + offset], axis=1)
        return z, labels

    def fake_checkpoint(dataset, client, encoder):
        return {"client_id": client["client_id"], "state": "pretrained"}

    monkeypatch.setattr(stage2, "resolve_device", fake_resolve)
    monkeypatch.setattr(stage2, "reconstruct_client_payloads", lambda *args: [
        {"client_id": "client_000", "samples": torch.randn(12, 1, 8), "labels": torch.arange(12), "encoder_type": "time_series", "input_shape": [1, 8]},
        {"client_id": "client_001", "samples": torch.randn(12, 1, 8), "labels": torch.arange(12), "encoder_type": "time_series", "input_shape": [1, 8]},
    ])
    monkeypatch.setattr(stage2, "pretrain_client_encoder", fake_pretrain)
    monkeypatch.setattr(stage2, "latent_table", fake_latent)
    monkeypatch.setattr(stage2, "checkpoint_payload", fake_checkpoint)
    monkeypatch.setattr(stage2, "save_before_clustering", lambda *args, **kwargs: None)

    fp_root = build_fingerprints("pamap2", 10, "fold_01", results_root)
    assert resolve_calls == ["auto"]
    assert pretrain_devices == [resolved, resolved]
    assert latent_devices == [resolved, resolved]
    assert not (fp_root / "fingerprints.json").exists()
    assert sorted(path.name for path in (fp_root / "client_encoders").glob("*.pt")) == ["client_000.pt", "client_001.pt"]
    assert torch.load(fp_root / "client_encoders" / "client_000.pt", map_location="cpu", weights_only=True)["state"] == "pretrained"


def test_formal_cli_protocol_has_no_device_argument(monkeypatch):
    scripts = [
        ("experiments/discovery/build_fingerprints.py", ["prog", "--dataset", "pamap2", "--clients-per-modality", "10", "--unit", "fold_01"]),
        (
            "experiments/discovery/discover.py",
            ["prog", "--dataset", "pamap2", "--clients-per-modality", "10", "--unit", "fold_01", "--method", "kmeans_3"],
        ),
        ("experiments/partition/build.py", ["prog", "--dataset", "pamap2", "--clients-per-modality", "10", "--unit", "fold_01"]),
    ]
    for path, argv in scripts:
        module = _load_script(path)
        monkeypatch.setattr(sys, "argv", argv)
        args = module.parse_args()
        assert not hasattr(args, "device")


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

    assert calls[0]["path"] == "before_clustering.pdf"
    assert calls[0]["title"] == "Before clustering"
    assert calls[0]["legend_names"] == {0: "acc", 1: "gyro"}
    assert calls[1]["path"] == "after_clustering.pdf"
    assert calls[1]["title"] == "auto_kmeans clusters"
    assert calls[1]["legend_names"] == {2: "Cluster 2", 5: "Cluster 5"}


def test_development_search_grid_and_stratified_subset_reproducibility():
    labels = np.array([0] * 10 + [1] * 10 + [2] * 10)
    first = stratified_development_indices(labels, 0.5, 42)
    second = stratified_development_indices(labels, 0.5, 42)
    assert np.array_equal(first, second)
    assert [int(np.sum(labels[first] == k)) for k in (0, 1, 2)] == [5, 5, 5]
    index_first = deterministic_development_indices(30, 0.5, 42)
    index_second = deterministic_development_indices(30, 0.5, 42)
    assert np.array_equal(index_first, index_second)
    grid = build_grid([np.random.default_rng(0).normal(size=(15, 6)).astype(np.float32)])
    assert len(grid) == 243
    assert sorted({item[2] for item in grid}) == [0.25, 0.5, 0.75]
    assert development_search_root("pamap2").as_posix() == "local/development/discovery_search/pamap2"


def test_frozen_isodata_configs_are_three_parameter_schema():
    expected_gamma = {"uci_har": 0.25, "mhealth": 0.5, "pamap2": 0.5, "iemocap": 0.5}
    assert set(FROZEN_ISODATA_THRESHOLDS) == set(expected_gamma)
    for dataset, config in FROZEN_ISODATA_THRESHOLDS.items():
        assert set(config) == {"split_std_threshold", "merge_center_distance_threshold", "split_gamma"}
        assert config["split_gamma"] == expected_gamma[dataset]
        params = frozen_params_for_dataset(dataset)
        assert params.split_std_threshold == config["split_std_threshold"]
        assert params.merge_center_distance_threshold == config["merge_center_distance_threshold"]
        assert params.split_gamma == config["split_gamma"]
        assert params.initial_clusters == 2
        assert params.q_max == 8
        assert params.random_state == 42
        assert params.n_init == 10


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


def test_local_26_neighbor_stability_averages_neighbor_silhouette():
    rows = [
        {
            "split_std_threshold": float(i),
            "merge_center_distance_threshold": float(j),
            "split_gamma": float(g),
            "aggregate_silhouette": float(i + j + g),
        }
        for i in range(3)
        for j in range(3)
        for g in (0.25, 0.5, 0.75)
    ]
    assert local_26_neighbor_stability(rows, 1.0, 1.0, 0.5) > 0.0


def test_isodata_search_selection_ranking_order_is_unsupervised():
    rows = [
        {
            "split_std_threshold": 0.1,
            "merge_center_distance_threshold": 0.1,
            "split_gamma": 0.5,
            "valid_rate": 1.0,
            "aggregate_silhouette": 0.4,
            "structural_convergence_rate": 1.0,
            "stability": 0.9,
        },
        {
            "split_std_threshold": 0.2,
            "merge_center_distance_threshold": 0.1,
            "split_gamma": 0.25,
            "valid_rate": 1.0,
            "aggregate_silhouette": 0.5,
            "structural_convergence_rate": 0.0,
            "stability": 1.0,
        },
        {
            "split_std_threshold": 0.3,
            "merge_center_distance_threshold": 0.1,
            "split_gamma": 0.75,
            "valid_rate": 0.0,
            "aggregate_silhouette": 1.0,
            "structural_convergence_rate": 1.0,
            "stability": 1.0,
        },
    ]
    selected = max(
        rows,
        key=lambda row: (
            row["valid_rate"],
            row["aggregate_silhouette"],
            row["structural_convergence_rate"],
            row["stability"],
            -row["split_std_threshold"],
            -row["merge_center_distance_threshold"],
            -abs(row["split_gamma"] - 0.5),
        ),
    )
    assert selected["split_std_threshold"] == 0.2


def test_isodata_search_outputs_canonical_files_and_clients_per_modality(tmp_path: Path):
    x = np.array([[-4.0], [-3.8], [-3.6], [0.0], [0.1], [0.2], [4.0], [4.1], [4.2], [8.0], [8.1], [8.2]], dtype=np.float32)
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    selected = search_isodata_thresholds(
        "synthetic",
        [x],
        [labels],
        clients_per_modality=10,
        development_units=["fold_01"],
        output_root=tmp_path,
    )
    assert set(selected) >= {"dataset", "clients_per_modality", "development_units", "split_std_threshold", "merge_center_distance_threshold", "split_gamma", "selection", "search_provenance"}
    assert selected["clients_per_modality"] == 10
    assert selected["selection"]["selected_before_truth_evaluation"] is True
    assert not (tmp_path / "selected.json").exists()
    assert not (tmp_path / "posthoc_development_diagnostic.csv").exists()
    assert (tmp_path / "selected_config.json").exists()
    assert (tmp_path / "search_protocol.json").exists()
    assert (tmp_path / "search_candidates.csv").exists()
    assert (tmp_path / "posthoc_development_summary.json").exists()
    protocol = json.loads((tmp_path / "search_protocol.json").read_text(encoding="utf-8"))
    assert protocol["clients_per_modality"] == 10
    assert protocol["searchable_parameters"] == ["split_std_threshold", "merge_center_distance_threshold", "split_gamma"]
    assert protocol["true_q_used_for_selection"] is False
    assert protocol["hidden_modality_used_for_selection"] is False
    assert protocol["ari_used_for_selection"] is False
    assert protocol["nmi_used_for_selection"] is False
    assert protocol["exact_used_for_selection"] is False
    posthoc = json.loads((tmp_path / "posthoc_development_summary.json").read_text(encoding="utf-8"))
    assert posthoc["selection_input"] is False
    assert posthoc["selected_before_truth_evaluation"] is True


def test_isodata_search_rejects_mismatched_development_inputs():
    x = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="unit_matrices and unit_hidden_labels"):
        search_isodata_thresholds("synthetic", [x], [], clients_per_modality=2, development_units=["fold_01"])
    with pytest.raises(ValueError, match="development_units length"):
        search_isodata_thresholds("synthetic", [x], [np.array([0, 0, 1, 1])], clients_per_modality=2, development_units=["fold_01", "fold_02"])


def test_optional_isodata_search_run_script_uses_current_runner():
    path = Path("mytools/runs/2-0discovery-search-isodata.sh")
    text = path.read_text(encoding="utf-8")
    assert "tools/discovery/search_isodata.py" in text
    assert "train_clients" not in text
    assert "client_meta.csv" not in text
    assert "dataset_partition.json" not in text
    assert "test_multimodal.pt" not in text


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


def test_isodata_search_runner_requires_explicit_clients_per_modality(monkeypatch):
    runner = _load_search_runner()
    monkeypatch.setattr(sys, "argv", ["search_isodata.py", "--dataset", "uci_har"])
    with pytest.raises(SystemExit):
        runner.parse_args()


def _write_runner_unit(results_root: Path, dataset: str, unit: str, clients_per_modality: int, client_ids: list[str]) -> None:
    fp_root = discovery_unit_root(results_root, dataset, clients_per_modality, unit) / "fingerprints"
    matrix = np.arange(len(client_ids) * 3, dtype=np.float32).reshape(len(client_ids), 3)
    write_fingerprint_csv(fp_root / "standardized.csv", client_ids, matrix, 3)
    part = partition_unit_root(results_root, dataset, clients_per_modality, unit)
    part.mkdir(parents=True, exist_ok=True)
    (part / "true-modality.csv").write_text("client_id,true_modality_id,true_modality_name\n" + "".join(f"{client_id},{index % 2},m{index % 2}\n" for index, client_id in enumerate(client_ids)), encoding="utf-8")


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
    bad = partition_unit_root(tmp_path, "uci_har", 10, "repeat_03") / "true-modality.csv"
    bad.write_text("client_id,true_modality_id,true_modality_name\nclient_000,0,m0\nclient_999,1,m1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Client ID mismatch"):
        runner.load_search_inputs("uci_har", 10, tmp_path)


def test_isodata_search_runner_calls_existing_search_api(monkeypatch, tmp_path: Path, capsys):
    runner = _load_search_runner()
    for unit in runner.formal_units("uci_har"):
        _write_runner_unit(tmp_path, "uci_har", unit, 10, ["client_000", "client_001"])

    calls = {}

    def fake_search(dataset, unit_matrices, unit_hidden_labels, clients_per_modality, development_units):
        calls["dataset"] = dataset
        calls["num_units"] = len(unit_matrices)
        calls["labels"] = [item.tolist() for item in unit_hidden_labels]
        calls["clients_per_modality"] = clients_per_modality
        calls["development_units"] = list(development_units)
        return {"split_std_threshold": 0.1, "merge_center_distance_threshold": 0.2, "split_gamma": 0.5}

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
    assert calls == {
        "dataset": "uci_har",
        "num_units": 5,
        "labels": [[0, 1]] * 5,
        "clients_per_modality": 10,
        "development_units": list(runner.formal_units("uci_har")),
    }
    assert "local/development/discovery_search/uci_har" in capsys.readouterr().out
