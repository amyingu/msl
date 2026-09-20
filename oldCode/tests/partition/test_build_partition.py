import csv
import json
from pathlib import Path

import pytest
import torch

from MSL.partition import client_partition_builder as client_module
from MSL.partition.client_partition_builder import _split_indices_stratified
from MSL.partition.datasets.iemocap import load_iemocap_dataset
from MSL.partition.datasets.pamap2 import PAMAP2_EXCLUDED_SUBJECTS, load_pamap2_dataset
from MSL.partition.build_partition import resolve_partition_unit, partition_result_path, build_partition
from MSL.partition.runtime import reconstruct_client_payloads, reconstruct_test_payload


def _synthetic_uci_dataset(_cfg, _project_root: Path):
    labels = torch.arange(6, dtype=torch.long).repeat(4)
    test_labels = torch.arange(6, dtype=torch.long).repeat(2)
    return {
        "train": {
            "modalities": [torch.randn(labels.numel(), 6, 8), torch.randn(labels.numel(), 3, 8)],
            "labels": labels,
            "subject_ids": torch.tensor([1, 3, 5, 6] * 6, dtype=torch.long),
            "sample_ids": [f"train:{idx}" for idx in range(labels.numel())],
        },
        "test": {
            "modalities": [torch.randn(test_labels.numel(), 6, 8), torch.randn(test_labels.numel(), 3, 8)],
            "labels": test_labels,
            "subject_ids": torch.tensor([2, 4] * 6, dtype=torch.long),
            "sample_ids": [f"test:{idx}" for idx in range(test_labels.numel())],
        },
        "root": "synthetic",
        "split_subjects": {"train": [1, 3, 5, 6], "test": [2, 4]},
        "modality_names": ["acc", "gyro"],
        "modality_input_shapes": [[6, 8], [3, 8]],
    }


def test_partition_result_path():
    assert partition_result_path("results", "pamap2", 10, "fold_03") == Path(
        "results/partition/pamap2/clients_per_modality_10/fold_03"
    )


def test_dataset_unit_validation_and_seed_mapping():
    assert resolve_partition_unit("uci_har", "repeat_01")["seed"] == 42
    assert resolve_partition_unit("uci_har", "repeat_05")["seed"] == 7777
    assert resolve_partition_unit("mhealth", "fold_02")["loader_split_protocol"] == "subject_5fold_fold2"
    assert resolve_partition_unit("pamap2", "fold_08")["loader_split_protocol"] == "subject_8fold_loso_fold8"
    assert resolve_partition_unit("iemocap", "fold_05")["loader_split_protocol"] == "session_5fold_loso_fold5"
    with pytest.raises(ValueError):
        resolve_partition_unit("pamap2", "fold_09")


def test_label_stratified_balanced_partition_is_actual_seeded_algorithm():
    labels = torch.tensor([0] * 10 + [1] * 10 + [2] * 10)
    splits = _split_indices_stratified(labels, num_clients=5, seed=123)
    assert len(splits) == 5
    for split in splits:
        client_labels = labels[split]
        assert client_labels.numel() == 6
        assert {int(v) for v in client_labels.tolist()} == {0, 1, 2}


def test_actual_partition_artifacts_are_generated_from_runtime(tmp_path, monkeypatch):
    monkeypatch.setitem(client_module._DATASET_LOADERS, "uci_har", _synthetic_uci_dataset)
    result = build_partition("uci_har", 2, "repeat_01", tmp_path, Path.cwd())
    leaf = Path(result["output_dir"])
    assert leaf == tmp_path / "partition" / "uci_har" / "clients_per_modality_2" / "repeat_01"
    assert sorted(path.name for path in leaf.iterdir()) == [
        "partition.json",
        "true-modality.csv",
    ]
    partition = json.loads((leaf / "partition.json").read_text())
    assert partition == {
        "dataset": "uci_har",
        "unit": "repeat_01",
        "split_protocol": "official_subject_split",
        "partition_seed": 42,
        "client_partition_method": "label_stratified_balanced",
        "train_subjects": [1, 3, 5, 6],
        "test_subjects": [2, 4],
        "num_classes": 6,
        "clients_per_modality": 2,
        "modalities": [
            {"modality_id": 0, "modality_name": "acc", "encoder_type": "time_series", "input_shape": [6, 8]},
            {"modality_id": 1, "modality_name": "gyro", "encoder_type": "time_series", "input_shape": [3, 8]},
        ],
        "clients": partition["clients"],
    }
    assert len(partition["clients"]) == 4
    assert len({row["client_id"] for row in partition["clients"]}) == 4
    assert all(set(row) == {"client_id", "sample_indices"} for row in partition["clients"])
    for offset in [0, 2]:
        indices = [index for row in partition["clients"][offset:offset + 2] for index in row["sample_indices"]]
        assert sorted(indices) == list(range(24))
    assert not list(leaf.rglob("*.pt"))
    with (leaf / "true-modality.csv").open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert set(rows[0]) == {"client_id", "true_modality_id", "true_modality_name"}
    assert [row["true_modality_name"] for row in rows] == ["acc", "acc", "gyro", "gyro"]


def test_runtime_reconstruction_preserves_sequence_lengths(tmp_path, monkeypatch):
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    test_labels = torch.tensor([0, 1], dtype=torch.long)
    dataset = {
        "train": {
            "modalities": [torch.arange(24, dtype=torch.float32).reshape(4, 3, 2)],
            "modality_lengths": [torch.tensor([3, 2, 1, 3], dtype=torch.long)],
            "labels": labels,
        },
        "test": {
            "modalities": [torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)],
            "modality_lengths": [torch.tensor([2, 3], dtype=torch.long)],
            "labels": test_labels,
        },
    }
    monkeypatch.setattr("MSL.partition.runtime.load_dataset", lambda *_: dataset)
    partition_root = tmp_path / "partition"
    partition_root.mkdir()
    (partition_root / "partition.json").write_text(json.dumps({
        "dataset": "iemocap",
        "unit": "fold_01",
        "clients_per_modality": 1,
        "modalities": [{"modality_id": 0, "modality_name": "audio", "encoder_type": "conv_gru", "input_shape": [3, 2]}],
        "clients": [{"client_id": "client_000", "sample_indices": [2, 0]}],
    }), encoding="utf-8")

    clients = reconstruct_client_payloads(partition_root, Path.cwd())
    test = reconstruct_test_payload(partition_root, Path.cwd())

    assert clients[0]["sequence_lengths"].tolist() == [1, 3]
    assert clients[0]["labels"].tolist() == [0, 0]
    assert test["modality_lengths"]["audio"].tolist() == [2, 3]


def test_existing_target_refuses_overwrite(tmp_path, monkeypatch):
    monkeypatch.setitem(client_module._DATASET_LOADERS, "uci_har", _synthetic_uci_dataset)
    build_partition("uci_har", 2, "repeat_01", tmp_path, Path.cwd())
    with pytest.raises(FileExistsError):
        build_partition("uci_har", 2, "repeat_01", tmp_path, Path.cwd())


def test_failed_build_leaves_no_partial_formal_output(tmp_path, monkeypatch):
    def broken_loader(_cfg, _project_root):
        raise RuntimeError("synthetic failure")

    monkeypatch.setitem(client_module._DATASET_LOADERS, "uci_har", broken_loader)
    with pytest.raises(RuntimeError):
        build_partition("uci_har", 2, "repeat_01", tmp_path, Path.cwd())
    assert not (tmp_path / "partition" / "uci_har" / "clients_per_modality_2" / "repeat_01").exists()


def test_pamap2_partition_refuses_missing_cache(tmp_path):
    root = tmp_path / "PAMAP2"
    protocol = root / "Protocol"
    protocol.mkdir(parents=True)
    for subject_id in range(101, 109):
        (protocol / f"subject{subject_id}.dat").write_text("0 " * 54 + "\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="prepare_pamap2.py"):
        load_pamap2_dataset(
            {"dataset": {"root": str(root), "split_protocol": "subject_8fold_loso_fold1"}},
            Path.cwd(),
        )
    assert PAMAP2_EXCLUDED_SUBJECTS == [109]


def test_iemocap_partition_refuses_missing_cache(tmp_path):
    raw = tmp_path / "IEMOCAP_full_release"
    raw.mkdir()
    processed = tmp_path / "processed"
    with pytest.raises(FileNotFoundError, match="prepare_iemocap.py"):
        load_iemocap_dataset(
            {
                "dataset": {
                    "root": str(raw),
                    "processed_root": str(processed),
                    "split_protocol": "session_5fold_loso_fold1",
                }
            },
            Path.cwd(),
        )
