from pathlib import Path

import pytest

from experiments.MSL.make_artifacts import formal_training_paths
from MSL.partition.results import load_manifest, training_leaf_root


def test_training_artifact_reader_paths_are_population_scoped():
    paths10 = formal_training_paths(["mhealth"], "clients_per_modality_10")
    paths20 = formal_training_paths(["mhealth"], "clients_per_modality_20")
    assert all("clients_per_modality_10" in str(path) for path in paths10 if "paper" not in str(path))
    assert all("clients_per_modality_20" in str(path) for path in paths20 if "paper" not in str(path))
    leaf10 = {path for path in paths10 if "paper" not in str(path)}
    leaf20 = {path for path in paths20 if "paper" not in str(path)}
    assert leaf10.isdisjoint(leaf20)


def test_training_leaf_manifest_strictness(tmp_path):
    leaf = training_leaf_root("mhealth", "clients_per_modality_10", "ours", "fold_01", "seed_42", tmp_path / "results")
    leaf.mkdir(parents=True)
    (leaf / "manifest.json").write_text(
        '{"dataset":"mhealth","stage":"training","method":"ours","population":"clients_per_modality_10","protocol_version":"distributed_msl_v1"}',
        encoding="utf-8",
    )
    assert load_manifest(leaf, dataset="mhealth", stage="training", method="ours", population="clients_per_modality_10")
    with pytest.raises(ValueError):
        load_manifest(leaf, dataset="mhealth", stage="training", method="ours", population="clients_per_modality_20")
