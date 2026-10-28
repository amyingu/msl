from pathlib import Path
from msl.config import d2d_config, scheduling_config
from msl.protocol import DATASETS, EVAL_EVERY, TRAIN_CONDITIONS

def test_frozen_defaults_are_complete_and_single_source():
    assert scheduling_config()["training_conditions"] == list(TRAIN_CONDITIONS)
    assert EVAL_EVERY == 10
    assert d2d_config()["policies"] == ["ours_no_d2d", "load_balance", "hdc", "ours_d2d"]
    assert all(spec["clients_per_modality"] == 10 for spec in DATASETS.values())

def test_only_three_user_entrypoints_are_documented():
    root=Path(__file__).resolve().parents[1]; readme=(root/"README.md").read_text()
    for entry in ("prepare.py", "train.py", "simulate.py"):
        assert (root/entry).is_file() and f"python {entry}" in readme
    assert not (root/"msl"/"experiment.py").exists()
