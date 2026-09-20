from contextlib import nullcontext
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/validation"))
import run_pamap2_512_main_table as runner


def test_protocol_is_512_windows_on_frozen_main_table_holdout():
    assert runner.WINDOW_RECIPE["window_size"] == 512
    assert runner.WINDOW_RECIPE["stride"] == 100
    assert runner.TRAIN_IDS == list(range(101, 107))
    assert runner.TEST_IDS == [107, 108]
    assert 109 not in runner.TRAIN_IDS + runner.TEST_IDS
    assert runner.SEEDS == (101, 202, 303)
    assert runner.CONDITIONS == ("random", "isodata", "correct")
    assert runner.RECIPE["rounds"] == 200
    assert runner.RECIPE["production_cache"] == "unchanged_window_200"


def test_runtime_rejects_200_point_manifest(tmp_path):
    import MSL.partition.runtime as runtime
    (tmp_path / "artifacts").mkdir()
    torch.save({"sentinel": torch.tensor([7])}, tmp_path / "artifacts/dataset.pt")
    original = runtime.dataset_for_partition
    with runner.standard_runtime(tmp_path):
        manifest = {"audit_512_main_table_recipe": runner.RECIPE, "unit": runner.UNIT}
        assert runtime.dataset_for_partition(manifest, tmp_path)["sentinel"].item() == 7
        with pytest.raises(ValueError):
            runtime.dataset_for_partition({"unit": runner.UNIT, "audit_main_table_recipe": "other"}, tmp_path)
    assert runtime.dataset_for_partition is original


def test_training_budget_is_fixed(tmp_path, monkeypatch):
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts/prepared.json").write_text("{}")
    monkeypatch.setattr(runner, "standard_runtime", lambda root: nullcontext())
    observed = {}

    def inspect(args, condition, *, protocol_extra):
        assert args.rounds == 200
        assert args.budget == 3
        observed["seed"] = args.seed
        observed["window"] = protocol_extra["recipe"]["window"]["window_size"]

    monkeypatch.setattr(runner.probe, "run", inspect)
    monkeypatch.setattr(runner, "build_stage3_config", lambda **kwargs: type("Cfg", (), {
        "global_rounds": 200, "steps_per_round": 1,
    })())
    runner.train_one(tmp_path, 202, "isodata")
    assert observed == {"seed": 202, "window": 512}
