from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/validation"))
from pamap2_standard_windows import RECIPE, interpolate_interior, window_subject


def test_recipe_matches_literature_512_and_excludes_activity_zero():
    assert RECIPE["window_size"] == 512
    assert RECIPE["stride"] == 100
    assert RECIPE["exclude_activity_ids"] == [0]
    assert RECIPE["stage3_rounds"] == 200


def test_interpolation_fills_interior_but_not_edges():
    values = np.arange(10, dtype=np.float32)[:, None]
    values[0] = np.nan
    values[4:6] = np.nan
    actual = interpolate_interior(values)
    assert np.isnan(actual[0, 0])
    np.testing.assert_allclose(actual[4:6, 0], [4, 5])


def test_windows_stay_inside_one_activity_and_do_not_stitch_across_zero():
    n = 2000
    data = np.ones((n, 54), dtype=np.float32)
    data[:, 0] = np.arange(n) / 100
    data[:, 1] = 1
    data[800:900, 1] = 0
    data[900:, 1] = 2
    result = window_subject(data)
    assert result["modalities"][0].shape[1:] == (9, 512)
    assert set(result["labels"].tolist()) <= {1, 2}
    for start, label in zip(result["raw_starts"], result["labels"].tolist()):
        assert start + 512 <= 800 or start >= 900
        assert set(data[start:start + 512, 1].astype(int)) == {int(label)}


def test_runtime_rejects_original_manifest(tmp_path):
    import run_pamap2_standard_windows as runner
    import MSL.partition.runtime as runtime
    (tmp_path / "artifacts").mkdir()
    torch.save({"sentinel": torch.tensor([3])}, tmp_path / "artifacts/dataset.pt")
    original = runtime.dataset_for_partition
    with runner.standard_runtime(tmp_path):
        manifest = {"audit_window_recipe": runner.RECIPE, "unit": runner.UNIT}
        assert runtime.dataset_for_partition(manifest, tmp_path)["sentinel"].item() == 3
        with pytest.raises(ValueError):
            runtime.dataset_for_partition({"unit": runner.UNIT}, tmp_path)
    assert runtime.dataset_for_partition is original


def test_training_budget_is_fixed(tmp_path, monkeypatch):
    import run_pamap2_standard_windows as runner
    (tmp_path / "prepared.json").write_text("{}")
    monkeypatch.setattr(runner, "standard_runtime", lambda root: nullcontext())
    observed = {}

    def inspect(args, condition, *, protocol_extra):
        cfg = runner.config(tmp_path / "artifacts", tmp_path / "training")
        assert args.rounds == cfg.global_rounds == 200
        assert cfg.steps_per_round == 1
        observed["shape"] = protocol_extra["recipe"]["window_size"]

    monkeypatch.setattr(runner.probe, "run", inspect)
    monkeypatch.setattr(runner, "config", lambda *_: runner.probe.build_stage3_config(
        dataset="pamap2", unit="fold_08", clients_per_modality=10, scheduler="ours",
        discovery_method="isodata", clients_per_round=3, seed=101, global_rounds=200,
        eval_every=20, results_root=str(tmp_path / "artifacts"), output_root=str(tmp_path / "training"),
        requested_device="cpu", resolved_device="cpu"))
    runner.train(tmp_path, "correct")
    assert observed["shape"] == 512
