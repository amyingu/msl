import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from contextlib import nullcontext

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments/validation'))
from pamap2_cleaning import clean_subject, interpolate_short_gaps


def test_interpolation_only_bounded_short_gaps_and_no_label_crossing():
    values = np.arange(60, dtype=np.float32)[:, None]
    values[2:5] = np.nan
    values[10:31] = np.nan
    values[40:43] = np.nan
    labels = np.ones(60, dtype=int)
    labels[42:] = 2
    actual = interpolate_short_gaps(values, labels)
    np.testing.assert_allclose(actual[2:5, 0], [2, 3, 4])
    assert np.isnan(actual[10:31]).all()
    assert np.isnan(actual[40:43]).all()


def test_strict_windows_keep_original_grid_and_original_cache_indices():
    data = np.ones((600, 54), dtype=np.float32)
    data[:, 0] = np.arange(600) / 100
    data[200:250, 1] = 0
    result = clean_subject(data)
    assert result['raw_starts'] == [0, 300, 400]
    assert result['original_indices'].tolist() == [0, 3, 4]
    assert result['original_labels'].tolist() == [1] * 5
    assert result['rejected']['mixed_activity'] == 2
    assert all(tuple(x.shape) == (3, 9, 200) for x in result['modalities'])


def test_long_gaps_drop_all_overlapping_windows_without_stitching():
    data = np.ones((600, 54), dtype=np.float32)
    data[210:231, 4] = np.nan
    result = clean_subject(data)
    assert result['raw_starts'] == [0, 300, 400]
    assert result['rejected']['unfilled_gap'] == 2


def test_twenty_point_gap_is_filled_but_leading_gap_is_not():
    values = np.arange(100, dtype=np.float32)[:, None]
    values[:2] = np.nan
    values[30:50] = np.nan
    actual = interpolate_short_gaps(values, np.ones(100, dtype=int))
    assert np.isnan(actual[:2]).all()
    np.testing.assert_allclose(actual[30:50, 0], np.arange(30, 50))


def test_runtime_substitution_is_local_and_rejects_original_manifest(tmp_path):
    import run_pamap2_cleaning as runner
    import MSL.partition.runtime as runtime
    (tmp_path / 'artifacts').mkdir()
    torch.save({'sentinel': torch.tensor([17])}, tmp_path / 'artifacts/dataset.pt')
    original = runtime.dataset_for_partition
    manifest = {'audit_cleaning_recipe': runner.RECIPE, 'unit': runner.UNIT}
    with runner.clean_runtime(tmp_path):
        result = runtime.dataset_for_partition(manifest, tmp_path)
        assert result['sentinel'].item() == 17
        with pytest.raises(ValueError):
            runtime.dataset_for_partition({'unit': runner.UNIT}, tmp_path)
    assert runtime.dataset_for_partition is original


def test_training_budget_is_fixed_and_artifacts_are_isolated(tmp_path, monkeypatch):
    import run_pamap2_cleaning as runner
    (tmp_path / 'prepared.json').write_text('{}')
    monkeypatch.setattr(runner, 'clean_runtime', lambda root: nullcontext())
    observed = []

    def inspect(args, condition, *, protocol_extra):
        cfg = runner.probe.build_stage3_config()
        assert args.rounds == cfg.global_rounds == 200
        assert cfg.steps_per_round == 1
        assert cfg.results_root == str(tmp_path / 'artifacts')
        assert cfg.output_root == str(tmp_path / 'training')
        assert protocol_extra['recipe'] == runner.RECIPE
        observed.append(condition)

    monkeypatch.setattr(runner.probe, 'run', inspect)
    runner.train(tmp_path, 'correct')
    assert observed == ['correct']
