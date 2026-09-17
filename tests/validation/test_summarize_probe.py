"""Reporting must expose incomplete controls and preserve unmet targets."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    'summarize_probe', Path(__file__).resolve().parents[2] /
    'experiments/validation/summarize_probe.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def write_run(root, condition, rng='conditional', completed=True):
    directory = root / 'toy' / 'fold_01' / 'B2' / 'seed_101' / condition
    directory.mkdir(parents=True)
    metric = dict(completed=completed, accuracy=.6, macro_f1=.5, round=200,
                  updates=200, training_seconds=2., full_modality_coverage_rate=1.,
                  time_to_accuracy={'0.5': {'first': {'round': 20, 'training_seconds': .2},
                                            'two_consecutive': None},
                                    '0.8': {'first': None, 'two_consecutive': None}})
    protocol = dict(fusion='matched', initial_model_sha256='same', panels=[['a', 'b']],
                    base_config={'rounds': 200}, evaluation_rng=rng)
    (directory / 'metrics_final.json').write_text(json.dumps(metric))
    (directory / 'protocol.json').write_text(json.dumps(protocol))


def test_partial_report_preserves_missing_targets_and_rounds(tmp_path):
    write_run(tmp_path, 'correct')
    write_run(tmp_path, 'wrong', completed=False)
    report.summarize(tmp_path)
    rows = list(csv.DictReader((tmp_path / 'comparison.csv').open()))
    assert len(rows) == 1
    assert rows[0]['acc_0.5_first_round'] == '20'
    assert rows[0]['acc_0.5_sustained_round'] == ''
    assert rows[0]['acc_0.8_first_seconds'] == ''
    text = (tmp_path / 'REPORT.md').read_text()
    assert '1 个已完成配置' in text and '3 个条件未完成' in text
    assert 'conditional' in text


def test_report_rejects_mixed_rng_protocols(tmp_path):
    write_run(tmp_path, 'correct')
    write_run(tmp_path, 'wrong', rng='original')
    with pytest.raises(AssertionError):
        report.summarize(tmp_path)
