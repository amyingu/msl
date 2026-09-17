import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'cluster_schedule_audit', Path(__file__).resolve().parents[2] /
    'experiments/validation/cluster_schedule_audit.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_pure_oversplit_groups_are_not_full_modality_coverage():
    truth = {f'client_{i:03d}': ['acc', 'gyro', 'mag'][i // 10] for i in range(30)}
    labels = [0] * 5 + [1] * 5 + [2] * 4 + [3] * 4 + [4] * 2 + [5] * 10
    groups = dict(zip(truth, labels))
    result = audit.inspect_partition(groups, truth, 3, rounds=600)
    assert result['pure_clusters']
    assert result['full_coverage_rate'] == 1 / 6
    assert result['modality_selection_counts'] == {'acc': 600, 'gyro': 900, 'mag': 300}
    renamed = audit.inspect_partition({c: 10 - g for c, g in groups.items()}, truth, 3, rounds=600)
    assert renamed == result


def test_true_groups_have_balanced_selections_and_full_coverage():
    truth = {f'client_{i:03d}': str(i // 10) for i in range(30)}
    groups = {c: int(m) for c, m in truth.items()}
    result = audit.inspect_partition(groups, truth, 3)
    assert result['full_coverage_rate'] == 1
    assert set(result['client_selection_counts'].values()) == {20}
