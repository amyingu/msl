from pathlib import Path
import pytest
from msl.train.formal_results import existing_complete, validate_formal_csv, write_formal_csv_atomic

def _rows():
    return [{"round": 0, "accuracy": .1, "macro_f1": .2, "weighted_f1": .3}, {"round": 10, "accuracy": .4, "macro_f1": .5, "weighted_f1": .6}]

def test_atomic_formal_csv_is_strict_and_restart_safe(tmp_path: Path):
    path = write_formal_csv_atomic(tmp_path / "seed_101.csv", _rows(), 10, 10)
    assert existing_complete(path, 10, 10)
    assert len(validate_formal_csv(path, 10, 10)) == 2

def test_invalid_result_is_not_treated_as_complete(tmp_path: Path):
    path = tmp_path / "bad.csv"
    path.write_text("round,accuracy,macro_f1,weighted_f1\n0,0.2,0.2,0.2\n", encoding="utf-8")
    with pytest.raises(ValueError): validate_formal_csv(path, 10, 10)
