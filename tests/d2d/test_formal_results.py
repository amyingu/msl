import csv
from pathlib import Path
from msl.d2d.formal_results import write_timed_curve
from msl.train.formal_results import write_formal_csv_atomic

def test_timed_curve_preserves_performance_and_adds_monotonic_clock(tmp_path: Path):
    source = write_formal_csv_atomic(tmp_path / "ours.csv", [
        {"round": 0, "accuracy": .1, "macro_f1": .2, "weighted_f1": .3},
        {"round": 2, "accuracy": .4, "macro_f1": .5, "weighted_f1": .6}], 2, 2)
    out = write_timed_curve(source, [1.5, 2.5], tmp_path / "timed.csv", rounds=2, eval_every=2)
    rows = list(csv.DictReader(out.open()))
    assert float(rows[0]["macro_f1"]) == .2 and float(rows[-1]["cumulative_time_s"]) == 4.0
