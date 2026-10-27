import csv
from pathlib import Path
from msl.d2d.formal_results import write_four_policy_timed_curves, write_timed_curve
from msl.train.formal_results import write_formal_csv_atomic

def test_timed_curve_preserves_performance_and_adds_monotonic_clock(tmp_path: Path):
    source = write_formal_csv_atomic(tmp_path / "ours.csv", [
        {"round": 0, "accuracy": .1, "macro_f1": .2, "weighted_f1": .3},
        {"round": 2, "accuracy": .4, "macro_f1": .5, "weighted_f1": .6}], 2, 2)
    out = write_timed_curve(source, [1.5, 2.5], tmp_path / "timed.csv", rounds=2, eval_every=2)
    rows = list(csv.DictReader(out.open()))
    assert float(rows[0]["macro_f1"]) == .2 and float(rows[-1]["cumulative_time_s"]) == 4.0


def test_four_policy_join_requires_shared_ours_metrics_and_counts_hdc_preprocessing(tmp_path: Path):
    rows = [
        {"round": 0, "accuracy": .1, "macro_f1": .2, "weighted_f1": .3},
        {"round": 2, "accuracy": .4, "macro_f1": .5, "weighted_f1": .6},
    ]
    paths = {name: write_formal_csv_atomic(tmp_path / f"{name}.csv", rows, 2, 2) for name in ("ours_no_d2d", "ours_d2d", "load_balance", "hdc")}
    output = write_four_policy_timed_curves(paths, {name: [1.0, 2.0] for name in paths}, tmp_path / "out", rounds=2, eval_every=2, initial_times={"ours_no_d2d": 0.0, "ours_d2d": 0.0, "load_balance": 0.0, "hdc": 3.0})
    hdc_rows = list(csv.DictReader(output["hdc"].open()))
    assert float(hdc_rows[0]["cumulative_time_s"]) == 3.0
