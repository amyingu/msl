from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/validation"))
import run_main_table as runner


def test_main_table_jobs_are_frozen_holdouts_with_three_seeds():
    assert runner.SEEDS == (101, 202, 303)
    assert runner.CONDITIONS == ("random", "isodata", "correct")
    by = {job["dataset"]: job for job in runner.JOBS}
    assert by["uci_har"]["unit"] == "repeat_01" and by["uci_har"]["budget"] == 2
    assert by["mhealth"]["train_ids"] == list(range(1, 8)) and by["mhealth"]["test_ids"] == [8, 9, 10]
    assert by["pamap2"]["train_ids"] == list(range(101, 107)) and by["pamap2"]["test_ids"] == [107, 108]
    assert by["iemocap"]["unit"] == "fold_05" and by["iemocap"]["budget"] == 3
    assert 108 in by["pamap2"]["test_ids"] and 109 not in by["pamap2"]["train_ids"] + by["pamap2"]["test_ids"]
    assert runner.RECIPE["rounds"] == 200
