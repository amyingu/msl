from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/validation"))
import run_slot_concat_baselines as runner
from MSL.discovery import FORMAL_METHODS


def test_baselines_are_not_named_ours_and_isodata_is_the_method():
    assert runner.RECIPE["ours"] == "isodata"
    assert runner.BASELINES == ("kmeans_2", "kmeans_3", "kmeans_4", "kmeans_5", "gmm_bic")
    assert "ours" not in "".join(runner.BASELINES)
    assert runner.CONDITIONS == ("random",) + runner.BASELINES + ("isodata", "correct")
    assert runner.NUM_SLOTS == 8
    assert set(FORMAL_METHODS) == {"isodata", *runner.BASELINES}


def test_holdout_jobs_and_kmeans_loads_its_own_assignments():
    by = {job["dataset"]: job for job in runner.JOBS}
    assert by["uci_har"]["unit"] == "repeat_01" and by["uci_har"]["budget"] == 2
    assert by["mhealth"]["unit"] == "holdout_8_10"
    assert by["pamap2"]["unit"] == "holdout_107_108"
    assert by["iemocap"]["unit"] == "fold_05"
    assert runner.discovery_method_for("kmeans_5") == "kmeans_5"
    assert runner.discovery_method_for("gmm_bic") == "gmm_bic"
    assert runner.discovery_method_for("random") == "isodata"
    assert runner.discovery_method_for("correct") == "isodata"
