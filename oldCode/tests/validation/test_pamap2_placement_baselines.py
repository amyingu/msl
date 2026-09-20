from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/validation"))
from pamap2_placement_windows import PLACEMENT_COLUMNS, RECIPE, window_subject
import run_pamap2_placement_baselines as runner


def test_placement_modalities_are_hand_chest_ankle_nine_channels():
    assert list(PLACEMENT_COLUMNS) == ["hand", "chest", "ankle"]
    assert RECIPE["window_size"] == 512
    used = []
    for cols in PLACEMENT_COLUMNS.values():
        assert len(cols) == 9
        used.extend(cols)
    assert len(set(used)) == 27


def test_windows_keep_one_activity_and_three_placement_tensors():
    n = 2000
    data = np.ones((n, 54), dtype=np.float32)
    data[:, 0] = np.arange(n) / 100
    data[:, 1] = 1
    data[800:900, 1] = 0
    data[900:, 1] = 2
    result = window_subject(data)
    assert result["modality_names"] == ["hand", "chest", "ankle"]
    assert result["modalities"][0].shape[1:] == (9, 512)
    assert set(result["labels"].tolist()) <= {1, 2}


def test_baseline_names_and_holdout_are_frozen():
    assert runner.CONDITIONS[0] == "random"
    assert runner.CONDITIONS[-2:] == ("isodata", "correct")
    assert "ours" not in runner.BASELINES
    assert runner.TRAIN_IDS == list(range(101, 107))
    assert runner.TEST_IDS == [107, 108]
    assert runner.NUM_SLOTS == 8
