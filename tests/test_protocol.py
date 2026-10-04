"""Protocol freeze tests for the rebuilt experiment repo."""

from msl.data.pipeline import PLACEMENT_COLUMNS
from msl.discovery.isodata import ISODATAParams
from msl.protocol import (
    DATASETS,
    NO_D2D_BASELINES,
    NUM_SLOTS,
    Q_MAX,
    SCHEDULING_METHODS,
    TRAIN_CONDITIONS,
    budgets_for,
    main_budget,
)
from msl.train.fusion import GroupSlotConcatFusion, slot_mean_pool
import torch


def test_holdout_ids():
    assert DATASETS["uci_har"]["test_ids"] == [2, 4, 9, 10, 12, 13, 18, 20, 24]
    assert DATASETS["mhealth"]["train_ids"] == list(range(1, 8))
    assert DATASETS["mhealth"]["test_ids"] == [8, 9, 10]
    assert DATASETS["pamap2"]["train_ids"] == list(range(101, 107))
    assert DATASETS["pamap2"]["test_ids"] == [107, 108]
    assert DATASETS["pamap2"]["excluded_ids"] == [109]
    assert DATASETS["iemocap"]["train_ids"] == [1, 2, 3, 4]
    assert DATASETS["iemocap"]["test_ids"] == [5]


def test_methods_and_slots_match_q_max():
    expected = ("random", "kmeans_2", "kmeans_3", "kmeans_4", "gmm_bic", "isodata")
    assert TRAIN_CONDITIONS == expected
    assert NO_D2D_BASELINES == expected
    assert SCHEDULING_METHODS == (*expected, "centralized_weak", "centralized_paired")
    assert NUM_SLOTS == Q_MAX == 8
    assert ISODATAParams(1.0, 1.0).q_max == 8
    fusion = GroupSlotConcatFusion(num_slots=8)
    assert fusion.proj.in_features == 8 * 128


def test_budgets_are_q_qplus1_2q_and_main_is_q():
    assert budgets_for("uci_har") == (2, 3, 4) and main_budget("uci_har") == 2
    assert budgets_for("mhealth") == (4, 5, 8) and main_budget("mhealth") == 4
    assert budgets_for("pamap2") == (3, 4, 6) and main_budget("pamap2") == 3
    assert budgets_for("iemocap") == (3, 4, 6) and main_budget("iemocap") == 3
    for name, spec in DATASETS.items():
        assert spec["budget"] == spec["q"] == budgets_for(name)[0]


def test_pamap2_placement_columns():
    assert list(PLACEMENT_COLUMNS) == ["hand", "chest", "ankle"]
    assert DATASETS["pamap2"]["modalities"] == ["hand", "chest", "ankle"]
    assert len(PLACEMENT_COLUMNS["hand"]) == 9


def test_slot_out_of_range():
    x = torch.zeros(1, 2, 128)
    mask = torch.ones(1, 2, dtype=torch.bool)
    groups = torch.tensor([[0, 12]])
    try:
        slot_mean_pool(x, mask, groups, 8)
    except ValueError as exc:
        assert "outside the fixed slot range" in str(exc)
    else:
        raise AssertionError("expected out-of-range error")


def test_isodata_pamap2_uses_placement_thresholds():
    from msl.discovery.isodata import FROZEN_ISODATA_THRESHOLDS

    assert abs(FROZEN_ISODATA_THRESHOLDS["pamap2"]["split_std_threshold"] - 0.6249999701976776) < 1e-6
