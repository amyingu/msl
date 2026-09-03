from __future__ import annotations

from MSL.training.config import DATASET_TRAINING_DEFAULTS, FINAL_EVAL_PANELS, FORMAL_BUDGETS, FORMAL_FUSION
from MSL.training.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups


def test_formal_stage3_protocol_is_frozen():
    assert FORMAL_FUSION == "group_attention"
    assert FINAL_EVAL_PANELS == 20
    assert FORMAL_BUDGETS == {
        "uci_har": (2, 3, 4),
        "mhealth": (4, 5, 8),
        "pamap2": (3, 4, 6),
        "iemocap": (3, 4, 6),
    }
    assert all(values["class_weighting"] == "none" for values in DATASET_TRAINING_DEFAULTS.values())


def test_group_canonicalization_ignores_numeric_cluster_labels():
    a = {"c0": 0, "c1": 0, "c2": 1, "c3": 1}
    b = {"c0": 7, "c1": 7, "c2": 3, "c3": 3}
    assert canonicalize_groups(a) == canonicalize_groups(b)


def test_group_scheduler_is_label_permutation_invariant():
    a = {"c0": 0, "c1": 0, "c2": 1, "c3": 1, "c4": 2, "c5": 2}
    b = {"c0": 9, "c1": 9, "c2": 4, "c3": 4, "c4": 7, "c5": 7}
    sa = FixedBudgetGroupRoundRobinScheduler(a, clients_per_round=3, seed=101)
    sb = FixedBudgetGroupRoundRobinScheduler(b, clients_per_round=3, seed=101)
    assert [sa.sample_round() for _ in range(12)] == [sb.sample_round() for _ in range(12)]
