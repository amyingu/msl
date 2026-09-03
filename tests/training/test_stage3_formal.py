from __future__ import annotations

import inspect

import pytest

from MSL.training.config import DATASET_TRAINING_DEFAULTS, FINAL_EVAL_PANELS, FORMAL_BUDGETS, FORMAL_FUSION, build_stage3_config
from MSL.training.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups
from MSL.training.trainer import run_stage3_training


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


def test_steps_per_round_is_configurable_and_positive():
    cfg = build_stage3_config(
        dataset="uci_har",
        clients_per_modality=10,
        unit="repeat_01",
        scheduler="random",
        discovery_method=None,
        steps_per_round=5,
    )
    assert cfg.steps_per_round == 5
    with pytest.raises(ValueError, match="steps_per_round"):
        build_stage3_config(
            dataset="uci_har",
            clients_per_modality=10,
            unit="repeat_01",
            scheduler="random",
            discovery_method=None,
            steps_per_round=0,
        )


def test_round_semantics_schedule_once_then_multiple_fresh_bindings():
    source = inspect.getsource(run_stage3_training)
    schedule_pos = source.index("selected_ids = scheduler.sample_round()")
    step_loop_pos = source.index("for _step_index in range(1, cfg.steps_per_round + 1):")
    bind_pos = source.index("weak = binder.bind(selected)")
    assert schedule_pos < step_loop_pos < bind_pos
    assert source.count("selected_ids = scheduler.sample_round()") == 1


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
