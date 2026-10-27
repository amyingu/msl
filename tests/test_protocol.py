"""Protocol freeze tests for the rebuilt experiment repo."""

from msl.data.pipeline import PLACEMENT_COLUMNS
from msl.discovery.isodata import ISODATAParams
from msl.protocol import (
    DATASETS,
    NO_D2D_BASELINES,
    Q_MAX,
    SCHEDULING_METHODS,
    TRAIN_CONDITIONS,
    scheduling_multipliers,
)
from msl.train.fusion import DynamicGroupConcatFusion, UniformMeanFusion, slot_mean_pool
from msl.train.trainer import clustered_server_seed, evaluation_panels, fusion_slot_count, scheduling_plan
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


def test_methods_and_discovery_q_max():
    expected = ("random", "kmeans_2", "kmeans_3", "kmeans_4", "gmm_bic", "isodata")
    assert TRAIN_CONDITIONS == expected
    assert NO_D2D_BASELINES == expected
    assert SCHEDULING_METHODS == (*expected, "centralized_weak", "centralized_paired")
    assert Q_MAX == 8
    assert ISODATAParams(1.0, 1.0).q_max == 8
    fusion = DynamicGroupConcatFusion(num_slots=8)
    assert fusion.proj.in_features == 8 * 128


def test_dynamic_scheduling_multipliers_and_method_budgets():
    assert scheduling_multipliers() == (1, 2, 3)
    groups = {"a": 0, "b": 0, "c": 1, "d": 2}
    assert scheduling_plan("kmeans_3", 2, groups) == (3, 6)
    reference = {"a": 0, "b": 1}
    assert scheduling_plan("random", 3, {}, random_reference_groups=reference) == (2, 6)


def test_prediction_driven_evaluation_panels_cover_every_client():
    groups = {"a": 0, "b": 0, "c": 0, "d": 1, "e": 1, "f": 2}
    panels = evaluation_panels("isodata", sorted(groups), groups, budget=3, seed=90210)
    assert all(len(panel) == 3 and len(set(panel)) == 3 for panel in panels)
    assert {client_id for panel in panels for client_id in panel} == set(groups)
    assert all({groups[client_id] for client_id in panel} == {0, 1, 2} for panel in panels)


def test_random_evaluation_panels_cover_clients_in_one_shuffled_epoch():
    clients = [f"client_{index}" for index in range(10)]
    panels = evaluation_panels("random", clients, {}, budget=4, seed=90210)
    assert len(panels) == 3
    assert all(len(panel) == 4 and len(set(panel)) == 4 for panel in panels)
    assert {client_id for panel in panels for client_id in panel} == set(clients)


def test_small_group_budget_deficit_is_redistributed_without_duplicates():
    groups = {"single": 0, "a": 1, "b": 1, "c": 1, "d": 2, "e": 2, "f": 2}
    panels = evaluation_panels("kmeans_3", sorted(groups), groups, budget=6, seed=90210)
    assert all(len(panel) == 6 and len(set(panel)) == 6 for panel in panels)
    assert all("single" in panel for panel in panels)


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
        assert "outside the configured dynamic group range" in str(exc)
    else:
        raise AssertionError("expected out-of-range error")


def test_dynamic_fusion_slot_count_uses_discovered_groups_or_random_budget():
    groups = {"client_b": 0, "client_a": 1, "client_c": 1}
    assert fusion_slot_count("isodata", budget=6, groups=groups) == 2
    assert fusion_slot_count("kmeans_3", budget=4, groups={"a": 0, "b": 1, "c": 2}) == 3
    assert fusion_slot_count("random", budget=6, groups={}) == 6


def test_dynamic_fusion_rejects_noncanonical_group_ids():
    try:
        fusion_slot_count("isodata", budget=3, groups={"a": 1, "b": 3})
    except ValueError as exc:
        assert "canonical contiguous" in str(exc)
    else:
        raise AssertionError("expected noncanonical group ids to fail")


def test_random_uniform_mean_fusion_has_no_slots_or_group_input():
    fusion = UniformMeanFusion()
    values = torch.tensor([[[1.0], [3.0], [999.0]]])
    mask = torch.tensor([[True, True, False]])
    assert torch.equal(fusion(values, mask), torch.tensor([[2.0]]))


def test_clustered_server_seed_is_method_label_invariant_by_construction():
    assert clustered_server_seed(101, "pamap2", 3) == clustered_server_seed(101, "pamap2", 3)
    assert clustered_server_seed(101, "pamap2", 3) != clustered_server_seed(202, "pamap2", 3)


def test_isodata_has_no_dataset_specific_frozen_thresholds():
    import msl.discovery.isodata as isodata

    assert not hasattr(isodata, "FROZEN_ISODATA_THRESHOLDS")
    assert not hasattr(isodata, "frozen_params_for_dataset")
