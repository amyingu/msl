from contextlib import nullcontext
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/validation"))
from group_slot_concat import GroupSlotConcatFusion, slot_mean_pool
import run_slot_concat_oracle as runner


def test_protocol_is_random_vs_oracle_slot_concat_on_frozen_holdouts():
    assert runner.CONDITIONS == ("random", "correct")
    assert runner.SEEDS == (101, 202, 303)
    assert runner.RECIPE["fusion"] == "group_slot_concat"
    assert runner.RECIPE["production_fusion"] == "unchanged_group_attention"
    by = {job["dataset"]: job for job in runner.JOBS}
    assert by["pamap2"]["budget"] == 3 and by["pamap2"]["unit"] == "holdout_107_108"
    assert by["mhealth"]["budget"] == 4 and by["mhealth"]["unit"] == "holdout_8_10"


def test_empty_slots_stay_zero_and_same_group_is_mean():
    x = torch.tensor([[[1.0, 0.0], [3.0, 0.0], [10.0, 0.0]]])
    x = x.repeat(1, 1, 64)
    mask = torch.tensor([[True, True, False]])
    group_ids = torch.tensor([[0, 0, 1]])
    slots = slot_mean_pool(x, mask, group_ids, num_slots=2)
    assert slots.shape == (1, 2, 128)
    torch.testing.assert_close(slots[0, 0, 0], torch.tensor(2.0))
    torch.testing.assert_close(slots[0, 1], torch.zeros(128))


def test_concat_fusion_ignores_prototypes_and_is_order_invariant_inside_a_slot():
    torch.manual_seed(0)
    fusion = GroupSlotConcatFusion(num_slots=2, token_dim=128)
    x = torch.randn(2, 3, 128)
    mask = torch.tensor([[True, True, True], [True, True, False]])
    group_ids = torch.tensor([[0, 1, 0], [1, 1, 0]])
    proto = torch.randn(2, 3, 8)
    out = fusion(x, mask, group_ids, proto)
    perm = torch.tensor([2, 0, 1])
    out_perm = fusion(x[:, perm], mask[:, perm], group_ids[:, perm], proto[:, perm])
    assert out.shape == (2, 128)
    torch.testing.assert_close(out, out_perm, atol=1e-5, rtol=1e-5)


def test_out_of_range_group_id_is_rejected():
    x = torch.zeros(1, 2, 128)
    mask = torch.tensor([[True, True]])
    with pytest.raises(ValueError, match="outside"):
        slot_mean_pool(x, mask, torch.tensor([[0, 2]]), num_slots=2)


def test_training_uses_budget_slots_and_two_conditions(tmp_path, monkeypatch):
    job = dict(runner.JOBS[0])
    job["artifact_root"] = tmp_path
    (tmp_path / "prepared.json").write_text("{}")
    monkeypatch.setattr(runner, "job_runtime", lambda job: nullcontext())
    observed = {}

    def inspect(args, condition, *, protocol_extra):
        observed["condition"] = condition
        observed["budget"] = args.budget
        observed["fusion"] = protocol_extra["recipe"]["fusion"]
        observed["rounds"] = args.rounds

    monkeypatch.setattr(runner.probe, "run", inspect)
    monkeypatch.setattr(runner, "build_stage3_config", lambda **kwargs: type("Cfg", (), {})())
    runner.train_one(tmp_path, job, 101, "correct")
    assert observed == {
        "condition": "correct",
        "budget": 3,
        "fusion": "group_slot_concat",
        "rounds": 200,
    }
