from __future__ import annotations

import csv
import inspect
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from MSL.config.device import resolve_device
from MSL.training.binding import CommonLabelBinder, WeakBatch
from MSL.training.config import build_stage3_config
from MSL.training.checkpoint import save_checkpoint
from MSL.training.data import ClientState, class_weights_from_training_labels, evaluation_banks_from_truth, load_stage3_artifacts, read_assignments, seed_all, stable_seed
from MSL.training.client_token_evaluation import evaluate_client_token_panels
from MSL.training.fusion import create_fusion
from MSL.training.logging import CONVERGENCE_FIELDS, POSTHOC_FIELDS, SYSTEM_FIELDS, TRAINING_FIELDS, assert_run_dir_available
from MSL.training.models import Stage3Server
from MSL.training.scheduling import FixedBudgetGroupRoundRobinScheduler, RandomScheduler, build_scheduler
from MSL.training.split_learning import split_learning_step
from MSL.training.trainer import run_stage3_training


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(4, 128)

    def forward(self, x, lengths=None):
        return self.net(x.float())


def make_client(client_id: str, group: int = 0, labels=None) -> ClientState:
    labels = torch.tensor(labels if labels is not None else [0, 0, 1, 1], dtype=torch.long)
    samples = torch.randn(len(labels), 4)
    client = ClientState(
        client_id=client_id,
        samples=samples,
        labels=labels,
        encoder_type="tiny",
        input_shape=[4],
        encoder=TinyEncoder(),
        pred_cluster=group,
    )
    client.optimizer = torch.optim.AdamW(client.encoder.parameters(), lr=1e-3, weight_decay=1e-4)
    return client


def _state_signature(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def _write_stage3_manifest(root: Path, *, with_truth: bool = True, with_assignments: bool = True) -> tuple[Path, Path]:
    stage1 = root / "partition" / "uci_har" / "clients_per_modality_1" / "repeat_01"
    stage1.mkdir(parents=True, exist_ok=True)
    (stage1 / "partition.json").write_text(json.dumps({
        "dataset": "uci_har",
        "unit": "repeat_01",
        "num_classes": 2,
        "clients_per_modality": 1,
        "modalities": [{"modality_id": 0, "modality_name": "acc"}, {"modality_id": 1, "modality_name": "gyro"}],
        "clients": [{"client_id": "c0", "sample_indices": [0, 1]}, {"client_id": "c1", "sample_indices": [0, 1]}],
    }), encoding="utf-8")
    if with_truth:
        (stage1 / "true-modality.csv").write_text("client_id,true_modality_id,true_modality_name\nc0,0,acc\nc1,1,gyro\n", encoding="utf-8")
    assignment = root / "discovery" / "uci_har" / "clients_per_modality_1" / "repeat_01" / "methods" / "isodata" / "assignments.csv"
    if with_assignments:
        assignment.parent.mkdir(parents=True, exist_ok=True)
        assignment.write_text("client_id,pred_cluster\nc0,0\nc1,1\n", encoding="utf-8")
    fingerprints = root / "discovery" / "uci_har" / "clients_per_modality_1" / "repeat_01" / "fingerprints"
    fingerprints.mkdir(parents=True, exist_ok=True)
    (fingerprints / "standardized.csv").write_text("client_id,f0\nc0,0.1\nc1,-0.1\n", encoding="utf-8")
    return stage1, assignment


FAKE_EVAL = {
    "accuracy": 1.0,
    "macro_f1": 1.0,
    "weighted_f1": 1.0,
    "num_panels": 1,
    "full_coverage_panel_fraction": 1.0,
    "mean_num_true_modalities": 2.0,
}


def _patch_tiny_stage3(monkeypatch):
    payloads = [
        {"client_id": "c0", "samples": torch.randn(4, 4), "labels": torch.tensor([0, 1, 0, 1]), "encoder_type": "sensor", "input_shape": [4]},
        {"client_id": "c1", "samples": torch.randn(4, 4), "labels": torch.tensor([0, 1, 0, 1]), "encoder_type": "sensor", "input_shape": [4]},
    ]
    def fake_load_encoder(_dataset, payload, *_):
        torch.manual_seed(700 + int(str(payload["client_id"])[-1]))
        return TinyEncoder()

    monkeypatch.setattr("MSL.training.data.reconstruct_client_payloads", lambda *_: payloads)
    monkeypatch.setattr("MSL.training.data.create_encoder", lambda *_: TinyEncoder())
    monkeypatch.setattr("MSL.training.data._load_encoder_checkpoint", fake_load_encoder)


def test_cli_config_validation():
    build_stage3_config(dataset="uci_har", clients_per_modality=10, unit="repeat_01", scheduler="ours", discovery_method="isodata")
    with pytest.raises(ValueError, match="requires discovery_method"):
        build_stage3_config(dataset="uci_har", clients_per_modality=10, unit="repeat_01", scheduler="ours", discovery_method=None)
    with pytest.raises(ValueError, match="must not use discovery_method"):
        build_stage3_config(dataset="uci_har", clients_per_modality=10, unit="repeat_01", scheduler="random", discovery_method="isodata")
    with pytest.raises(ValueError, match="clients_per_round"):
        build_stage3_config(dataset="uci_har", clients_per_modality=10, unit="repeat_01", scheduler="random", discovery_method=None, clients_per_round=0)
    with pytest.raises(ValueError, match="eval_every"):
        build_stage3_config(dataset="uci_har", clients_per_modality=10, unit="repeat_01", scheduler="random", discovery_method=None, eval_every=-1)


def test_clients_per_round_is_user_configurable_and_only_changes_training_path(tmp_path):
    cfg = build_stage3_config(
        dataset="uci_har",
        clients_per_modality=10,
        unit="repeat_01",
        scheduler="ours",
        discovery_method="isodata",
        clients_per_round=6,
        results_root=tmp_path,
    )
    assert "/training/original-results/uci_har/clients_per_modality_10/B6/repeat_01/ours_isodata/group_attention/seed_101" in cfg.output_dir
    assert cfg.stage1_dir.endswith("/partition/uci_har/clients_per_modality_10/repeat_01")
    assert cfg.pretrained_encoder_dir.endswith("/discovery/uci_har/clients_per_modality_10/repeat_01/fingerprints/client_encoders")
    assert cfg.assignment_path.endswith("/discovery/uci_har/clients_per_modality_10/repeat_01/methods/isodata/assignments.csv")


def test_training_run_scripts_sweep_clients_per_round_in_shell_loops():
    scripts = {
        Path("mytools/runs/3training.sh"): ("4 2 3", "8 4 5", "6 3 4"),
        Path("mytools/runs/nohup-datasets/uci_har.sh"): ("4 2 3",),
        Path("mytools/runs/nohup-datasets/mhealth.sh"): ("8 4 5",),
        Path("mytools/runs/nohup-datasets/pamap2.sh"): ("6 3 4",),
        Path("mytools/runs/nohup-datasets/iemocap.sh"): ("6 3 4",),
    }
    old_budget_vars = ("UCI_HAR_B", "MHEALTH_B", "PAMAP2_B", "IEMOCAP_B")

    for script, sweeps in scripts.items():
        text = script.read_text(encoding="utf-8")
        assert all(name not in text for name in old_budget_vars)
        assert "--clients-per-round $m" in text
        for sweep in sweeps:
            assert f"for m in {sweep}; do" in text


def test_assignment_full_join(tmp_path):
    path = tmp_path / "assignments.csv"
    path.write_text("client_id,pred_cluster\nc0,0\nc1,1\n", encoding="utf-8")
    assert read_assignments(path, {"c0", "c1"}) == {"c0": 0, "c1": 1}
    with pytest.raises(ValueError, match="assignment/client mismatch"):
        read_assignments(path, {"c0", "c2"})
    path.write_text("client_id,pred_cluster\nc0,0\nc0,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate client_id"):
        read_assignments(path, {"c0"})
    path.write_text("client_id,pred_cluster\n,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="blank client_id"):
        read_assignments(path, {"c0"})
    path.write_text("client_id,pred_cluster\nc0,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="blank pred_cluster"):
        read_assignments(path, {"c0"})


def test_stage3_loader_uses_manifest_and_assignments_without_truth(tmp_path, monkeypatch):
    stage1 = tmp_path / "partition"
    stage1.mkdir()
    (stage1 / "partition.json").write_text(json.dumps({
        "dataset": "uci_har",
        "unit": "repeat_01",
        "num_classes": 2,
        "clients_per_modality": 1,
        "modalities": [{"modality_name": "acc"}, {"modality_name": "gyro"}],
        "clients": [{"client_id": "c0", "sample_indices": [0]}, {"client_id": "c1", "sample_indices": [0]}],
    }), encoding="utf-8")
    assignments = tmp_path / "assignments.csv"
    assignments.write_text("client_id,pred_cluster\nc0,0\nc1,1\n", encoding="utf-8")
    monkeypatch.setattr("MSL.training.data.reconstruct_client_payloads", lambda *_: [
        {"client_id": "c0", "samples": torch.randn(2, 4), "labels": torch.tensor([0, 1]), "encoder_type": "sensor", "input_shape": [4]},
        {"client_id": "c1", "samples": torch.randn(2, 4), "labels": torch.tensor([0, 1]), "encoder_type": "sensor", "input_shape": [4]},
    ])
    monkeypatch.setattr("MSL.training.data.create_encoder", lambda *_: TinyEncoder())
    monkeypatch.setattr("MSL.training.data._load_encoder_checkpoint", lambda _dataset, payload, *_: TinyEncoder())
    cfg = build_stage3_config(
        dataset="uci_har",
        clients_per_modality=1,
        unit="repeat_01",
        scheduler="ours",
        discovery_method="isodata",
        results_root=str(tmp_path / "results"),
    )
    fingerprints = Path(cfg.pretrained_encoder_dir).parent
    fingerprints.mkdir(parents=True, exist_ok=True)
    (fingerprints / "standardized.csv").write_text("client_id,f0\nc0,0.1\nc1,-0.1\n", encoding="utf-8")
    cfg = cfg.__class__(**{**cfg.to_dict(), "stage1_dir": str(stage1), "assignment_path": str(assignments)})

    artifacts = load_stage3_artifacts(cfg, torch.device("cpu"))

    assert [client.client_id for client in artifacts.clients] == ["c0", "c1"]
    assert [client.pred_cluster for client in artifacts.clients] == [0, 1]


def test_stage3_pretrained_matched_initialization_is_scheduler_independent(tmp_path, monkeypatch):
    _write_stage3_manifest(tmp_path)
    _patch_tiny_stage3(monkeypatch)
    configs = {
        scheduler: build_stage3_config(
            dataset="uci_har",
            clients_per_modality=1,
            unit="repeat_01",
            scheduler=scheduler,
            discovery_method="isodata" if scheduler == "ours" else None,
            results_root=str(tmp_path),
            requested_device="cpu",
        )
        for scheduler in ["random", "ours", "oracle"]
    }

    client_states = {
        scheduler: {client.client_id: _state_signature(client.encoder) for client in load_stage3_artifacts(cfg, torch.device("cpu")).clients}
        for scheduler, cfg in configs.items()
    }
    server_states = {}
    for scheduler in configs:
        seed_all(stable_seed(configs[scheduler].seed, "server", "uci_har", "repeat_01", "group_attention"))
        server_states[scheduler] = _state_signature(Stage3Server("group_attention", 2, 0.2, fingerprint_dim=1))

    for scheduler in ["ours", "oracle"]:
        for client_id, reference in client_states["random"].items():
            assert client_states[scheduler][client_id].keys() == reference.keys()
            assert all(torch.equal(client_states[scheduler][client_id][key], reference[key]) for key in reference)
        assert all(torch.equal(server_states[scheduler][key], server_states["random"][key]) for key in server_states["random"])


def test_stage3_scheduler_truth_and_assignment_access_order(tmp_path, monkeypatch):
    _write_stage3_manifest(tmp_path)
    _patch_tiny_stage3(monkeypatch)
    monkeypatch.setattr("MSL.training.trainer.reconstruct_test_payload", lambda *_: {"unused": True})
    monkeypatch.setattr("MSL.training.trainer._evaluate_for_curve", lambda *_, **__: FAKE_EVAL)
    orders = {}

    for scheduler, method in [("random", None), ("ours", "isodata"), ("oracle", None)]:
        events = []

        def fake_read_truth(path):
            events.append("read_truth")
            return {"c0": (0, "acc"), "c1": (1, "gyro")}

        def fake_build_scheduler(name, clients, clients_per_round, seed, true_modality=None):
            events.append(f"build:{name}:{true_modality is not None}")
            return RandomScheduler([client.client_id for client in clients], clients_per_round, seed)

        monkeypatch.setattr("MSL.training.trainer.read_true_modality", fake_read_truth)
        monkeypatch.setattr("MSL.training.trainer.build_scheduler", fake_build_scheduler)
        cfg = build_stage3_config(
            dataset="uci_har",
            clients_per_modality=1,
            unit="repeat_01",
            scheduler=scheduler,
            discovery_method=method,
            clients_per_round=2,
            results_root=str(tmp_path),
            requested_device="cpu",
        )
        run_stage3_training(cfg, max_rounds=1, allow_existing_output=True)
        orders[scheduler] = events[:2]

    assert orders["random"] == ["build:random:False", "read_truth"]
    assert orders["ours"] == ["build:ours:False", "read_truth"]
    assert orders["oracle"] == ["read_truth", "build:oracle:True"]


def test_stage3_default_outputs_and_optional_checkpoint(tmp_path, monkeypatch):
    _write_stage3_manifest(tmp_path)
    _patch_tiny_stage3(monkeypatch)
    monkeypatch.setattr("MSL.training.trainer.reconstruct_test_payload", lambda *_: {"unused": True})
    monkeypatch.setattr("MSL.training.trainer._evaluate_for_curve", lambda *_, **__: FAKE_EVAL)
    expected = {"config.json", "training_log.csv", "posthoc_coverage.csv", "convergence.csv", "system.csv", "metrics_final.json", "run_summary.json"}

    cfg = build_stage3_config(
        dataset="uci_har",
        clients_per_modality=1,
        unit="repeat_01",
        scheduler="random",
        discovery_method=None,
        clients_per_round=2,
        results_root=str(tmp_path),
        requested_device="cpu",
    )
    run_stage3_training(cfg, max_rounds=1)
    run_dir = Path(cfg.output_dir)
    assert {path.name for path in run_dir.iterdir() if path.is_file()} == expected

    checkpoint_cfg = cfg.__class__(**{**cfg.to_dict(), "output_dir": str(tmp_path / "debug_checkpoint"), "save_checkpoint": True})
    run_stage3_training(checkpoint_cfg, max_rounds=1)
    assert {path.name for path in Path(checkpoint_cfg.output_dir).iterdir() if path.is_file()} == expected | {"checkpoint_final.pt"}


def test_schedulers_fixed_budget_cases_and_oracle_semantics():
    ids = [f"c{i}" for i in range(6)]
    assert len(set(RandomScheduler(ids, 3, seed=1).sample_round())) == 3
    groups = {f"c{i}": i % 4 for i in range(8)}
    assert len(FixedBudgetGroupRoundRobinScheduler(groups, 2, seed=1).sample_round()) == 2
    assert len(FixedBudgetGroupRoundRobinScheduler(groups, 4, seed=1).sample_round()) == 4
    assert len(FixedBudgetGroupRoundRobinScheduler(groups, 6, seed=1).sample_round()) == 6
    sched = FixedBudgetGroupRoundRobinScheduler(groups, 2, seed=1)
    assert sched.sample_round() != sched.sample_round()
    with pytest.raises(ValueError, match="1 <= B <= total_clients"):
        RandomScheduler(ids, 7)
    clients = [make_client(f"c{i}", group=i % 2) for i in range(6)]
    truth = {f"c{i}": (i % 3, f"m{i % 3}") for i in range(6)}
    assert len(build_scheduler("oracle", clients, 3, 1, truth).sample_round()) == 3


def test_common_label_intersection_non_common_excluded_and_all_labels_used():
    clients = [
        make_client("c0", labels=[0, 1, 2, 2]),
        make_client("c1", labels=[0, 1, 1]),
        make_client("c2", labels=[0, 1, 3]),
    ]
    batch = CommonLabelBinder(8, seed=1).bind(clients)
    assert batch.common_labels == [0, 1]
    assert set(batch.labels.tolist()) == {0, 1}
    assert sum(batch.per_label_counts.values()) == 8
    assert batch.n_valid_clients == 3
    assert batch.client_ids == ["c0", "c1", "c2"]


def test_batch_budget_preserved_and_remainder_rotates():
    binder = CommonLabelBinder(64, seed=1)
    labels = [0, 1, 2, 3, 4, 5]
    first = binder._allocate_counts(labels)
    second = binder._allocate_counts(labels)
    assert sum(first.values()) == 64
    assert max(first.values()) - min(first.values()) <= 1
    assert [label for label, count in first.items() if count == 11] == [0, 1, 2, 3]
    assert [label for label, count in second.items() if count == 11] == [0, 1, 4, 5]


def test_weak_binding_all_selected_clients_alignment_replacement_and_lengths():
    c0 = make_client("c0", labels=[0, 1])
    c1 = make_client("c1", labels=[0, 0, 1])
    c2 = make_client("c2", labels=[0, 1, 1])
    for client in [c0, c1, c2]:
        client.samples = torch.arange(len(client.labels) * 4, dtype=torch.float32).reshape(len(client.labels), 4)
        client.sequence_lengths = torch.arange(10, 10 + len(client.labels), dtype=torch.long)
    batch = CommonLabelBinder(7, seed=2).bind([c0, c1, c2])
    assert batch.common_labels == [0, 1]
    assert batch.per_label_counts == {0: 4, 1: 3}
    assert batch.labels.tolist() == [0, 0, 0, 0, 1, 1, 1]
    assert batch.n_valid_clients == 3
    assert all(sample.shape == (7, 4) for sample in batch.samples)
    assert all(lengths.shape == (7,) for lengths in batch.sequence_lengths)
    for sample, labels, lengths in zip(batch.samples, [c0.labels, c1.labels, c2.labels], batch.sequence_lengths):
        recovered_indices = (sample[:, 0].long() // 4).tolist()
        assert [int(labels[index]) for index in recovered_indices] == batch.labels.tolist()
        assert lengths.tolist() == [10 + index for index in recovered_indices]
    c0_indices = (batch.samples[0][:4, 0].long() // 4).tolist()
    assert len(set(c0_indices)) < len(c0_indices)


def test_common_label_empty_skips_without_dropping_selected_clients():
    clients = [make_client("c0", labels=[0]), make_client("c1", labels=[1])]
    batch = CommonLabelBinder(4, seed=1).bind(clients)
    assert batch.skipped_no_common_labels
    assert batch.client_ids == ["c0", "c1"]
    assert batch.n_valid_clients == 2
    assert batch.labels is None


def test_binding_cluster_isolation_static():
    source = inspect.getsource(CommonLabelBinder)
    assert "pred_cluster" not in source
    assert "hidden_modality" not in source
    assert "q_hat" not in source


def _loop_group_attention(fusion, x, mask, group_ids, prototypes):
    if group_ids.ndim == 1:
        group_ids = group_ids.unsqueeze(0).expand(x.shape[0], -1)
    if prototypes.ndim == 2:
        prototypes = prototypes.unsqueeze(0).expand(x.shape[0], -1, -1)
    conditioned = x + torch.tanh(fusion.prototype_encoder(prototypes.to(x.dtype)))
    per_batch_groups = []
    max_groups = 0
    for batch_index in range(x.shape[0]):
        valid_groups = torch.unique(group_ids[batch_index][mask[batch_index]], sorted=True)
        reps = []
        for group in valid_groups:
            members = mask[batch_index] & (group_ids[batch_index] == group)
            member_x = conditioned[batch_index][members]
            scores = fusion.within_group_score(member_x).squeeze(-1)
            weights = torch.softmax(scores, dim=0).unsqueeze(-1)
            reps.append((member_x * weights).sum(dim=0))
        per_batch_groups.append(reps)
        max_groups = max(max_groups, len(reps))
    group_outputs, group_masks = [], []
    for reps in per_batch_groups:
        stacked = torch.stack(reps, dim=0) if reps else x.new_zeros((0, x.shape[-1]))
        pad = max_groups - stacked.shape[0]
        if pad:
            stacked = torch.cat([stacked, x.new_zeros((pad, x.shape[-1]))], dim=0)
        group_outputs.append(stacked)
        group_masks.append(torch.tensor([True] * len(reps) + [False] * pad, dtype=torch.bool, device=x.device))
    if max_groups == 0:
        return x.new_zeros((x.shape[0], x.shape[-1]))
    group_set = torch.stack(group_outputs, dim=0)
    group_mask = torch.stack(group_masks, dim=0)
    group_scores = group_set.new_zeros(group_set.shape[:2])
    raw = fusion.across_group_score(group_set).squeeze(-1)
    group_scores = raw.masked_fill(~group_mask, torch.finfo(raw.dtype).min)
    group_weights = torch.softmax(group_scores, dim=1).unsqueeze(-1)
    return (group_set * group_weights).sum(dim=1)


def test_vectorized_fusion_matches_loop_implementation():
    torch.manual_seed(0)
    fusion = create_fusion("group_attention", fingerprint_dim=8)
    cases = [
        (
            torch.randn(3, 4, 128),
            torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool),
            torch.tensor([[0, 0, 1, 1], [0, 1, 1, 0], [0, 0, 0, 1]]),
            torch.randn(3, 4, 8),
        ),
        (
            torch.randn(5, 6, 128),
            torch.tensor(
                [
                    [1, 1, 1, 1, 0, 0],
                    [1, 0, 1, 0, 1, 0],
                    [1, 1, 1, 1, 1, 1],
                    [0, 0, 0, 0, 0, 0],
                    [1, 1, 0, 0, 0, 0],
                ],
                dtype=torch.bool,
            ),
            torch.tensor(
                [
                    [2, 4, 2, 7, 0, 1],
                    [3, 3, 3, 1, 1, 1],
                    [0, 1, 2, 3, 4, 5],
                    [9, 8, 7, 6, 5, 4],
                    [5, 5, 5, 5, 5, 5],
                ]
            ),
            torch.randn(5, 6, 8),
        ),
    ]
    for x, mask, group_ids, prototypes in cases:
        got = fusion(x, mask, group_ids, prototypes)
        expected = _loop_group_attention(fusion, x, mask, group_ids, prototypes)
        assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)


def test_fusion_shapes_mask_permutation_and_backward():
    torch.manual_seed(0)
    fusion = create_fusion("group_attention", fingerprint_dim=8)
    x = torch.randn(3, 4, 128, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    group_ids = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 0], [0, 0, 0, 1]])
    prototypes = torch.randn(3, 4, 8)
    out = fusion(x, mask, group_ids, prototypes)
    perm = torch.tensor([2, 0, 1, 3])
    out_perm = fusion(x[:, perm], mask[:, perm], group_ids[:, perm], prototypes[:, perm])
    assert out.shape == (3, 128)
    assert torch.allclose(out, out_perm, atol=1e-5)
    out.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_split_learning_one_step_cut_boundary_and_updates():
    clients = [make_client("c0"), make_client("c1"), make_client("c2")]
    server = Stage3Server("group_attention", 2, 0.0, fingerprint_dim=1)
    server_opt = torch.optim.AdamW(server.parameters(), lr=1e-3)
    before_server = [p.detach().clone() for p in server.parameters()]
    before_clients = {client.client_id: [p.detach().clone() for p in client.encoder.parameters()] for client in clients}
    weak = CommonLabelBinder(4, seed=1).bind(clients)
    group_ids = torch.arange(len(clients), dtype=torch.long)
    group_prototypes = torch.zeros(len(clients), 1)
    result = split_learning_step(server, server_opt, {c.client_id: c for c in clients}, weak, None, 5.0, group_ids=group_ids, group_prototypes=group_prototypes)
    assert result is not None
    assert weak.labels.shape == (4,)
    assert torch.stack([client.encoder(weak.samples[index]) for index, client in enumerate(clients)], dim=1).shape == (4, 3, 128)
    assert all(v > 0 for v in result.cut_grad_norms)
    assert set(result.updated_client_ids) == {"c0", "c1", "c2"}
    assert result.client_forward_seconds.keys() == {"c0", "c1", "c2"}
    assert result.client_backward_seconds.keys() == {"c0", "c1", "c2"}
    assert result.server_compute_seconds > 0
    assert any(not torch.equal(a, b) for a, b in zip(before_server, server.parameters()))
    for client in clients:
        assert any(not torch.equal(a, b) for a, b in zip(before_clients[client.client_id], client.encoder.parameters()))


def test_split_learning_skips_no_common_labels_without_updates():
    clients = [make_client("c0", labels=[0]), make_client("c1", labels=[1])]
    server = Stage3Server("group_attention", 2, 0.0, fingerprint_dim=1)
    server_opt = torch.optim.AdamW(server.parameters(), lr=1e-3)
    weak = CommonLabelBinder(4, seed=1).bind(clients)
    result = split_learning_step(server, server_opt, {c.client_id: c for c in clients}, weak, None, 5.0, group_ids=torch.arange(2), group_prototypes=torch.zeros(2, 1))
    assert result is None


def test_device_resolution_contract():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in {"cpu", "cuda", "mps"}
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA was requested"):
            resolve_device("cuda")


def test_client_token_evaluation_no_param_or_rng_mutation():
    clients = [make_client("c0", group=0), make_client("c1", group=1)]
    server = Stage3Server("group_attention", 2, 0.0, fingerprint_dim=1)
    test_payload = {"label": torch.tensor([0, 1]), "modality_names": ["m0", "m1"], "modalities": {"m0": torch.randn(2, 4), "m1": torch.randn(2, 4)}}
    fingerprints = {"c0": torch.zeros(1), "c1": torch.ones(1)}
    true_modality = {"c0": (0, "m0"), "c1": (1, "m1")}
    before = [p.detach().clone() for p in server.parameters()]
    rng_before = torch.get_rng_state()
    _, summary = evaluate_client_token_panels(
        server=server,
        clients=clients,
        standardized_fingerprints=fingerprints,
        fingerprint_dim=1,
        true_modality=true_modality,
        scheduler_name="random",
        clients_per_round=2,
        seed=101,
        num_panels=1,
        test_payload=test_payload,
        batch_size=2,
        device=torch.device("cpu"),
    )
    assert set(summary) >= {"accuracy_mean", "macro_f1_mean", "weighted_f1_mean", "num_panels"}
    assert all(torch.equal(a, b) for a, b in zip(before, server.parameters()))
    assert torch.equal(rng_before, torch.get_rng_state())


def test_checkpoint_roundtrip_contains_resume_state(tmp_path):
    clients = [make_client("c0"), make_client("c1")]
    server = Stage3Server("group_attention", 2, 0.0, fingerprint_dim=1)
    opt = torch.optim.AdamW(server.parameters(), lr=1e-3)
    sched = RandomScheduler(["c0", "c1"], 1, seed=1)
    path = tmp_path / "checkpoint_final.pt"
    save_checkpoint(path, round_index=1, clients=clients, server=server, server_optimizer=opt, scheduler=sched, config={"dataset": "x"}, protocol_version="p", encoder_banks={"m0": ["c0"]})
    payload = torch.load(path, map_location="cpu")
    assert payload["round"] == 1
    assert {"python", "numpy", "torch_cpu", "torch_cuda"} <= set(payload["rng_state"])
    assert "scheduler_state" in payload
    assert "evaluation_encoder_banks" in payload


def test_outputs_schema_constants(tmp_path):
    run_dir = tmp_path / "random" / "group_attention" / "seed_101"
    assert_run_dir_available(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        assert_run_dir_available(run_dir)


def _write_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _write_run_fixture(root: Path, dataset: str, unit: str, condition: str, macro_f1: float, curve_values: list[float]) -> None:
    run = root / "training" / "original-results" / dataset / "clients_per_modality_10" / "B8" / unit / condition / "group_attention" / "seed_101"
    run.mkdir(parents=True, exist_ok=True)
    scheduler, discovery = ("ours", "isodata") if condition == "ours_isodata" else (condition, None)
    final = {
        "dataset": dataset,
        "clients_per_modality": 10,
        "unit": unit,
        "scheduler": scheduler,
        "discovery_method": discovery,
        "fusion": "group_attention",
        "clients_per_round": 8,
        "seed": 101,
        "round": 200,
        "training_completed": True,
        "accuracy": macro_f1 + 0.1,
        "macro_f1": macro_f1,
        "weighted_f1": macro_f1 + 0.05,
        "num_test_samples": 12,
    }
    (run / "metrics_final.json").write_text(json.dumps(final), encoding="utf-8")
    (run / "run_summary.json").write_text(json.dumps({
        "successful_training_steps": 200,
        "skipped_training_steps": 0,
        "mean_true_modality_coverage": 0.9,
        "full_true_modality_coverage_rate": 0.8,
        "mean_scheduler_group_coverage": 0.7,
    }), encoding="utf-8")
    _write_rows(run / "convergence.csv", CONVERGENCE_FIELDS, [
        {
            "round": index * 5,
            "successful_steps": index * 5,
            "cumulative_training_seconds": float(index),
            "elapsed_wall_seconds": float(index) + 100.0,
            "accuracy": value + 0.1,
            "macro_f1": value,
            "weighted_f1": value + 0.05,
        }
        for index, value in enumerate(curve_values, start=1)
    ])
    _write_rows(run / "posthoc_coverage.csv", POSTHOC_FIELDS, [{
        "round": 1,
        "selected_client_ids_json": "[]",
        "true_modality_ids_json": "[]",
        "num_true_modalities_selected": 2,
        "total_true_modalities": 2,
        "true_modality_coverage": 1.0,
        "full_true_modality_coverage": 1,
        "per_true_modality_selected_json": "{}",
    }])


def test_training_output_schema_constants():
    assert "optimization_performed" in TRAINING_FIELDS
    assert "skip_reason" in TRAINING_FIELDS
    assert "scheduler_group_source" in TRAINING_FIELDS
    assert "participating_client_ids_json" in TRAINING_FIELDS
    assert "local_batch_size_per_client" in TRAINING_FIELDS
    assert "num_weak_sets" in TRAINING_FIELDS
    assert "weak_set_cardinality" in TRAINING_FIELDS
    assert "round_training_time_seconds" in TRAINING_FIELDS
    assert SYSTEM_FIELDS[0] == "round"
    assert "logical_round_seconds" in SYSTEM_FIELDS
    assert "update_owner_json" in SYSTEM_FIELDS
    assert "d2d_transfer_count" in SYSTEM_FIELDS
    assert "binding_label" not in TRAINING_FIELDS
    assert "binding_success" not in TRAINING_FIELDS
    assert "skipped_insufficient_clients" not in TRAINING_FIELDS
    assert "cumulative_training_seconds" in CONVERGENCE_FIELDS


def test_stable_seed_is_process_stable_and_distinguishes_roles():
    assert stable_seed(101, "client", "uci_har", "repeat_01", "client_000") == stable_seed(101, "client", "uci_har", "repeat_01", "client_000")
    assert stable_seed(101, "server", "uci_har", "repeat_01", "group_attention") != stable_seed(101, "client", "uci_har", "repeat_01", "client_000")


def test_evaluation_banks_from_truth():
    banks = evaluation_banks_from_truth({"c1": (0, "acc"), "c0": (0, "acc"), "c2": (1, "gyro")})
    assert banks == {"acc": ["c0", "c1"], "gyro": ["c2"]}
