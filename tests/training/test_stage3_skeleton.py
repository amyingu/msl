from __future__ import annotations

import csv
import inspect
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from MSL.config.device import resolve_device
from MSL.training.aggregation import TARGET_RATIOS, aggregate_dataset_results, aggregate_final_metrics
from MSL.training.binding import CommonLabelBinder, WeakBatch
from MSL.training.checkpoint import load_checkpoint, save_checkpoint
from MSL.training.config import build_stage3_config
from MSL.training.convergence import analyze_curves
from MSL.training.data import ClientState, class_weights_from_training_labels, evaluation_banks_from_client_meta, read_assignments
from MSL.training.evaluation import evaluate_paired
from MSL.training.fusion import create_fusion
from MSL.training.logging import CONVERGENCE_FIELDS, POSTHOC_FIELDS, TRAINING_FIELDS, assert_run_dir_available, write_convergence_plots
from MSL.training.models import Stage3Server
from MSL.training.scheduling import FixedBudgetGroupRoundRobinScheduler, RandomScheduler, build_scheduler
from MSL.training.split_learning import split_learning_step


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(4, 128)

    def forward(self, x, lengths=None):
        return self.net(x.float())


def make_client(client_id: str, group: int = 0, hidden: int = 0, labels=None) -> ClientState:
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
        hidden_modality_id=hidden,
        hidden_modality_name=f"m{hidden}",
    )
    client.optimizer = torch.optim.AdamW(client.encoder.parameters(), lr=1e-3, weight_decay=1e-4)
    return client


def test_cli_config_validation():
    build_stage3_config(dataset="uci_har", clients_per_modality=10, unit="repeat_01", scheduler="ours", discovery_method="isodata", fusion="mean")
    with pytest.raises(ValueError, match="requires discovery_method"):
        build_stage3_config(dataset="uci_har", clients_per_modality=10, unit="repeat_01", scheduler="ours", discovery_method=None, fusion="mean")
    with pytest.raises(ValueError, match="must not use discovery_method"):
        build_stage3_config(dataset="uci_har", clients_per_modality=10, unit="repeat_01", scheduler="random", discovery_method="isodata", fusion="mean")
    with pytest.raises(ValueError, match="clients_per_round"):
        build_stage3_config(dataset="uci_har", clients_per_modality=10, unit="repeat_01", scheduler="random", discovery_method=None, fusion="mean", clients_per_round=0)
    with pytest.raises(ValueError, match="eval_every"):
        build_stage3_config(dataset="uci_har", clients_per_modality=10, unit="repeat_01", scheduler="random", discovery_method=None, fusion="mean", eval_every=-1)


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
    clients = [make_client(f"c{i}", group=i % 2, hidden=i % 3) for i in range(6)]
    assert len(build_scheduler("oracle", clients, 3, 1).sample_round()) == 3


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


@pytest.mark.parametrize("name", ["mean", "attention", "deepsets", "set_transformer"])
def test_fusion_shapes_mask_permutation_and_backward(name):
    torch.manual_seed(0)
    fusion = create_fusion(name)
    x = torch.randn(3, 4, 128, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    out = fusion(x, mask)
    perm = torch.tensor([2, 0, 1, 3])
    out_perm = fusion(x[:, perm], mask[:, perm])
    assert out.shape == (3, 128)
    assert torch.allclose(out, out_perm, atol=1e-5)
    out.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_split_learning_one_step_cut_boundary_and_updates():
    clients = [make_client("c0"), make_client("c1"), make_client("c2")]
    server = Stage3Server("mean", 2, 0.0)
    server_opt = torch.optim.AdamW(server.parameters(), lr=1e-3)
    before_server = [p.detach().clone() for p in server.parameters()]
    before_clients = {client.client_id: [p.detach().clone() for p in client.encoder.parameters()] for client in clients}
    weak = CommonLabelBinder(4, seed=1).bind(clients)
    result = split_learning_step(server, server_opt, {c.client_id: c for c in clients}, weak, None, 5.0)
    assert result is not None
    assert weak.labels.shape == (4,)
    assert torch.stack([client.encoder(weak.samples[index]) for index, client in enumerate(clients)], dim=1).shape == (4, 3, 128)
    assert all(v > 0 for v in result.cut_grad_norms)
    assert set(result.updated_client_ids) == {"c0", "c1", "c2"}
    assert any(not torch.equal(a, b) for a, b in zip(before_server, server.parameters()))
    for client in clients:
        assert any(not torch.equal(a, b) for a, b in zip(before_clients[client.client_id], client.encoder.parameters()))


def test_split_learning_skips_no_common_labels_without_updates():
    clients = [make_client("c0", labels=[0]), make_client("c1", labels=[1])]
    server = Stage3Server("mean", 2, 0.0)
    server_opt = torch.optim.AdamW(server.parameters(), lr=1e-3)
    weak = CommonLabelBinder(4, seed=1).bind(clients)
    result = split_learning_step(server, server_opt, {c.client_id: c for c in clients}, weak, None, 5.0)
    assert result is None


def test_device_resolution_contract():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in {"cpu", "cuda", "mps"}
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA was requested"):
            resolve_device("cuda")


def test_evaluation_encoder_bank_after_projection_no_param_or_rng_mutation(tmp_path):
    clients = [make_client("a0", hidden=0), make_client("a1", hidden=0), make_client("b0", hidden=1)]
    server = Stage3Server("mean", 2, 0.0)
    test_path = tmp_path / "test_multimodal.pt"
    torch.save({"label": torch.tensor([0, 1]), "modality_names": ["m0", "m1"], "modalities": {"m0": torch.randn(2, 4), "m1": torch.randn(2, 4)}, "modality_input_shapes": {"m0": [4], "m1": [4]}}, test_path)
    banks = {"m0": ["a0", "a1"], "m1": ["b0"]}
    before = [p.detach().clone() for p in server.parameters()]
    rng_before = torch.get_rng_state()
    metrics = evaluate_paired(server, {c.client_id: c for c in clients}, banks, test_path, 2, torch.device("cpu"))
    assert set(metrics) >= {"accuracy", "macro_f1", "weighted_f1", "num_test_samples"}
    assert all(torch.equal(a, b) for a, b in zip(before, server.parameters()))
    assert torch.equal(rng_before, torch.get_rng_state())


def test_checkpoint_roundtrip_contains_resume_state(tmp_path):
    clients = [make_client("c0"), make_client("c1")]
    server = Stage3Server("mean", 2, 0.0)
    opt = torch.optim.AdamW(server.parameters(), lr=1e-3)
    sched = RandomScheduler(["c0", "c1"], 1, seed=1)
    path = tmp_path / "checkpoint_final.pt"
    save_checkpoint(path, round_index=1, clients=clients, server=server, server_optimizer=opt, scheduler=sched, config={"dataset": "x"}, protocol_version="p", encoder_banks={"m0": ["c0"]})
    payload = load_checkpoint(path, clients=clients, server=server, server_optimizer=opt, scheduler=sched, device=torch.device("cpu"))
    assert payload["round"] == 1
    assert {"python", "numpy", "torch_cpu", "torch_cuda"} <= set(payload["rng_state"])
    assert "scheduler_state" in payload
    assert "evaluation_encoder_banks" in payload


def test_outputs_convergence_and_aggregation(tmp_path):
    run_dir = tmp_path / "random" / "mean" / "seed_101"
    assert_run_dir_available(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        assert_run_dir_available(run_dir)
    rows = analyze_curves({"ours": [{"round": "5", "cumulative_training_seconds": "1.0", "macro_f1": "0.8"}]}, 1.0)
    assert rows[0]["target_reached"] is True
    assert TARGET_RATIOS == (0.60, 0.75, 0.90)
    assert [row["target_ratio"] for row in rows] == [0.60, 0.75, 0.90]
    write_convergence_plots(run_dir, [{"round": 5, "accuracy": 0.5, "macro_f1": 0.6, "weighted_f1": 0.7}])
    assert (run_dir / "convergence_macro_f1.png").exists()
    metrics = []
    for i, value in enumerate([0.5, 0.7]):
        path = tmp_path / f"m{i}.json"
        path.write_text(json.dumps({"accuracy": value, "macro_f1": value, "weighted_f1": value}), encoding="utf-8")
        metrics.append(path)
    assert aggregate_final_metrics(metrics)["n_units"] == 2


def _write_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _write_run_fixture(root: Path, dataset: str, unit: str, condition: str, macro_f1: float, curve_values: list[float]) -> None:
    run = root / "training" / dataset / "clients_per_modality_10" / unit / condition / "mean" / "seed_101"
    run.mkdir(parents=True, exist_ok=True)
    scheduler, discovery = ("ours", "isodata") if condition == "ours_isodata" else (condition, None)
    final = {
        "dataset": dataset,
        "clients_per_modality": 10,
        "unit": unit,
        "scheduler": scheduler,
        "discovery_method": discovery,
        "fusion": "mean",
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


def test_aggregation_outputs_targets_and_missing_unit_fail_fast(tmp_path):
    dataset = "uci_har"
    for unit in [f"repeat_{index:02d}" for index in range(1, 6)]:
        _write_run_fixture(tmp_path, dataset, unit, "oracle", 1.0, [0.5, 0.7, 0.8])
        _write_run_fixture(tmp_path, dataset, unit, "random", 0.7, [0.5, 0.61, 0.74])
        _write_run_fixture(tmp_path, dataset, unit, "ours_isodata", 0.9, [0.59, 0.76, 0.91])

    result = aggregate_dataset_results(dataset=dataset, clients_per_modality=10, fusion="mean", clients_per_round=8, results_root=tmp_path)
    out = Path(result["output_dir"])
    for name in [
        "final_metrics_summary.csv",
        "convergence_summary.csv",
        "target_per_unit.csv",
        "target_summary.csv",
        "coverage_summary.csv",
        "aggregate_manifest.json",
    ]:
        assert (out / name).exists()

    target_rows = list(csv.DictReader((out / "target_per_unit.csv").open(newline="", encoding="utf-8")))
    assert sorted({float(row["target_ratio"]) for row in target_rows}) == [0.60, 0.75, 0.90]
    random_90 = next(row for row in target_rows if row["unit"] == "repeat_01" and row["condition"] == "random" and float(row["target_ratio"]) == 0.90)
    assert random_90["target_reached"] == "False"
    assert random_90["first_round"] == ""
    assert random_90["training_time_seconds"] == ""
    ours_75 = next(row for row in target_rows if row["unit"] == "repeat_01" and row["condition"] == "ours_isodata" and float(row["target_ratio"]) == 0.75)
    assert float(ours_75["target_value"]) == pytest.approx(0.75)
    assert ours_75["first_round"] == "10"
    assert float(ours_75["training_time_seconds"]) == 2.0

    summary_rows = list(csv.DictReader((out / "target_summary.csv").open(newline="", encoding="utf-8")))
    random_90_summary = next(row for row in summary_rows if row["condition"] == "random" and float(row["target_ratio"]) == 0.90)
    assert random_90_summary["n_units"] == "5"
    assert random_90_summary["n_reached"] == "0"
    assert float(random_90_summary["reach_rate"]) == 0.0

    manifest = json.loads((out / "aggregate_manifest.json").read_text(encoding="utf-8"))
    assert manifest["target_ratios"] == [0.6, 0.75, 0.9]
    assert manifest["target_definition"] == "per_unit_oracle_final_ratio"

    incomplete = tmp_path / "incomplete"
    _write_run_fixture(incomplete, dataset, "repeat_01", "oracle", 1.0, [1.0])
    with pytest.raises(FileNotFoundError, match="missing formal Stage3 units"):
        aggregate_dataset_results(dataset=dataset, clients_per_modality=10, fusion="mean", clients_per_round=8, results_root=incomplete)


def test_training_output_schema_constants():
    assert "optimization_performed" in TRAINING_FIELDS
    assert "skip_reason" in TRAINING_FIELDS
    assert "scheduler_group_source" in TRAINING_FIELDS
    assert "participating_client_ids_json" in TRAINING_FIELDS
    assert "local_batch_size_per_client" in TRAINING_FIELDS
    assert "num_weak_sets" in TRAINING_FIELDS
    assert "weak_set_cardinality" in TRAINING_FIELDS
    assert "binding_label" not in TRAINING_FIELDS
    assert "skipped_insufficient_clients" not in TRAINING_FIELDS
    assert "cumulative_training_seconds" in CONVERGENCE_FIELDS
