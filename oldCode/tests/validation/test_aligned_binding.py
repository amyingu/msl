import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/validation"))
from aligned_binding import AlignedWindowBinder, attach_source_indices
from MSL.training.binding import CommonLabelBinder
from MSL.training.data import ClientState


def _client(client_id, windows, labels, samples):
    encoder = torch.nn.Linear(2, 2)
    client = ClientState(client_id, samples, labels, "toy", [2], encoder)
    client.source_indices = torch.tensor(windows, dtype=torch.long)
    return client


def test_aligned_binder_uses_the_same_source_window_on_every_client():
    a = _client("a", [10, 11, 12], torch.tensor([0, 1, 0]), torch.tensor([[1., 0.], [2., 0.], [3., 0.]]))
    b = _client("b", [11, 99, 10], torch.tensor([1, 7, 0]), torch.tensor([[4., 0.], [5., 0.], [6., 0.]]))
    binder = AlignedWindowBinder(batch_size=4, seed=0)
    batch = binder.bind([a, b])
    assert batch.skipped_no_common_labels is False
    assert batch.shared_windows == 2
    assert batch.samples[0].shape[0] == 4
    # Reconstruct source ids from unique sample values.
    a_value_to_window = {1.: 10, 2.: 11, 3.: 12}
    b_value_to_window = {4.: 11, 5.: 99, 6.: 10}
    for xa, xb in zip(batch.samples[0][:, 0].tolist(), batch.samples[1][:, 0].tolist()):
        assert a_value_to_window[xa] == b_value_to_window[xb]


def test_aligned_binder_skips_when_scheduled_clients_share_no_window():
    a = _client("a", [1, 2], torch.tensor([0, 1]), torch.zeros(2, 2))
    b = _client("b", [3, 4], torch.tensor([0, 1]), torch.zeros(2, 2))
    batch = AlignedWindowBinder(2, 0).bind([a, b])
    assert batch.skipped_no_common_labels is True
    assert batch.shared_windows == 0
    assert batch.labels is None


def test_attach_source_indices_reads_partition_only(tmp_path):
    (tmp_path / "partition.json").write_text(json.dumps({
        "clients": [{"client_id": "client_000", "sample_indices": [7, 8]}]
    }))
    client = _client("client_000", [0], torch.tensor([0]), torch.zeros(1, 2))
    attach_source_indices([client], tmp_path)
    assert client.source_indices.tolist() == [7, 8]


def test_pairing_entry_keeps_200_rounds_and_does_not_touch_production_binding(tmp_path, monkeypatch):
    import run_pamap2_pairing as runner
    observed = {}

    def fake_run(args, condition, *, protocol_extra, make_binder, after_load):
        cfg = runner.config(tmp_path / "weak")
        assert args.rounds == cfg.global_rounds == 200
        assert cfg.steps_per_round == 1
        artifacts = SimpleNamespace(clients=[])
        binder = make_binder(64, 101, artifacts, cfg)
        observed["binder"] = type(binder)
        observed["pairing"] = protocol_extra["pairing"]
        observed["oracle"] = protocol_extra["aligned_is_oracle_only"]

    monkeypatch.setattr(runner.probe, "run", fake_run)
    monkeypatch.setattr(runner, "_patch_config", lambda cfg: patch("builtins.len", len))
    runner.train(tmp_path, "weak", "correct")
    assert observed["binder"] is CommonLabelBinder
    assert observed["pairing"] == "weak"
    runner.train(tmp_path, "aligned", "correct")
    assert observed["binder"] is AlignedWindowBinder
    assert observed["oracle"] is True
