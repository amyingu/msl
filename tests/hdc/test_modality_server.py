"""Modality-HDC transport, server-only training, cache and checkpoint regression."""

from dataclasses import replace
from pathlib import Path
import json
import pytest
import torch
from MSL.hdc.modality import ModalityHDCEncoder, modality_descriptor
from MSL.hdc.models import ModalityHDCServer, unpack_channels
from MSL.hdc.selection import MODALITY_PROTOCOL_NAME
from MSL.hdc.trainer import encoder_digest, static_server_step
from MSL.training.binding import CommonLabelBinder
from MSL.training.data import ClientState, Stage3Artifacts
from MSL.training.models import Stage3Server


def encoder(channels=3, device="cpu"):
    features = modality_descriptor(torch.randn(12, channels, 8), None, "channels_first", "sensor")
    return ModalityHDCEncoder(features.shape[1], kind="sensor", layout="channels_first",
        mode="projection", seed=12).calibrate(features).to(device)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_transport_lossless_static_and_server_gradients(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    clients = []
    for i, channels in enumerate([3, 5]):
        e = encoder(channels, device)
        x = torch.randn(8, channels, 11, device=device)
        packed = e(x, None)
        features = modality_descriptor(x, None, "channels_first", "sensor")
        expected = torch.where(e.encode_features(features) >= 0, 1., -1.)
        assert packed.dtype == torch.uint8 and packed.shape == (8, 1, 125)
        assert torch.equal(unpack_channels(packed)[:, 0], expected)
        assert not list(e.parameters()) and not packed.requires_grad
        clients.append(ClientState(str(i), x.cpu(), torch.arange(8) % 2, "static_hdc",
            (channels, 11), e, None, pred_cluster=i))
    server = ModalityHDCServer(Stage3Server("group_attention", 2, 0., fingerprint_dim=1)).to(device)
    digest = encoder_digest(clients)
    before = server.hd_projection[0].weight.detach().clone()
    weak = CommonLabelBinder(8, 101).bind(clients)
    step = static_server_step(server, torch.optim.AdamW(server.parameters(), lr=.001),
        {c.client_id: c for c in clients}, weak, 5., torch.tensor([0, 1], device=device),
        torch.tensor([[0.], [1.]], device=device))
    assert step is not None and step.updated_client_ids == []
    assert not torch.equal(before, server.hd_projection[0].weight)
    assert encoder_digest(clients) == digest


def test_modality_runner_cache_checkpoint_accounting(tmp_path, monkeypatch):
    from MSL.hdc import trainer
    from MSL.hdc.evaluation import FrozenPanelEvaluation
    from MSL.training.config import build_stage3_config
    clients = [ClientState(str(i), torch.randn(12, c, 8), torch.arange(12) % 2,
        "static_hdc", (c, 8), encoder(c), None, pred_cluster=i) for i, c in enumerate([3, 5])]
    selected = {"selection_seconds": 0., "selected": {}}
    def run(cfg):
        return trainer.run_hdc_training(cfg, modality_selection=selected)
    artifacts = Stage3Artifacts(clients, 2, ["a", "b"], None,
        {"0": torch.tensor([0.]), "1": torch.tensor([1.])}, 1)
    truth = {"0": (0, "a"), "1": (1, "b")}
    payload = {"label": torch.arange(12) % 2,
        "modalities": {"a": torch.randn(12, 3, 8), "b": torch.randn(12, 5, 8)}}
    monkeypatch.setattr(trainer, "load_hdc_stage3_artifacts", lambda *a, **kw: (artifacts, []))
    monkeypatch.setattr(trainer, "read_true_modality", lambda p: truth)
    monkeypatch.setattr(trainer, "reconstruct_test_payload", lambda *a: payload)
    cfg = build_stage3_config(dataset="uci_har", clients_per_modality=1, unit="repeat_01",
        scheduler="ours", discovery_method="isodata", clients_per_round=2, global_rounds=2,
        output_root=tmp_path, requested_device="cpu", eval_every=1, save_checkpoint=True)
    result = run(cfg)
    out = Path(result["output_dir"])
    saved = torch.load(out / "checkpoint_final.pt", weights_only=False)
    assert saved["protocol_version"] == MODALITY_PROTOCOL_NAME
    model = ModalityHDCServer(Stage3Server("group_attention", 2, cfg.dropout, fingerprint_dim=1))
    model.load_state_dict(saved["server_state"])
    groups, prototypes = trainer._static_group_context(artifacts, cfg.scheduler, truth)
    cache = FrozenPanelEvaluation(cfg, artifacts, truth, payload, groups, prototypes, torch.device("cpu"))
    assert cache.packed and [t.shape[1] for t in cache.tokens] == [1, 1]
    assert cache.evaluate(model)["accuracy"] == result["metrics"]["accuracy"]
    assert result["summary"]["total_representation_upload_bytes"] == 2 * cfg.batch_size * 2 * 125
    protocol = json.loads((out / "hdc_protocol.json").read_text())
    assert protocol["client_payload_bytes_per_sample"] == {"0": 125, "1": 125}
    with pytest.raises(FileExistsError):
        run(cfg)
    repeated = run(replace(cfg, output_root=str(tmp_path / "repeat")))
    state = torch.load(Path(repeated["output_dir"]) / "checkpoint_final.pt", weights_only=False)["server_state"]
    for key, value in saved["server_state"].items():
        assert torch.equal(value, state[key])
