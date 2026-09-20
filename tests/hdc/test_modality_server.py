"""Modality-HDC transport and server-only training."""

import pytest
import torch
from msl.hdc.config import PROTOCOL_NAME
from msl.hdc.modality import ModalityHDCEncoder, modality_descriptor
from msl.hdc.models import ModalityHDCServer, unpack_channels
from msl.hdc.train import HDCClient, hdc_server_step
from msl.train.binding import CommonLabelBinder
from msl.train.models import Stage3Server


def encoder(channels=3, device="cpu"):
    features = modality_descriptor(torch.randn(12, channels, 8), None, "channels_first", "sensor")
    return (
        ModalityHDCEncoder(features.shape[1], kind="sensor", layout="channels_first", mode="projection", seed=12)
        .calibrate(features)
        .to(device)
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_transport_lossless_static_and_server_gradients(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    clients = {}
    for i, channels in enumerate([3, 5]):
        e = encoder(channels, device)
        x = torch.randn(8, channels, 11, device=device)
        packed = e(x, None)
        features = modality_descriptor(x, None, "channels_first", "sensor")
        expected = torch.where(e.encode_features(features) >= 0, 1.0, -1.0)
        assert packed.dtype == torch.uint8 and packed.shape == (8, 1, 125)
        assert torch.equal(unpack_channels(packed)[:, 0], expected)
        assert not list(e.parameters()) and not packed.requires_grad
        clients[str(i)] = HDCClient(str(i), x.cpu(), torch.arange(8) % 2, e, pred_cluster=i)
        clients[str(i)].to_device(torch.device(device))
    server = ModalityHDCServer(Stage3Server(2, 0.0)).to(device)
    before = server.hd_projection.weight.detach().clone()
    weak = CommonLabelBinder(8, 101).bind(list(clients.values()))
    step = hdc_server_step(
        server,
        torch.optim.AdamW(server.parameters(), lr=0.001),
        clients,
        weak,
        5.0,
        torch.tensor([0, 1], device=device),
    )
    assert step is not None and step.updated_client_ids == []
    assert not torch.equal(before, server.hd_projection.weight)
    assert PROTOCOL_NAME == "static_hdc_holdout_v1"
    logits = server(
        [clients["0"].encoder(clients["0"].samples)],
        torch.ones(8, 1, dtype=torch.bool, device=device),
        torch.zeros(1, dtype=torch.long, device=device),
    )
    logits.sum().backward()
    assert clients["0"].encoder.weight.grad is None
