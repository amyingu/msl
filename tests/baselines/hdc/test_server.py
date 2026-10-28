"""MultimodalHD transport and server-only training."""

import pytest
import torch

from msl.baselines.hdc.config import PROTOCOL_NAME
from msl.baselines.hdc.encoder import MultimodalHDEncoder
from msl.baselines.hdc.models import ModalityHDCServer
from msl.baselines.hdc.train import HDCClient, hdc_server_step
from msl.split_learning.binding import CommonLabelBinder
from msl.models.server import Stage3Server


def encoder(channels, offset, device):
    return MultimodalHDEncoder(
        dataset="uci_har",
        num_features=channels,
        feature_offset=offset,
        total_features=5,
        value_min=-3.0,
        value_max=3.0,
        layout="channels_first",
    ).to(device)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_transport_static_clients_and_trainable_server(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    clients = {}
    offset = 0
    for index, channels in enumerate((2, 3)):
        model = encoder(channels, offset, device)
        offset += channels
        samples = torch.randn(8, channels, 12)
        clients[str(index)] = HDCClient(
            str(index), samples, torch.arange(8) % 2, model, pred_cluster=index
        )
        clients[str(index)].to_device(torch.device(device))
    server = ModalityHDCServer(Stage3Server(2, 0.0, num_slots=2)).to(device)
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
    assert all(not list(client.encoder.parameters()) for client in clients.values())
    assert PROTOCOL_NAME == "msl_multimodalhd_preencoded_v3"
