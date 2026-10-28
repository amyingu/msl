import copy

import pytest
import torch

from msl.d2d.runtime import D2DExecutionPlan, d2d_split_learning_step
from msl.models.encoders import create_encoder
from msl.split_learning.binding import WeakBatch
from msl.models.server import Stage3Server
from msl.split_learning.split_learning import split_learning_step
from msl.split_learning.common import ClientState


def _branch(client_states, server_state):
    clients = {}
    for client_id, state in client_states.items():
        encoder = create_encoder("uci_har", "temporal_conv_gru", [6, 16])
        encoder.load_state_dict(state)
        clients[client_id] = ClientState(
            client_id=client_id,
            samples=torch.empty(0),
            labels=torch.empty(0, dtype=torch.long),
            encoder=encoder,
            optimizer=torch.optim.AdamW(encoder.parameters(), lr=2e-4, weight_decay=1e-4),
        )
    server = Stage3Server(num_classes=2, dropout=0.2, num_slots=2)
    server.load_state_dict(server_state)
    optimizer = torch.optim.AdamW(server.parameters(), lr=2e-4, weight_decay=1e-4)
    return clients, server, optimizer


def _weak(samples):
    return WeakBatch(
        client_ids=["owner", "peer"],
        common_labels=[0, 1],
        per_label_counts={0: 2, 1: 2},
        samples=[value.clone() for value in samples],
        labels=torch.tensor([0, 0, 1, 1], dtype=torch.long),
        sequence_lengths=[None, None],
        mask=torch.ones((4, 2), dtype=torch.bool),
    )


def _assert_module_equal(left, right):
    left_state, right_state = left.state_dict(), right.state_dict()
    assert left_state.keys() == right_state.keys()
    for key in left_state:
        assert torch.equal(left_state[key], right_state[key]), key


def _assert_nested_equal(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_nested_equal(a, b)
    elif torch.is_tensor(left):
        assert torch.equal(left, right)
    else:
        assert left == right


@pytest.mark.parametrize("cut", [0, 1, 2])
def test_no_d2d_and_d2d_step_are_numerically_equivalent(cut):
    torch.manual_seed(17)
    initial_clients = {
        client_id: create_encoder("uci_har", "temporal_conv_gru", [6, 16]).state_dict()
        for client_id in ("owner", "peer")
    }
    initial_server = Stage3Server(num_classes=2, dropout=0.2, num_slots=2).state_dict()
    generator = torch.Generator().manual_seed(91)
    samples = [torch.randn((4, 6, 16), generator=generator) for _ in range(2)]
    group_ids = torch.tensor([0, 1], dtype=torch.long)

    clients_a, server_a, optimizer_a = _branch(copy.deepcopy(initial_clients), copy.deepcopy(initial_server))
    clients_b, server_b, optimizer_b = _branch(copy.deepcopy(initial_clients), copy.deepcopy(initial_server))

    torch.manual_seed(404)
    no_d2d = split_learning_step(
        server_a,
        optimizer_a,
        clients_a,
        _weak(samples),
        None,
        5.0,
        group_ids=group_ids,
        verify_client_updates=True,
    )
    torch.manual_seed(404)
    d2d = d2d_split_learning_step(
        server_b,
        optimizer_b,
        clients_b,
        _weak(samples),
        None,
        5.0,
        D2DExecutionPlan(owner_id="owner", helper_id="peer", cut=cut),
        group_ids=group_ids,
        verify_client_updates=True,
    )

    assert no_d2d is not None and d2d is not None
    assert no_d2d.loss == d2d.split.loss
    assert torch.equal(no_d2d.logits, d2d.split.logits)
    assert no_d2d.cut_grad_norms == d2d.split.cut_grad_norms
    _assert_module_equal(server_a, server_b)
    for client_id in clients_a:
        _assert_module_equal(clients_a[client_id].encoder, clients_b[client_id].encoder)
        _assert_nested_equal(
            clients_a[client_id].optimizer.state_dict(),
            clients_b[client_id].optimizer.state_dict(),
        )
    _assert_nested_equal(optimizer_a.state_dict(), optimizer_b.state_dict())
    assert d2d.trace.owner_id == "owner"
    assert d2d.trace.helper_id == "peer"
    assert d2d.trace.activation_bytes > 0
    assert d2d.trace.cut_gradient_bytes == d2d.trace.activation_bytes
    assert d2d.trace.suffix_state_bytes > 0
    assert d2d.trace.suffix_parameter_gradient_bytes > 0


def test_d2d_helper_must_be_scheduled():
    torch.manual_seed(22)
    initial_clients = {
        client_id: create_encoder("uci_har", "temporal_conv_gru", [6, 16]).state_dict()
        for client_id in ("owner", "peer")
    }
    initial_server = Stage3Server(num_classes=2, dropout=0.0, num_slots=2).state_dict()
    clients, server, optimizer = _branch(initial_clients, initial_server)
    samples = [torch.randn((4, 6, 16)) for _ in range(2)]
    try:
        d2d_split_learning_step(
            server,
            optimizer,
            clients,
            _weak(samples),
            None,
            5.0,
            D2DExecutionPlan(owner_id="owner", helper_id="idle_helper", cut=1),
            group_ids=torch.tensor([0, 1]),
        )
    except ValueError as exc:
        assert "scheduled" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("unscheduled helper was accepted")
