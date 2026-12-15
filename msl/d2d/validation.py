"""Small developer regression suite for the D2D execution and event clock."""
from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import torch

from msl.datasets.pipeline import read_true_modality
from msl.d2d.clock import StageCost, plan_scheduled_help, suffix_gradient_return_bytes, suffix_state_bytes
from msl.d2d.encoder_stages import legal_cuts
from msl.d2d.execution import D2DExecutionPlan, d2d_split_learning_step
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world
from msl.models.encoders import create_encoder
from msl.models.server import Stage3Server
from msl.protocol import DATASETS, NUM_CLASSES, TRAIN_DEFAULTS
from msl.split_learning.binding import CommonLabelBinder, WeakBatch
from msl.split_learning.common import ClientState, _load_clients, clustered_server_seed
from msl.split_learning.scheduling import canonicalize_groups
from msl.split_learning.step import split_learning_step


def _equal(left, right) -> None:
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError("state dictionary keys differ")
        for key in left:
            _equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise AssertionError("state sequence lengths differ")
        for first, second in zip(left, right):
            _equal(first, second)
    elif torch.is_tensor(left):
        if not torch.equal(left, right):
            raise AssertionError("tensor state differs")
    elif left != right:
        raise AssertionError(f"state differs: {left!r} != {right!r}")


def _branch(states: dict, server_state: dict, channels: int):
    clients = {}
    for client_id, state in states.items():
        encoder = create_encoder("uci_har", "temporal_conv_gru", [channels, 16])
        encoder.load_state_dict(state)
        clients[client_id] = ClientState(
            client_id=client_id, samples=torch.empty(0), labels=torch.empty(0, dtype=torch.long),
            encoder=encoder, optimizer=torch.optim.AdamW(encoder.parameters(), lr=2e-4, weight_decay=1e-4),
        )
    server = Stage3Server(num_classes=2, dropout=0.2, num_slots=2)
    server.load_state_dict(server_state)
    return clients, server, torch.optim.AdamW(server.parameters(), lr=2e-4, weight_decay=1e-4)


def _weak(samples: list[torch.Tensor]) -> WeakBatch:
    return WeakBatch(
        client_ids=["owner", "helper"], common_labels=[0, 1], per_label_counts={0: 2, 1: 2},
        samples=[sample.clone() for sample in samples], labels=torch.tensor([0, 0, 1, 1]),
        sequence_lengths=[None, None], mask=torch.ones((4, 2), dtype=torch.bool),
    )


def check_execution_equivalence() -> None:
    """Check all six UCI-HAR Owner/Cut paths against unsplit AdamW execution."""
    for channels, cut in ((6, 0), (6, 1), (6, 2), (3, 0), (3, 1), (3, 2)):
        torch.manual_seed(17 + channels)
        initial = {name: create_encoder("uci_har", "temporal_conv_gru", [channels, 16]).state_dict() for name in ("owner", "helper")}
        server_state = Stage3Server(2, 0.2, num_slots=2).state_dict()
        samples = [torch.randn(4, channels, 16, generator=torch.Generator().manual_seed(seed)) for seed in (91, 92)]
        plain_clients, plain_server, plain_optimizer = _branch(copy.deepcopy(initial), copy.deepcopy(server_state), channels)
        d2d_clients, d2d_server, d2d_optimizer = _branch(copy.deepcopy(initial), copy.deepcopy(server_state), channels)
        torch.manual_seed(404)
        plain = split_learning_step(plain_server, plain_optimizer, plain_clients, _weak(samples), None, 5.0, group_ids=torch.tensor([0, 1]))
        torch.manual_seed(404)
        offloaded = d2d_split_learning_step(d2d_server, d2d_optimizer, d2d_clients, _weak(samples), None, 5.0, D2DExecutionPlan("owner", "helper", cut), group_ids=torch.tensor([0, 1]))
        if plain is None or offloaded is None or plain.loss != offloaded.split.loss or not torch.equal(plain.logits, offloaded.split.logits):
            raise AssertionError(f"numerical split mismatch for channels={channels}, cut={cut}")
        for client_id in plain_clients:
            _equal(plain_clients[client_id].encoder.state_dict(), d2d_clients[client_id].encoder.state_dict())
            _equal(plain_clients[client_id].optimizer.state_dict(), d2d_clients[client_id].optimizer.state_dict())
        _equal(plain_server.state_dict(), d2d_server.state_dict())
        _equal(plain_optimizer.state_dict(), d2d_optimizer.state_dict())
        trace = offloaded.trace
        if trace.activation_bytes != trace.cut_gradient_bytes or trace.suffix_state_bytes != trace.suffix_parameter_gradient_bytes + trace.suffix_buffer_bytes:
            raise AssertionError(f"D2D byte accounting mismatch for channels={channels}, cut={cut}")


def check_prepared_cuts(dataset: str, root: Path, seed: int, *, server_updates: int = 1) -> list[dict]:
    """CPU regression on one real training batch, covering every modality and cut."""
    spec = DATASETS[dataset]
    truth = read_true_modality(root / "formal_modality.csv")
    clients = _load_clients(dataset, root, "isodata", torch.device("cpu"), spec)
    groups = canonicalize_groups({c.client_id: c.pred_cluster for c in clients})
    representatives = [min((c for c in clients if truth[c.client_id][1] == name),
                           key=lambda c: c.client_id) for name in spec["modalities"]]
    weak = CommonLabelBinder(spec["batch_size"], seed).bind(representatives)
    if weak.skipped_no_common_labels:
        raise ValueError("cannot check execution equivalence without a common training label")
    # Only model/optimizer state needs to be copied for the parallel branches.
    initial = {c.client_id: replace(c, samples=torch.empty(0), labels=torch.empty(0),
                                    sequence_lengths=None) for c in representatives}
    group_ids = torch.tensor([groups[cid] for cid in weak.client_ids])
    slots = len(set(groups.values()))
    torch.manual_seed(clustered_server_seed(seed, dataset, slots))
    server = Stage3Server(NUM_CLASSES[dataset], spec["dropout"], num_slots=slots)

    def run(plan=None):
        peers, model = copy.deepcopy((initial, server))
        optimizer = torch.optim.AdamW(model.parameters(), lr=spec["server_lr"],
                                      weight_decay=TRAIN_DEFAULTS["weight_decay"])
        args = (model, optimizer, peers, weak, None, TRAIN_DEFAULTS["max_grad_norm"])
        torch.manual_seed(seed)
        if plan is None:
            result = split_learning_step(*args, group_ids=group_ids, server_updates=server_updates)
        else:
            result = d2d_split_learning_step(*args, plan=plan, group_ids=group_ids, server_updates=server_updates).split

        def state(module, opt):
            return module.state_dict(), [p.grad for p in module.parameters()], opt.state_dict()

        return (result.logits, result.loss, result.cut_grad_norms, state(model, optimizer),
                {cid: state(c.encoder, c.optimizer) for cid, c in peers.items()})

    reference = run()
    checked = []
    for i, owner in enumerate(representatives):
        helper = representatives[(i + 1) % len(representatives)]
        for cut in legal_cuts(owner.encoder):
            plan = D2DExecutionPlan(owner.client_id, helper.client_id, cut)
            try:
                _equal(reference, run(plan))
            except AssertionError as exc:
                raise AssertionError(f"execution mismatch for {dataset}/{plan}") from exc
            checked.append(dict(modality=truth[owner.client_id][1], owner=owner.client_id, cut=cut))
    return checked


def check_clock_invariants() -> None:
    stages = [StageCost(0, "prefix", 1, 1, 4, 8, 16, 2), StageCost(1, "suffix", 1, 1, 4, 8, 32, 6)]
    if suffix_state_bytes(stages, 0) != 128 + 32 + 6 or suffix_gradient_return_bytes(stages, 0, 3) != (3 * 8 + 32 + 6 + 128, 32, 6):
        raise AssertionError("state, buffer, gradient, or protocol bytes are incomplete")
    expensive = [StageCost(0, "prefix", 1e6, 1e6, 64, 64, 1), StageCost(1, "suffix", 2e6, 2e6, 64, 64, 1e12)]
    ids = ["slow", "fast", "other"]
    base = assign_physical_world(ids, 101, load_config(), dataset="validation")
    world = replace(base, frequency_hz={"slow": 3e8, "fast": 2e9, "other": 1.5e9}, positions_m={"slow": (1000, 0), "fast": (1001, 0), "other": (1002, 0)}, client_server_distance_m={"slow": 1000, "fast": 1001, "other": 1002}, d2d_edges=(("fast", "slow"), ("other", "slow"), ("fast", "other")))
    _sync, _bars, plans, stats = plan_scheduled_help(ids, {name: expensive for name in ids}, {name: 4 for name in ids}, world, 1)
    if plans or stats.accepted_pairs:
        raise AssertionError("clock accepted a collaboration that cannot reduce the complete round")


def main() -> int:
    check_execution_equivalence()
    check_clock_invariants()
    print("D2D validation passed: 6 execution paths and clock/byte invariants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
