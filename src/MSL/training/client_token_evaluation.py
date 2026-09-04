"""Formal paired-test evaluation with selected client tokens and fixed Stage2 prototypes."""

from __future__ import annotations

from collections import Counter
from statistics import mean, pstdev

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from MSL.training.data import group_prototypes_from_assignments
from MSL.training.evaluation import preserve_rng_state
from MSL.training.scheduling import FixedBudgetGroupRoundRobinScheduler, RandomScheduler, canonicalize_groups


def _metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "num_test_samples": int(len(y_true)),
    }


def build_client_token_panels(*, scheduler_name, clients, true_modality, clients_per_round, seed, num_panels):
    ids = [str(c.client_id) for c in clients]
    if scheduler_name == "random":
        scheduler = RandomScheduler(ids, clients_per_round, int(seed))
    elif scheduler_name == "oracle":
        scheduler = FixedBudgetGroupRoundRobinScheduler({cid: int(true_modality[cid][0]) for cid in ids}, clients_per_round, int(seed))
    elif scheduler_name == "ours":
        scheduler = FixedBudgetGroupRoundRobinScheduler({str(c.client_id): int(c.pred_cluster) for c in clients}, clients_per_round, int(seed))
    else:
        raise ValueError(f"unsupported scheduler_name={scheduler_name!r}")
    return [scheduler.sample_round() for _ in range(int(num_panels))]


def _static_group_context(clients, standardized_fingerprints, scheduler_name, true_modality):
    if scheduler_name == "random":
        return {}, {}
    if scheduler_name == "ours":
        groups = {}
        for client in clients:
            if client.pred_cluster is None:
                raise ValueError(f"missing predicted cluster for {client.client_id!r}")
            groups[str(client.client_id)] = int(client.pred_cluster)
    elif scheduler_name == "oracle":
        groups = {str(cid): int(value[0]) for cid, value in true_modality.items()}
    else:
        raise ValueError(f"unsupported scheduler_name={scheduler_name!r}")
    groups = canonicalize_groups(groups)
    return groups, group_prototypes_from_assignments(standardized_fingerprints, groups)


def panel_fusion_inputs(panel_client_ids, *, scheduler_name, static_groups, static_prototypes, fingerprint_dim, device):
    if scheduler_name == "random":
        return (
            torch.arange(len(panel_client_ids), dtype=torch.long, device=device),
            torch.zeros((len(panel_client_ids), int(fingerprint_dim)), dtype=torch.float32, device=device),
        )
    groups = [int(static_groups[cid]) for cid in panel_client_ids]
    return torch.tensor(groups, dtype=torch.long, device=device), torch.stack([static_prototypes[g] for g in groups], dim=0).to(device)


def panel_composition(panel_client_ids, *, clients_by_id, true_modality):
    names = [str(true_modality[cid][1]) for cid in panel_client_ids]
    counts = dict(sorted(Counter(names).items()))
    total = len({str(v[1]) for v in true_modality.values()})
    num = len(counts)
    predicted = [str(int(clients_by_id[cid].pred_cluster)) for cid in panel_client_ids if clients_by_id[cid].pred_cluster is not None]
    pcounts = dict(sorted(Counter(predicted).items()))
    return {
        "true_modality_names": names,
        "true_modality_counts": counts,
        "num_true_modalities": int(num),
        "total_true_modalities": int(total),
        "true_modality_coverage": float(num / total),
        "full_true_modality_coverage": bool(num == total),
        "predicted_group_counts": pcounts,
        "num_predicted_groups": int(len(pcounts)),
    }


def _build_test_loader(test_payload, batch_size: int, device):
    names = list(test_payload["modality_names"])
    tensors = [test_payload["modalities"][name].float() for name in names]
    lengths_payload = test_payload.get("modality_lengths")
    length_tensors = None if lengths_payload is None else [lengths_payload[name].long() for name in names]
    labels = test_payload["label"].long()
    dataset = TensorDataset(*(tensors + ([] if length_tensors is None else length_tensors) + [labels]))
    use_cuda = torch.device(device).type == "cuda"
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, pin_memory=use_cuda)
    return names, length_tensors, loader, use_cuda


def _set_eval_modes(server, clients_by_id):
    modes = {"server": server.training}
    modes.update({cid: client.encoder.training for cid, client in clients_by_id.items()})
    server.eval()
    for client in clients_by_id.values():
        client.encoder.eval()
    return modes


def _restore_modes(server, clients_by_id, modes):
    server.train(bool(modes["server"]))
    for cid, client in clients_by_id.items():
        client.encoder.train(bool(modes[cid]))


def evaluate_client_token_panel(*, server, clients_by_id, panel_client_ids, true_modality, scheduler_name, static_groups, static_prototypes, fingerprint_dim, test_payload, batch_size, device, max_batches=None):
    """Reference single-panel evaluator kept for regression/equivalence testing."""
    names, length_tensors, loader, use_cuda = _build_test_loader(test_payload, batch_size, device)
    modality_to_index = {str(name): i for i, name in enumerate(names)}
    modes = _set_eval_modes(server, clients_by_id)
    group_ids, group_prototypes = panel_fusion_inputs(
        panel_client_ids,
        scheduler_name=scheduler_name,
        static_groups=static_groups,
        static_prototypes=static_prototypes,
        fingerprint_dim=fingerprint_dim,
        device=device,
    )
    y_true, y_pred = [], []
    try:
        with preserve_rng_state(), torch.no_grad():
            for batch_index, batch in enumerate(loader):
                if max_batches is not None and batch_index >= int(max_batches):
                    break
                xs = list(batch[: len(names)])
                offset = len(names)
                lengths = [None] * len(names) if length_tensors is None else list(batch[offset : offset + len(names)])
                yb = batch[-1]
                xs_device = [x.to(device, non_blocking=use_cuda) for x in xs]
                lengths_device = [None if value is None else value.to(device, non_blocking=use_cuda) for value in lengths]
                tokens = []
                for cid in panel_client_ids:
                    modality_name = str(true_modality[cid][1])
                    index = modality_to_index[modality_name]
                    client = clients_by_id[cid]
                    h = client.encoder(xs_device[index], lengths_device[index])
                    tokens.append(server.project(h))
                z_set = torch.stack(tokens, dim=1)
                mask = torch.ones((z_set.shape[0], z_set.shape[1]), dtype=torch.bool, device=device)
                logits = server.forward_projected(z_set, mask, group_ids, group_prototypes)
                y_true.extend(yb.detach().cpu().tolist())
                y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())
    finally:
        _restore_modes(server, clients_by_id, modes)
    return _metrics(y_true, y_pred)


def evaluate_client_token_panels(*, server, clients, standardized_fingerprints, fingerprint_dim, true_modality, scheduler_name, clients_per_round, seed, num_panels, test_payload, batch_size, device, max_batches=None):
    """Evaluate all fixed panels with exact-equivalent per-batch token reuse.

    Within one checkpoint the model is frozen in eval mode. Each unique client
    therefore needs to encode a given paired-test minibatch only once, even if
    that client appears in multiple panels. Projected client tokens are cached
    only for the current minibatch, and all panels are fused in one batched
    server call. Nothing is cached across checkpoints, where model parameters
    may have changed.
    """
    clients_by_id = {str(c.client_id): c for c in clients}
    panels = build_client_token_panels(
        scheduler_name=scheduler_name,
        clients=clients,
        true_modality=true_modality,
        clients_per_round=clients_per_round,
        seed=seed,
        num_panels=num_panels,
    )
    if not panels:
        raise ValueError("num_panels must be positive")
    static_groups, static_prototypes = _static_group_context(clients, standardized_fingerprints, scheduler_name, true_modality)
    panel_inputs = [
        panel_fusion_inputs(
            panel,
            scheduler_name=scheduler_name,
            static_groups=static_groups,
            static_prototypes=static_prototypes,
            fingerprint_dim=fingerprint_dim,
            device=device,
        )
        for panel in panels
    ]
    panel_group_ids = torch.stack([item[0] for item in panel_inputs], dim=0)
    panel_group_prototypes = torch.stack([item[1] for item in panel_inputs], dim=0)
    unique_client_ids = sorted({cid for panel in panels for cid in panel})

    names, length_tensors, loader, use_cuda = _build_test_loader(test_payload, batch_size, device)
    modality_to_index = {str(name): i for i, name in enumerate(names)}
    modes = _set_eval_modes(server, clients_by_id)
    y_true = [[] for _ in panels]
    y_pred = [[] for _ in panels]

    try:
        with preserve_rng_state(), torch.no_grad():
            for batch_index, batch in enumerate(loader):
                if max_batches is not None and batch_index >= int(max_batches):
                    break
                xs = list(batch[: len(names)])
                offset = len(names)
                lengths = [None] * len(names) if length_tensors is None else list(batch[offset : offset + len(names)])
                yb = batch[-1]
                xs_device = [x.to(device, non_blocking=use_cuda) for x in xs]
                lengths_device = [None if value is None else value.to(device, non_blocking=use_cuda) for value in lengths]

                token_cache = {}
                for cid in unique_client_ids:
                    modality_name = str(true_modality[cid][1])
                    index = modality_to_index[modality_name]
                    client = clients_by_id[cid]
                    h = client.encoder(xs_device[index], lengths_device[index])
                    token_cache[cid] = server.project(h)

                # [P, N, B, D] -> [P*N, B, D], so all panels share one
                # group-attention/server invocation for this test minibatch.
                panel_tokens = torch.stack(
                    [torch.stack([token_cache[cid] for cid in panel], dim=1) for panel in panels],
                    dim=0,
                )
                num_panels_now, batch_n, panel_b, latent_dim = panel_tokens.shape
                flat_tokens = panel_tokens.reshape(num_panels_now * batch_n, panel_b, latent_dim)
                flat_mask = torch.ones((flat_tokens.shape[0], panel_b), dtype=torch.bool, device=device)
                flat_group_ids = panel_group_ids[:, None, :].expand(num_panels_now, batch_n, panel_b).reshape(num_panels_now * batch_n, panel_b)
                proto_dim = panel_group_prototypes.shape[-1]
                flat_group_prototypes = (
                    panel_group_prototypes[:, None, :, :]
                    .expand(num_panels_now, batch_n, panel_b, proto_dim)
                    .reshape(num_panels_now * batch_n, panel_b, proto_dim)
                )
                logits = server.forward_projected(flat_tokens, flat_mask, flat_group_ids, flat_group_prototypes)
                predictions = logits.argmax(dim=1).reshape(num_panels_now, batch_n).detach().cpu()
                labels_cpu = yb.detach().cpu().tolist()
                for panel_index in range(num_panels_now):
                    y_true[panel_index].extend(labels_cpu)
                    y_pred[panel_index].extend(predictions[panel_index].tolist())
    finally:
        _restore_modes(server, clients_by_id, modes)

    rows = []
    for idx, panel in enumerate(panels, start=1):
        metrics = _metrics(y_true[idx - 1], y_pred[idx - 1])
        rows.append({"panel": idx, "client_ids": panel, **panel_composition(panel, clients_by_id=clients_by_id, true_modality=true_modality), **metrics})

    summary = {"num_panels": len(rows)}
    for key in ("accuracy", "macro_f1", "weighted_f1"):
        values = [float(row[key]) for row in rows]
        summary[f"{key}_mean"] = float(mean(values))
        summary[f"{key}_std"] = float(pstdev(values)) if len(values) > 1 else 0.0
    summary["full_coverage_panel_fraction"] = float(mean([1.0 if row["full_true_modality_coverage"] else 0.0 for row in rows]))
    summary["mean_num_true_modalities"] = float(mean([row["num_true_modalities"] for row in rows]))
    full = [float(row["macro_f1"]) for row in rows if row["full_true_modality_coverage"]]
    incomplete = [float(row["macro_f1"]) for row in rows if not row["full_true_modality_coverage"]]
    summary["full_coverage_macro_f1_mean"] = None if not full else float(mean(full))
    summary["incomplete_coverage_macro_f1_mean"] = None if not incomplete else float(mean(incomplete))
    summary["full_minus_incomplete_macro_f1"] = None if not full or not incomplete else float(mean(full) - mean(incomplete))
    return rows, summary
