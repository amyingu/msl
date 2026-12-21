"""Predicted-cluster aggregation without inspecting modality identity."""
from __future__ import annotations
from collections import defaultdict
import torch


def initialize_reference_encoders(clients_by_id, assignments, *, reference_ids=None):
    """Copy each cluster's chosen reference encoder, defaulting to the lowest ID.

    Compatibility is deliberately structural only: full state-dict key, shape,
    and dtype equality.  No true-modality label is read or inferred here.
    """
    buckets = defaultdict(list)
    for client_id, cluster in assignments.items():
        buckets[int(cluster)].append(str(client_id))
    if reference_ids is not None and (set(reference_ids) != set(buckets) or any(
            reference_ids[group] not in ids for group, ids in buckets.items())):
        raise ValueError("expected exactly one reference from each predicted cluster")
    audit = {"clusters": {}}
    with torch.no_grad():
        for cluster, member_ids in sorted(buckets.items()):
            member_ids = sorted(member_ids)
            reference_id = member_ids[0] if reference_ids is None else reference_ids[cluster]
            reference = clients_by_id[reference_id].encoder.state_dict()
            copied_clients, incompatible_clients, writes = [], [], 0
            for client_id in member_ids:
                if client_id == reference_id:
                    continue
                target_client = clients_by_id[client_id]
                target = target_client.encoder.state_dict()
                compatible = (
                    set(target) == set(reference)
                    and all(target[name].shape == reference[name].shape
                            and target[name].dtype == reference[name].dtype
                            for name in reference)
                )
                if not compatible:
                    incompatible_clients.append(client_id)
                    continue
                for name, value in reference.items():
                    target[name].copy_(value.to(target[name].device))
                if target_client.optimizer is not None:
                    target_client.optimizer.state.clear()
                copied_clients.append(client_id)
                writes += len(reference)
            audit["clusters"][cluster] = {
                "reference_client_id": reference_id,
                "members": member_ids,
                "fully_copied_clients": copied_clients,
                "incompatible_clients": incompatible_clients,
                "state_tensors_per_complete_copy": len(reference),
                "copied_tensor_writes": writes,
            }
    return audit

def aggregate_predicted_clusters(clients_by_id, assignments):
    """Average only same-name, same-shape floating tensors per predicted group.

    Heterogeneous input adapters remain local. Integer/bool buffers are kept
    local because averaging (or choosing an arbitrary client value) is not a
    meaningful synchronization rule. Optimizer state is reset only after a
    trainable parameter was changed.
    """
    buckets = defaultdict(list)
    for cid, cluster in assignments.items():
        buckets[int(cluster)].append(clients_by_id[cid])
    stats = {"aggregated": [], "incompatible": [], "clusters": {}}
    with torch.no_grad():
        for cluster, members in sorted(buckets.items()):
            states = [m.encoder.state_dict() for m in members]
            parameter_names = set().union(*(set(dict(m.encoder.named_parameters())) for m in members))
            changed, averaged, skipped = set(), 0, 0
            for key in sorted(set().union(*(set(state) for state in states))):
                compatible = [(i, state[key]) for i, state in enumerate(states) if key in state]
                values = [value for _, value in compatible]
                if len(values) < 2 or not all(value.shape == values[0].shape and value.dtype == values[0].dtype for value in values[1:]) or not torch.is_floating_point(values[0]):
                    skipped += 1
                    continue
                mean = torch.stack([value.to(dtype=torch.float64) for value in values]).mean(0).to(dtype=values[0].dtype)
                for index, value in compatible:
                    value.copy_(mean.to(device=value.device))
                    if key in parameter_names:
                        changed.add(index)
                averaged += 1
            for index in changed:
                optimizer = members[index].optimizer
                if optimizer is not None:
                    optimizer.state.clear()
            stats["clusters"][cluster] = {"members": len(members), "averaged_tensors": averaged, "incompatible_or_local_tensors": skipped, "updated_clients": len(changed)}
            # A singleton predicted cluster is already synchronized and is not
            # evidence of an incompatible heterogeneous group.
            (stats["aggregated"] if averaged or len(members) == 1 else stats["incompatible"]).append(cluster)
    return stats
