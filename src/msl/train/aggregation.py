"""Predicted-cluster aggregation without inspecting modality identity."""
from __future__ import annotations
from collections import defaultdict
import torch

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
