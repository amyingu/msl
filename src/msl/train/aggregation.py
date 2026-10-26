"""Periodic averaging strictly by predicted cluster, without modality labels."""
from __future__ import annotations
from collections import defaultdict
import torch

def aggregate_predicted_clusters(clients_by_id, assignments):
    buckets = defaultdict(list)
    for cid, cluster in assignments.items():
        buckets[int(cluster)].append(clients_by_id[cid])
    stats = {"aggregated": [], "incompatible": []}
    with torch.no_grad():
        for cluster, members in sorted(buckets.items()):
            states = [m.encoder.state_dict() for m in members]
            keys = list(states[0])
            if any(list(s) != keys or any(s[k].shape != states[0][k].shape or s[k].dtype != states[0][k].dtype for k in keys) for s in states[1:]):
                stats["incompatible"].append(cluster)
                continue
            averaged = {}
            for key in keys:
                values = [state[key] for state in states]
                if torch.is_floating_point(values[0]):
                    averaged[key] = torch.stack([v.to(dtype=torch.float64) for v in values]).mean(0).to(dtype=values[0].dtype)
                else:
                    averaged[key] = values[0].clone()
            for member in members:
                member.encoder.load_state_dict(averaged)
                if member.optimizer is not None:
                    member.optimizer.state.clear()
            stats["aggregated"].append(cluster)
    return stats
