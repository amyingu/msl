"""Opt-in group supervision and per-round encoder synchronization for IEMOCAP M1."""
from __future__ import annotations

import math

import torch
from torch import nn

from msl.models.encoders import LATENT_DIM
from msl.split_learning.fusion import slot_mean_pool


class GroupHeadServer(nn.Module):
    """Supervise each discovered slot as well as the fused prediction.

    Weights depend on prediction entropy only. Detaching them prevents a head
    from reducing its own contribution by becoming more uncertain.
    """
    auxiliary_weight = 0.75
    lr_factor = 10.
    excluded_slot = None

    def __init__(self, classes, slots):
        super().__init__()
        self.project = nn.LayerNorm(LATENT_DIM, elementwise_affine=False)
        self.heads = nn.ModuleList(nn.Linear(LATENT_DIM, classes) for _ in range(slots))
        self.classes = classes
        self.inference_rule = None

    def set_inference_rule(self, rule, calibration=None):
        """Attach optional post-hoc fusion in canonical group order for eval()."""
        from msl.split_learning.reliability import fuse
        if rule is not None:
            probe = torch.zeros(1, len(self.heads), self.classes)
            fuse(probe, torch.ones_like(probe[:, :, 0], dtype=torch.bool), rule, calibration)
        self.inference_rule = rule
        self.calibration = calibration

    def group_scores(self, features, mask, groups):
        if self.excluded_slot is not None:
            mask = mask & (groups != self.excluded_slot)
        if groups.ndim != 1 or groups.numel() != features.size(1) or not mask.any(1).all():
            raise ValueError("expected group IDs and at least one present client per row")
        slots = slot_mean_pool(features, mask, groups, len(self.heads))
        present = torch.stack([(mask & (groups == i)).any(1) for i in range(len(self.heads))], dim=1)
        scores = torch.stack([head(slots[:, i]) for i, head in enumerate(self.heads)], dim=1)
        return scores, present

    def _scores(self, features, mask, groups):
        scores, present = self.group_scores(features, mask, groups)
        with torch.no_grad():
            logp = scores.log_softmax(-1)
            entropy = -(logp.exp() * logp).sum(-1) / math.log(self.classes)
            weight = present * (2 - entropy).clamp(1., 2.)
            weight = weight / weight.norm(dim=1, keepdim=True)
        return (scores * weight.unsqueeze(-1)).sum(1), scores, present

    def forward_projected(self, features, mask, group_ids, group_prototypes=None):
        if self.inference_rule is not None and not self.training:
            from msl.split_learning.reliability import fuse
            scores, present = self.group_scores(features, mask, group_ids)
            return fuse(scores, present, self.inference_rule, self.calibration)
        return self._scores(features, mask, group_ids)[0]

    def forward(self, features, mask, group_ids, group_prototypes=None):
        return self.forward_projected(self.project(features), mask, group_ids)

    def supervised_fusion(self, features, mask, group_ids, labels, loss_fn):
        fused, scores, present = self._scores(self.project(features), mask, group_ids)
        single = loss_fn(scores[present], labels[:, None].expand_as(present)[present])
        joint = loss_fn(fused, labels)
        return fused, self.auxiliary_weight * single + (1 - self.auxiliary_weight) * joint


class ActiveEncoderSync:
    """Each group hands its most recent encoder to the next scheduled client.

    Only model parameters and buffers cross the logical client boundary. As
    with group averaging, first and second optimizer moments stay local and
    are cleared when installing a new group state.
    """
    def __init__(self, clients, groups):
        self.clients = clients
        self.groups = groups
        self.owners = {g: min(c for c in clients if groups[c] == g) for g in set(groups.values())}
        self.bytes_per_round = sum(t.numel() * t.element_size() for c in self.owners.values()
                                   for t in clients[c].encoder.state_dict().values())

    def prepare(self, selected):
        if sorted(self.groups[c] for c in selected) != sorted(self.owners):
            raise ValueError("active synchronization requires one client from every discovered group")
        for cid in selected:
            group = self.groups[cid]
            source = self.owners[group]
            if source != cid:
                self.clients[cid].encoder.load_state_dict(self.clients[source].encoder.state_dict())
            self.clients[cid].optimizer.state.clear()
            self.owners[group] = cid

    def panel(self, representatives):
        # Logical evaluation download of the current group state. Reuse
        # the resident copy without changing any other client's state.
        return [self.owners[self.groups[cid]] for cid in representatives]
