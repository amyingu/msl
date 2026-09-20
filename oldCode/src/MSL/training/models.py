"""Shared Stage 3 server model."""

from __future__ import annotations

import torch
from torch import nn

from MSL.training.fusion import create_fusion


class Stage3Server(nn.Module):
    def __init__(self, fusion: str, num_classes: int, dropout: float, fingerprint_dim: int | None = None):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.GELU())
        self.fusion = create_fusion(fusion, fingerprint_dim=fingerprint_dim)
        self.backbone = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Dropout(float(dropout)))
        self.classifier = nn.Linear(128, int(num_classes))

    def project(self, h: torch.Tensor) -> torch.Tensor:
        return self.projection(h)

    def forward_projected(
        self,
        z_set: torch.Tensor,
        mask: torch.Tensor,
        group_ids: torch.Tensor | None = None,
        group_prototypes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        fused = self.fusion(z_set, mask, group_ids, group_prototypes)
        return self.classifier(self.backbone(fused))

    def forward(
        self,
        h_set: torch.Tensor,
        mask: torch.Tensor,
        group_ids: torch.Tensor | None = None,
        group_prototypes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_projected(self.projection(h_set), mask, group_ids, group_prototypes)
