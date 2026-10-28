from torch import nn

from msl.split_learning.fusion import DynamicGroupConcatFusion, UniformMeanFusion


class Stage3Server(nn.Module):
    def __init__(self, num_classes: int, dropout: float, num_slots: int | None = None,
                 fusion_mode: str = "group_slots"):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.GELU())
        if fusion_mode == "group_slots":
            self.fusion = DynamicGroupConcatFusion(num_slots=int(num_slots))
        elif fusion_mode == "uniform_mean":
            self.fusion = UniformMeanFusion()
        else:
            raise ValueError(f"unknown fusion_mode={fusion_mode}")
        self.fusion_mode = fusion_mode
        self.backbone = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Dropout(float(dropout)))
        self.classifier = nn.Linear(128, int(num_classes))

    def project(self, h):
        return self.projection(h)

    def forward_projected(self, z_set, mask, group_ids=None, group_prototypes=None):
        fused = self.fusion(z_set, mask, group_ids, group_prototypes)
        return self.classifier(self.backbone(fused))

    def forward(self, h_set, mask, group_ids=None, group_prototypes=None):
        return self.forward_projected(self.projection(h_set), mask, group_ids, group_prototypes)
