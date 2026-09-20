from torch import nn

from msl.protocol import NUM_SLOTS
from msl.train.fusion import GroupSlotConcatFusion


class Stage3Server(nn.Module):
    def __init__(self, num_classes: int, dropout: float, num_slots: int = NUM_SLOTS):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.GELU())
        self.fusion = GroupSlotConcatFusion(num_slots=int(num_slots))
        self.backbone = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Dropout(float(dropout)))
        self.classifier = nn.Linear(128, int(num_classes))

    def project(self, h):
        return self.projection(h)

    def forward_projected(self, z_set, mask, group_ids=None, group_prototypes=None):
        fused = self.fusion(z_set, mask, group_ids, group_prototypes)
        return self.classifier(self.backbone(fused))

    def forward(self, h_set, mask, group_ids=None, group_prototypes=None):
        return self.forward_projected(self.projection(h_set), mask, group_ids, group_prototypes)
