"""HDC-only server adaptation; shared MSL server source remains unchanged."""

import torch
from torch import nn
from MSL.hdc.config import HD_DIM, OUTPUT_DIM


def unpack_channels(payload):
    """Little-endian packed bytes -> bipolar floats, performed on the server."""
    if payload.dtype != torch.uint8 or payload.ndim != 3:
        raise ValueError("expected uint8 [batch, channels, packed_hd_dim]")
    shifts = torch.arange(8, device=payload.device, dtype=torch.uint8)
    bits = ((payload[..., None] >> shifts) & 1).flatten(-2)
    return bits.float().mul_(2).sub_(1)


class ModalityHDCServer(nn.Module):
    """One static HD vector per client, projected before the unchanged core."""
    accepts_channel_payloads = True

    def __init__(self, core, hd_dim=HD_DIM):
        super().__init__()
        self.core = core
        self.hd_projection = nn.Sequential(nn.Linear(hd_dim, OUTPUT_DIM), nn.Tanh(), nn.LayerNorm(OUTPUT_DIM))

    def forward(self, payloads, mask, group_ids=None, group_prototypes=None):
        if any(p.ndim != 3 or p.shape[1] != 1 for p in payloads):
            raise ValueError("modality HDC requires one packed vector per client")
        hvs = torch.stack([unpack_channels(p)[:, 0] for p in payloads], 1)
        return self.core(self.hd_projection(hvs), mask, group_ids, group_prototypes)
