"""HDC-only smash adapter. Stage3Server fusion/backbone/classifier are unchanged."""

import torch
from torch import nn
from msl.baselines.hdc.config import HD_DIM, OUTPUT_DIM


def unpack_channels(payload):
    """Little-endian packed bytes -> bipolar floats, performed on the server."""
    if payload.dtype != torch.uint8 or payload.ndim != 3:
        raise ValueError("expected uint8 [batch, channels, packed_hd_dim]")
    shifts = torch.arange(8, device=payload.device, dtype=torch.uint8)
    bits = ((payload[..., None] >> shifts) & 1).flatten(-2)
    return bits.float().mul_(2).sub_(1)


class ModalityHDCServer(nn.Module):
    """Project source HDC channels, mean-pool per client, then unchanged MSL."""

    accepts_channel_payloads = True

    def __init__(self, core, hd_dim=HD_DIM):
        super().__init__()
        self.core = core
        self.hd_projection = nn.Linear(hd_dim, OUTPUT_DIM)

    def forward(self, payloads, mask, group_ids=None, group_prototypes=None):
        if any(p.ndim != 3 for p in payloads):
            raise ValueError("HDC smash must be [batch, channels, packed_hd_dim]")
        tokens = [torch.tanh(self.hd_projection(unpack_channels(payload))).mean(1) for payload in payloads]
        return self.core(torch.stack(tokens, 1), mask, group_ids, group_prototypes)
