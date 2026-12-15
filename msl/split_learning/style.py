"""Local training augmentation for weakly paired ConvGRU sequences."""
from __future__ import annotations

import torch


@torch.no_grad()
def mix_sequence_style(x: torch.Tensor, lengths: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Blend valid-frame statistics with another utterance in the same client batch.

    Each utterance has probability 1/2 of borrowing up to half of a peer's
    channel means and standard deviations. Keep the first MFCC coefficient
    and the temporal pattern of the source. Caller supplies a private CPU RNG.
    """
    if x.ndim != 3 or min(x.shape) < 1 or not x.is_floating_point():
        raise ValueError("expected floating point sequences [batch, time, channels]")
    batch, steps, channels = x.shape
    if (not isinstance(lengths, torch.Tensor) or lengths.shape != (batch,)
            or lengths.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
        raise ValueError("expected one integer length per sequence")
    lengths = lengths.to(device=x.device, dtype=torch.long)
    if ((lengths < 1) | (lengths > steps)).any():
        raise ValueError("sequence length out of range")
    if (not isinstance(generator, torch.Generator) or generator.device.type != "cpu"
            or generator is torch.default_generator):
        raise ValueError("use a private CPU generator")

    padding = (torch.arange(steps, device=x.device)[None, :] >= lengths[:, None]).unsqueeze(-1)
    result = x.masked_fill(padding, 0.)
    if batch == 1 or channels == 1:
        return result

    # Each offset is nonzero, so the donor is uniform among the other rows.
    peer = (torch.arange(batch, device="cpu")
            + torch.randint(1, batch, (batch,), generator=generator, device="cpu")) % batch
    # The lower half of a uniform draw is itself uniform on [0, 0.5).
    draw = torch.rand(batch, generator=generator, device="cpu")
    weight = torch.where(draw < .5, draw, 0.)[:, None, None].to(x.device)
    peer = peer.to(x.device)

    values = result[..., 1:]
    if values.dtype in (torch.float16, torch.bfloat16):
        values = values.float()
    count = lengths[:, None, None]
    mean = values.sum(1, keepdim=True) / count
    centered = (values - mean).masked_fill(padding, 0.)
    std = (centered.square().sum(1, keepdim=True) / count).sqrt()
    # A constant source can shift its mean but has no temporal variation to scale.
    normalized = centered / std.clamp_min(1e-6)
    target = mean[peer] + normalized * std[peer]
    mixed = torch.lerp(values, target, weight.to(values.dtype))
    result[..., 1:] = mixed.masked_fill(padding, 0.)
    return result
