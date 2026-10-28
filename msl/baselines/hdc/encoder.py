"""MultimodalHD static encoder with a batched CPU/GPU implementation.

The mathematical path follows the authors' ``src/encoder.py`` at commit
229aaa0c8ed4c3c6259b02317dbaebc4caed9064:
value quantization -> level HV XOR channel-ID HV -> time permutation ->
sequential XOR.  Only batching, padding masks, packing, and device placement
are adaptations for MSL.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class EncoderConfig:
    hd_dim: int
    quantization_num: int
    flip_fraction: float
    seed: int = 100


def source_config(dataset: str) -> EncoderConfig:
    """Freeze source parameters and the declared IEMOCAP adaptation."""
    if dataset == "uci_har":
        return EncoderConfig(1000, 10, 0.01)
    if dataset in {"mhealth", "pamap2", "iemocap"}:
        return EncoderConfig(1000, 100, 0.02)
    raise KeyError(dataset)


def _pack_bits(bits: torch.Tensor) -> torch.Tensor:
    if bits.shape[-1] % 8:
        raise ValueError("HD dimension must be divisible by 8")
    grouped = bits.to(torch.uint8).reshape(*bits.shape[:-1], -1, 8)
    shifts = torch.arange(8, device=bits.device, dtype=torch.uint8)
    return (grouped << shifts).sum(-1).to(torch.uint8)


def _make_codebooks(total_features: int, cfg: EncoderConfig) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(int(cfg.seed))
    first = torch.randint(0, 2, (cfg.hd_dim,), generator=generator, dtype=torch.bool)
    levels = [first]
    num_flip = int(cfg.hd_dim * cfg.flip_fraction)
    for _ in range(cfg.quantization_num - 1):
        nxt = levels[-1].clone()
        indices = torch.randperm(cfg.hd_dim, generator=generator)[:num_flip]
        nxt[indices] = ~nxt[indices]
        levels.append(nxt)
    ids = torch.randint(0, 2, (int(total_features), cfg.hd_dim), generator=generator, dtype=torch.bool)
    return torch.stack(levels), ids


class MultimodalHDEncoder(nn.Module):
    """Frozen source-faithful encoder returning packed per-channel HVs."""

    packed_channel_output = True

    def __init__(
        self,
        *,
        dataset: str,
        num_features: int,
        feature_offset: int,
        total_features: int,
        value_min: float,
        value_max: float,
        layout: str,
        time_chunk: int = 16,
    ) -> None:
        super().__init__()
        if layout not in {"channels_first", "time_first"}:
            raise ValueError(f"unsupported layout {layout}")
        if num_features < 1 or feature_offset < 0 or feature_offset + num_features > total_features:
            raise ValueError("invalid feature slice")
        if not float(value_max) > float(value_min):
            raise ValueError("value_max must exceed value_min")
        cfg = source_config(dataset)
        levels, ids = _make_codebooks(total_features, cfg)
        self.dataset = dataset
        self.layout = layout
        self.num_features = int(num_features)
        self.feature_offset = int(feature_offset)
        self.hd_dim = int(cfg.hd_dim)
        self.quantization_num = int(cfg.quantization_num)
        self.time_chunk = int(time_chunk)
        self.payload_bytes_per_sample = self.num_features * self.hd_dim // 8
        self.register_buffer("level_hvs", levels)
        self.register_buffer("id_hvs", ids[feature_offset : feature_offset + num_features])
        self.register_buffer("value_min", torch.tensor(float(value_min), dtype=torch.float32))
        self.register_buffer("value_range", torch.tensor(float(value_max - value_min), dtype=torch.float32))

    def _time_first(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("MultimodalHD input must be rank-3")
        values = x.transpose(1, 2) if self.layout == "channels_first" else x
        if values.shape[-1] != self.num_features:
            raise ValueError(f"expected {self.num_features} features, got {values.shape[-1]}")
        return values.float()

    def _indices(self, values: torch.Tensor) -> torch.Tensor:
        # NumPy astype(int) in the source truncates toward zero. Inputs outside
        # train-only statistics are clipped solely to keep lookup in range.
        scaled = ((values.clamp(self.value_min, self.value_min + self.value_range) - self.value_min)
                  / self.value_range * self.quantization_num) - 1.0
        return torch.trunc(scaled).long().clamp(-self.quantization_num, self.quantization_num - 1)

    @torch.no_grad()
    def encode_reference(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Literal loop implementation used only as a semantic oracle."""
        values = self._time_first(x).cpu()
        batch, time, _ = values.shape
        if lengths is None:
            lengths_cpu = torch.full((batch,), time, dtype=torch.long)
        else:
            lengths_cpu = lengths.detach().cpu().long()
        levels, ids = self.level_hvs.cpu(), self.id_hvs.cpu()
        out = torch.zeros((batch, self.num_features, self.hd_dim), dtype=torch.bool)
        indices = self._indices(values.to(self.value_min.device)).cpu()
        for b in range(batch):
            for t in range(int(lengths_cpu[b])):
                bound = torch.logical_xor(levels[indices[b, t]], ids)
                out[b] = torch.logical_xor(out[b], torch.roll(bound, shifts=t, dims=-1))
        return _pack_bits(out)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        values = self._time_first(x)
        batch, time, _ = values.shape
        if lengths is None:
            lengths = torch.full((batch,), time, dtype=torch.long, device=values.device)
        else:
            lengths = lengths.to(device=values.device, dtype=torch.long).reshape(-1)
        if len(lengths) != batch or torch.any(lengths < 1) or torch.any(lengths > time):
            raise ValueError("invalid sequence lengths")
        indices = self._indices(values)
        accumulator = torch.zeros((batch, self.num_features, self.hd_dim), dtype=torch.bool, device=values.device)
        base = torch.arange(self.hd_dim, device=values.device)
        ids = self.id_hvs[None, None]
        for start in range(0, time, self.time_chunk):
            stop = min(time, start + self.time_chunk)
            chosen = self.level_hvs[indices[:, start:stop]]
            bound = torch.logical_xor(chosen, ids)
            shifts = torch.arange(start, stop, device=values.device)
            gather_index = (base[None, :] - shifts[:, None]) % self.hd_dim
            rolled = torch.gather(
                bound,
                -1,
                gather_index[None, :, None, :].expand(batch, -1, self.num_features, -1),
            )
            valid = torch.arange(start, stop, device=values.device)[None, :] < lengths[:, None]
            parity = (rolled & valid[:, :, None, None]).to(torch.uint8).sum(1) % 2
            accumulator.logical_xor_(parity.bool())
        return _pack_bits(accumulator)


class CachedPackedHDCEncoder(nn.Module):
    """Validate and forward a precomputed packed MultimodalHD payload."""

    packed_channel_output = True
    accepts_packed_input = True

    def __init__(self, num_features: int, hd_dim: int = 1000) -> None:
        super().__init__()
        if int(num_features) < 1 or int(hd_dim) < 1 or int(hd_dim) % 8:
            raise ValueError("invalid cached HDC shape")
        self.num_features = int(num_features)
        self.hd_dim = int(hd_dim)
        self.payload_bytes_per_sample = self.num_features * self.hd_dim // 8

    def forward(self, payload: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if lengths is not None:
            raise ValueError("cached HDC payload must not have sequence lengths")
        expected = (self.num_features, self.hd_dim // 8)
        if payload.dtype != torch.uint8 or payload.ndim != 3 or tuple(payload.shape[1:]) != expected:
            raise ValueError(f"expected cached uint8 payload [batch, {expected[0]}, {expected[1]}]")
        return payload
