"""Modality-aware static descriptors and frozen HDC encodings.

Projection/Sinusoid and the randomness=0 MAP level interpolation are adapted
from TorchHD v5.8.4, commit 9d73e1bd1f169d718340dfd40aa1aa976faa3851.
Copyright (c) 2023 Mike Heddes, Igor Nunes, Pere Vergés, Denis Kleyko,
and Danny Abraham. MIT license: TORCHHD_LICENSE.txt.

Our changes: plain tensors/buffers rather than VSATensor/Parameters, local
RNGs, per-client train-only calibration, modality descriptors, bit packing.
The descriptors are MSL adaptations, NOT original MultimodalHD operations.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F

ENCODING_MODES = ("level", "projection", "sinusoid")


def modality_kind(dataset, modality):
    if dataset != "iemocap":
        return "sensor"
    if modality == "audio":
        return "mfcc"
    if modality in {"video", "text"}:
        return "embedding"
    raise ValueError(f"unknown IEMOCAP modality: {modality}")


def valid_sequence(x, lengths, layout):
    if x.ndim != 3 or layout not in {"channels_first", "time_first"}:
        raise ValueError("expected rank-3 sequence and a supported layout")
    values = x.transpose(1, 2) if layout == "channels_first" else x
    batch, time, _ = values.shape
    if time < 1:
        raise ValueError("empty sequence")
    if lengths is None:
        lengths = torch.full((batch,), time, dtype=torch.long, device=x.device)
    else:
        lengths = lengths.to(device=x.device, dtype=torch.long).reshape(-1)
    if len(lengths) != batch or torch.any(lengths < 1) or torch.any(lengths > time):
        raise ValueError("invalid sequence lengths")
    mask = torch.arange(time, device=x.device)[None, :] < lengths[:, None]
    values = values.float().masked_fill(~mask[..., None], 0)
    return values, lengths, mask


@torch.no_grad()
def modality_descriptor(x, lengths, layout, kind):
    """No learned feature extractor. Padding never contributes to statistics.

    Sensor: moments/range/differences/crossings, four coarse time means and
    four frequency-band energies. MFCC: mean/std/delta magnitude and four
    coarse time means. Contextual embeddings: masked mean/std, preserving
    feature coordinates instead of treating each coordinate as a sensor.
    """
    v, lengths, mask = valid_sequence(x, lengths, layout)
    denom = lengths[:, None].float()
    mean = v.sum(1) / denom
    centered = (v - mean[:, None]).masked_fill(~mask[..., None], 0)
    std = (centered.square().sum(1) / denom).sqrt()
    if kind == "embedding":
        return torch.cat((mean, std), -1)
    if kind not in {"sensor", "mfcc"}:
        raise ValueError(f"unknown descriptor kind: {kind}")
    delta = (v[:, 1:] - v[:, :-1]).masked_fill(~mask[:, 1:, None], 0)
    diff = delta.abs().sum(1) / (denom - 1).clamp_min(1)
    features = [mean, std, diff]
    if kind == "sensor":
        minimum = v.masked_fill(~mask[..., None], float("inf")).amin(1)
        maximum = v.masked_fill(~mask[..., None], -float("inf")).amax(1)
        rms = (v.square().sum(1) / denom).sqrt()
        crossings = ((v[:, 1:] * v[:, :-1] < 0) & mask[:, 1:, None]).float().sum(1) / (denom - 1).clamp_min(1)
        features.extend((minimum, maximum, rms, crossings))
    positions = torch.arange(v.shape[1], device=v.device)[None, :]
    for segment in range(4):
        # ceil boundaries cover short sequences without duplicating frames;
        # empty bins fall back to the valid whole-sequence mean.
        lo = (lengths * segment + 3) // 4
        hi = (lengths * (segment + 1) + 3) // 4
        part = (positions >= lo[:, None]) & (positions < hi[:, None])
        count = part.sum(1, keepdim=True)
        avg = v.masked_fill(~part[..., None], 0).sum(1) / count.clamp_min(1)
        features.append(torch.where(count > 0, avg, mean))
    if kind == "sensor":
        # Sensors use fixed windows in this repository. Requiring full lengths
        # prevents zero padding from silently changing their FFT frequency grid.
        if torch.any(lengths != v.shape[1]):
            raise ValueError("sensor FFT descriptor requires fixed, unpadded windows")
        power = torch.fft.rfft(centered, dim=1).abs().square() / v.shape[1] ** 2
        power = power[:, 1:]  # DC already represented by the mean
        for band in torch.tensor_split(power, 4, dim=1):
            features.append(band.sum(1).log1p())
    result = torch.cat(features, -1)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite modality descriptor")
    return result


def level_vectors(num_levels, dim, generator):
    """TorchHD MAP level(randomness=0): interpolate two random endpoints."""
    if num_levels < 2:
        raise ValueError("at least two levels required")
    endpoints = torch.randint(2, (2, dim), generator=generator, dtype=torch.int8) * 2 - 1
    threshold = torch.rand(dim, generator=generator)
    t = 1 - torch.arange(num_levels).float() / (num_levels - 1)
    return torch.where(threshold[None] < t[:, None], endpoints[0], endpoints[1])


def pack_bipolar(hv):
    if hv.shape[-1] % 8:
        raise ValueError("HD dimension must be divisible by 8")
    bits = (hv >= 0).to(torch.uint8).reshape(*hv.shape[:-1], -1, 8)
    shifts = torch.arange(8, device=hv.device, dtype=torch.uint8)
    return (bits << shifts).sum(-1).to(torch.uint8)


class ModalityHDCEncoder(nn.Module):
    """Immutable-after-calibration feature HDC; one packed HD token/client."""
    packed_channel_output = True

    def __init__(self, feature_dim, *, kind, layout, mode, seed, hd_dim=1000, num_levels=64):
        super().__init__()
        if mode not in ENCODING_MODES or hd_dim % 8:
            raise ValueError("invalid encoder mode or HD dimension")
        self.kind, self.layout, self.mode = kind, layout, mode
        self.hd_dim, self.num_levels = hd_dim, num_levels
        self.payload_bytes_per_sample = hd_dim // 8
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer("center", torch.zeros(feature_dim))
        self.register_buffer("scale", torch.ones(feature_dim))
        self.register_buffer("calibrated", torch.tensor(False))
        if mode == "level":
            self.register_buffer("levels", level_vectors(num_levels, hd_dim, generator))
            self.register_buffer("ids", torch.randint(2, (feature_dim, hd_dim), generator=generator, dtype=torch.int8) * 2 - 1)
        else:
            weight = torch.randn(hd_dim, feature_dim, generator=generator)
            self.register_buffer("weight", F.normalize(weight, dim=1))
            if mode == "sinusoid":
                self.register_buffer("bias", torch.rand(hd_dim, generator=generator) * (2 * math.pi))

    @torch.no_grad()
    def calibrate(self, training_features):
        if bool(self.calibrated):
            raise RuntimeError("static calibration is immutable once fitted")
        if training_features.ndim != 2 or training_features.shape[1] != self.center.numel():
            raise ValueError("wrong calibration feature shape")
        if not len(training_features) or not torch.isfinite(training_features).all():
            raise ValueError("invalid training features")
        self.center.copy_(training_features.mean(0))
        self.scale.copy_(training_features.std(0, unbiased=False).clamp_min(1e-4))
        self.calibrated.fill_(True)
        return self

    @torch.no_grad()
    def encode_features(self, features):
        if not bool(self.calibrated):
            raise RuntimeError("training-only calibration required")
        z = ((features - self.center) / self.scale).clamp(-3, 3)
        if self.mode == "level":
            bins = ((z + 3) / 6 * (self.num_levels - 1)).round().long()
            # Bound temporary [batch, feature, D] memory to at most 64 features.
            hv = torch.zeros(len(z), self.hd_dim, device=z.device, dtype=torch.int32)
            for start in range(0, z.shape[1], 64):
                hv += (self.levels[bins[:, start:start+64]] * self.ids[start:start+64]).sum(1, dtype=torch.int32)
            return hv.float()
        projected = F.linear(z, self.weight)
        return (torch.cos(projected + self.bias) * torch.sin(projected)
            if self.mode == "sinusoid" else projected)

    @torch.no_grad()
    def forward(self, x, lengths=None):
        features = modality_descriptor(x, lengths, self.layout, self.kind)
        return pack_bipolar(self.encode_features(features))[:, None, :]


@torch.no_grad()
def extract_features(samples, lengths, layout, kind, device, batch_size=128):
    return torch.cat([modality_descriptor(samples[i:i+batch_size].to(device),
        None if lengths is None else lengths[i:i+batch_size].to(device), layout, kind).cpu()
        for i in range(0, len(samples), batch_size)])
