"""Shared client encoder architectures for Stage 2 and later stages."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

LATENT_DIM = 128


@dataclass(frozen=True)
class EncoderSpec:
    encoder_type: str
    conv_channels: tuple[int, ...] = ()
    kernel_sizes: tuple[int, ...] = ()
    gru_hidden_dim: int = 128
    gru_layers: int = 2
    bidirectional: bool = True
    pooling: str = "attention"
    dropout: float = 0.2


DATASET_ENCODERS: dict[str, dict[str, EncoderSpec]] = {
    "uci_har": {
        "temporal_conv_gru": EncoderSpec("temporal_conv_gru", (64, 128, 128), (7, 5, 3), 128, 2, True, "attention", 0.2),
        "time_series": EncoderSpec("temporal_conv_gru", (64, 128, 128), (7, 5, 3), 128, 2, True, "attention", 0.2),
    },
    "mhealth": {
        "temporal_conv_gru": EncoderSpec("temporal_conv_gru", (64, 128, 128), (7, 5, 3), 128, 2, True, "attention", 0.15),
        "time_series": EncoderSpec("temporal_conv_gru", (64, 128, 128), (7, 5, 3), 128, 2, True, "attention", 0.15),
    },
    "pamap2": {
        "temporal_conv_gru": EncoderSpec("temporal_conv_gru", (64, 128, 256), (7, 5, 3), 128, 2, True, "attention", 0.2),
        "time_series": EncoderSpec("temporal_conv_gru", (64, 128, 256), (7, 5, 3), 128, 2, True, "attention", 0.2),
    },
    "iemocap": {
        "conv_gru": EncoderSpec("conv_gru", (64, 128, 256), (5,), 256, 2, True, "attention", 0.2),
        "gru": EncoderSpec("gru", (), (), 256, 2, True, "attention", 0.2),
    },
}


def _length_mask(lengths: torch.Tensor | None, max_len: int, device: torch.device) -> torch.Tensor | None:
    if lengths is None:
        return None
    lengths = lengths.to(device=device, dtype=torch.long).clamp(min=1, max=max_len)
    steps = torch.arange(max_len, device=device).unsqueeze(0)
    return steps < lengths.unsqueeze(1)


def _validated_lengths(lengths: torch.Tensor, batch_size: int, max_len: int, device: torch.device) -> torch.Tensor:
    lengths = lengths.to(device=device, dtype=torch.long).view(-1)
    if int(lengths.numel()) != int(batch_size):
        raise ValueError(f"sequence_lengths count mismatch: expected {batch_size}, got {lengths.numel()}")
    return lengths.clamp(min=1, max=int(max_len))


def _zero_padded_timesteps(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    mask = _length_mask(lengths, x.shape[1], x.device)
    if mask is None:
        return x
    return x.masked_fill(~mask.unsqueeze(-1), 0.0)


def _length_aware_gru(gru: nn.GRU, x: torch.Tensor, lengths: torch.Tensor | None) -> torch.Tensor:
    if lengths is None:
        y, _ = gru(x)
        return y
    valid_lengths = _validated_lengths(lengths, x.shape[0], x.shape[1], x.device)
    packed = pack_padded_sequence(x, valid_lengths.cpu(), batch_first=True, enforce_sorted=False)
    packed_y, _ = gru(packed)
    y, _ = pad_packed_sequence(packed_y, batch_first=True, total_length=x.shape[1])
    return y


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        scores = self.score(x).squeeze(-1)
        mask = _length_mask(lengths, x.shape[1], x.device)
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (x * weights).sum(dim=1)


class TemporalConvGRU(nn.Module):
    def __init__(self, input_channels: int, spec: EncoderSpec):
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = int(input_channels)
        for out_channels, kernel_size in zip(spec.conv_channels, spec.kernel_sizes):
            padding = int(kernel_size) // 2
            layers.extend(
                [
                    nn.Conv1d(in_channels, int(out_channels), kernel_size=int(kernel_size), padding=padding),
                    nn.BatchNorm1d(int(out_channels)),
                    nn.ReLU(),
                    nn.Dropout(float(spec.dropout)),
                ]
            )
            in_channels = int(out_channels)
        self.conv = nn.Sequential(*layers)
        self.gru = nn.GRU(
            input_size=in_channels,
            hidden_size=int(spec.gru_hidden_dim),
            num_layers=int(spec.gru_layers),
            batch_first=True,
            bidirectional=bool(spec.bidirectional),
            dropout=float(spec.dropout) if int(spec.gru_layers) > 1 else 0.0,
        )
        gru_dim = int(spec.gru_hidden_dim) * (2 if spec.bidirectional else 1)
        self.pool = AttentionPool(gru_dim)
        self.proj = nn.Linear(gru_dim, LATENT_DIM)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        y = self.conv(x.float())
        y = y.transpose(1, 2)
        y, _ = self.gru(y)
        return self.proj(self.pool(y, lengths))


class ConvGRUSequence(nn.Module):
    def __init__(self, input_dim: int, spec: EncoderSpec):
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = int(input_dim)
        kernel_size = int(spec.kernel_sizes[0])
        for out_channels in spec.conv_channels:
            layers.extend(
                [
                    nn.Conv1d(in_channels, int(out_channels), kernel_size=kernel_size, padding=kernel_size // 2),
                    nn.BatchNorm1d(int(out_channels)),
                    nn.ReLU(),
                    nn.Dropout(float(spec.dropout)),
                ]
            )
            in_channels = int(out_channels)
        self.conv = nn.Sequential(*layers)
        self.gru = nn.GRU(
            input_size=in_channels,
            hidden_size=int(spec.gru_hidden_dim),
            num_layers=int(spec.gru_layers),
            batch_first=True,
            bidirectional=bool(spec.bidirectional),
            dropout=float(spec.dropout) if int(spec.gru_layers) > 1 else 0.0,
        )
        gru_dim = int(spec.gru_hidden_dim) * (2 if spec.bidirectional else 1)
        self.pool = AttentionPool(gru_dim)
        self.proj = nn.Linear(gru_dim, LATENT_DIM)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        y = x.float().transpose(1, 2)
        if lengths is not None:
            y = _zero_padded_timesteps(y.transpose(1, 2), lengths).transpose(1, 2)
        y = self.conv(y).transpose(1, 2)
        y = _length_aware_gru(self.gru, y, lengths)
        return self.proj(self.pool(y, lengths))


class GRUSequence(nn.Module):
    def __init__(self, input_dim: int, spec: EncoderSpec):
        super().__init__()
        self.gru = nn.GRU(
            input_size=int(input_dim),
            hidden_size=int(spec.gru_hidden_dim),
            num_layers=int(spec.gru_layers),
            batch_first=True,
            bidirectional=bool(spec.bidirectional),
            dropout=float(spec.dropout) if int(spec.gru_layers) > 1 else 0.0,
        )
        gru_dim = int(spec.gru_hidden_dim) * (2 if spec.bidirectional else 1)
        self.pool = AttentionPool(gru_dim)
        self.proj = nn.Linear(gru_dim, LATENT_DIM)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        y = _length_aware_gru(self.gru, x.float(), lengths)
        return self.proj(self.pool(y, lengths))


class TemporalMean(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1)


class ProjectedGRU(nn.Module):
    """Fixed-length frame sequences from frozen audio and face extractors."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(input_dim, LATENT_DIM), nn.ReLU())
        self.gru = nn.GRU(LATENT_DIM, LATENT_DIM, batch_first=True)
        self.pool = TemporalMean()

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if lengths is not None:
            raise ValueError("ProjectedGRU expects complete, unpadded frames")
        y, _ = self.gru(self.project(x.float()))
        return self.pool(y)


def encoder_spec(dataset: str, encoder_type: str) -> EncoderSpec:
    dataset_key = str(dataset)
    type_key = str(encoder_type)
    try:
        return DATASET_ENCODERS[dataset_key][type_key]
    except KeyError as exc:
        raise ValueError(f"Unsupported encoder_type={encoder_type!r} for dataset={dataset!r}") from exc


def create_encoder(dataset: str, encoder_type: str, input_shape: list[int] | tuple[int, ...]) -> nn.Module:
    spec = encoder_spec(dataset, encoder_type)
    shape = tuple(int(v) for v in input_shape)
    if spec.encoder_type == "temporal_conv_gru":
        return TemporalConvGRU(shape[0], spec)
    if spec.encoder_type == "conv_gru":
        return ConvGRUSequence(shape[-1], spec)
    if spec.encoder_type == "gru":
        return GRUSequence(shape[-1], spec)
    if spec.encoder_type == "projected_gru":
        return ProjectedGRU(shape[-1])
    raise ValueError(f"Unsupported encoder architecture: {spec.encoder_type}")
