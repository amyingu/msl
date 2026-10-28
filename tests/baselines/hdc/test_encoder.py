import pytest
import torch

from msl.baselines.hdc.encoder import CachedPackedHDCEncoder, MultimodalHDEncoder, source_config
from msl.baselines.hdc.models import unpack_channels
from msl.baselines.hdc.train import _encoder_metadata


def make_encoder(layout="time_first", features=3):
    return MultimodalHDEncoder(
        dataset="uci_har",
        num_features=features,
        feature_offset=2,
        total_features=9,
        value_min=-2.0,
        value_max=2.0,
        layout=layout,
        time_chunk=3,
    )


def test_source_parameters_are_frozen_without_model_selection():
    assert source_config("uci_har") == source_config("uci_har")
    assert source_config("uci_har").quantization_num == 10
    assert source_config("mhealth").quantization_num == 100
    assert source_config("pamap2") == source_config("mhealth")
    assert source_config("iemocap") == source_config("mhealth")


def test_encoder_metadata_uses_per_modality_train_only_ranges():
    payload = {
        "train": {
            "modalities": [
                torch.tensor([[[1.0], [2.0], [999.0]], [[1.5], [999.0], [999.0]]]),
                torch.tensor([[[-4.0], [5.0]], [[-2.0], [3.0]]]),
            ],
            "modality_lengths": [torch.tensor([2, 1]), torch.tensor([2, 2])],
        }
    }
    partition = {
        "modalities": [
            {"modality_name": "audio", "encoder_type": "conv_gru"},
            {"modality_name": "video", "encoder_type": "gru"},
        ]
    }
    metadata = _encoder_metadata("iemocap", payload, partition)
    assert metadata["audio"]["value_min"] == 1.0
    assert metadata["audio"]["value_max"] == 2.0
    assert metadata["video"]["value_min"] == -4.0
    assert metadata["video"]["value_max"] == 5.0
    assert metadata["audio"]["feature_offset"] == 0
    assert metadata["video"]["feature_offset"] == 1
    assert metadata["audio"]["total_features"] == 2
    assert metadata["video"]["total_features"] == 2


def test_batched_encoder_equals_literal_source_semantics():
    generator = torch.Generator().manual_seed(9)
    x = torch.rand((4, 7, 3), generator=generator) * 3.8 - 1.9
    lengths = torch.tensor([7, 5, 3, 1])
    encoder = make_encoder()
    packed = encoder(x, lengths)
    assert torch.equal(packed, encoder.encode_reference(x, lengths))
    assert packed.shape == (4, 3, 125)
    assert packed.dtype == torch.uint8
    assert unpack_channels(packed).shape == (4, 3, 1000)
    assert not list(encoder.parameters()) and not packed.requires_grad


def test_cached_encoder_reuses_exact_packed_payload_without_parameters():
    raw = make_encoder()
    packed = raw(torch.randn(4, 7, 3).clamp(-1.9, 1.9), torch.tensor([7, 6, 5, 4]))
    cached = CachedPackedHDCEncoder(num_features=3)
    assert torch.equal(cached(packed), packed)
    assert not list(cached.parameters())


def test_layout_and_padding_are_semantically_invariant():
    x = torch.randn(3, 8, 3).clamp(-1.9, 1.9)
    lengths = torch.tensor([8, 5, 2])
    a = make_encoder("time_first")
    b = make_encoder("channels_first")
    expected = a(x, lengths)
    assert torch.equal(expected, b(x.transpose(1, 2), lengths))
    changed_padding = x.clone()
    for row, length in enumerate(lengths):
        changed_padding[row, int(length) :] = 999.0
    assert torch.equal(expected, a(changed_padding, lengths))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gpu_is_bit_exact_with_cpu_reference():
    x = torch.randn(3, 11, 3).clamp(-1.9, 1.9)
    lengths = torch.tensor([11, 7, 4])
    cpu = make_encoder()
    expected = cpu.encode_reference(x, lengths)
    gpu = make_encoder().cuda()
    actual = gpu(x.cuda(), lengths.cuda()).cpu()
    assert torch.equal(expected, actual)
