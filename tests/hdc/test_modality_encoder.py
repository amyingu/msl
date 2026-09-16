import pytest
import torch
from MSL.hdc.modality import ModalityHDCEncoder, modality_descriptor, level_vectors, pack_bipolar
from MSL.hdc.models import unpack_channels


@pytest.mark.parametrize("kind", ["mfcc", "embedding"])
def test_descriptors_ignore_padding_and_support_single_frame(kind):
    x = torch.randn(3, 8, 5)
    lengths = torch.tensor([1, 3, 5])
    expected = modality_descriptor(x, lengths, "time_first", kind)
    for i, n in enumerate(lengths):
        single = modality_descriptor(x[i:i+1, :n], None, "time_first", kind)
        torch.testing.assert_close(expected[i:i+1], single)
        x[i, n:] = float("nan")
    torch.testing.assert_close(expected, modality_descriptor(x, lengths, "time_first", kind))


def test_sensor_descriptor_layout_and_size():
    x = torch.randn(7, 3, 128)
    a = modality_descriptor(x, None, "channels_first", "sensor")
    b = modality_descriptor(x.transpose(1, 2), None, "time_first", "sensor")
    torch.testing.assert_close(a, b)
    assert a.shape == (7, 45)
    with pytest.raises(ValueError):
        modality_descriptor(x, torch.ones(7), "channels_first", "sensor")


@pytest.mark.parametrize("mode", ["level", "projection", "sinusoid"])
def test_static_modality_encoder_reference_and_roundtrip(mode):
    x = torch.randn(9, 8, 4)
    features = modality_descriptor(x, None, "time_first", "embedding")
    e = ModalityHDCEncoder(8, kind="embedding", layout="time_first", mode=mode, seed=13)
    with pytest.raises(RuntimeError):
        e(x)
    e.calibrate(features[:5])
    assert not list(e.parameters())
    assert e(x).shape == (9, 1, 125) and e(x).dtype == torch.uint8
    z = ((features - e.center) / e.scale).clamp(-3, 3)
    if mode == "level":
        bins = ((z + 3) / 6 * (e.num_levels - 1)).round().long()
        reference = torch.stack([sum((e.levels[bins[b, f]].int() * e.ids[f].int()
            for f in range(z.shape[1]))) for b in range(len(z))]).float()
    else:
        reference = z @ e.weight.T
        if mode == "sinusoid":
            reference = (reference + e.bias).cos() * reference.sin()
    torch.testing.assert_close(e.encode_features(features), reference)
    expected = torch.where(reference >= 0, 1., -1.)
    assert torch.equal(unpack_channels(e(x))[:, 0], expected)
    before = {k: v.clone() for k, v in e.state_dict().items()}
    e(x * 100)
    assert all(torch.equal(v, e.state_dict()[k]) for k, v in before.items())
    with pytest.raises(RuntimeError):
        e.calibrate(features)
    restored = ModalityHDCEncoder(8, kind="embedding", layout="time_first", mode=mode, seed=99)
    restored.load_state_dict(e.state_dict())
    assert torch.equal(e(x), restored(x))


def test_level_monotone_distance_and_little_endian_pack():
    levels = level_vectors(64, 1000, torch.Generator().manual_seed(3))
    distances = (levels != levels[0]).sum(1)
    assert torch.all(distances[1:] >= distances[:-1])
    assert pack_bipolar(torch.tensor([[1., -1., 1., -1., -1., -1., -1., 1.]])).item() == 133


def test_selection_uses_training_groups_and_never_test_labels(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from MSL.hdc import selection
    metadata = {"dataset": "uci_har", "unit": "repeat_01", "num_classes": 2,
        "clients_per_modality": 1,
        "modalities": [{"modality_name": "acc", "modality_id": 0, "encoder_type": "time_series"}],
        "clients": [{"client_id": "client_000", "sample_indices": list(range(24))}]}
    (tmp_path / "partition.json").write_text(json.dumps(metadata))
    train = {"modalities": [torch.randn(24, 3, 16)], "labels": torch.arange(24) % 2,
        "subject_ids": torch.arange(1, 4).repeat_interleave(8)}
    class TrainingOnly(dict):
        def __getitem__(self, name):
            assert name == "train", "selector must never access test data"
            return super().__getitem__(name)
    monkeypatch.setattr(selection, "dataset_for_partition", lambda *a: TrainingOnly(train=train))
    observed = []
    original = ModalityHDCEncoder.calibrate
    def spy(self, features):
        observed.append(len(features))
        return original(self, features)
    monkeypatch.setattr(ModalityHDCEncoder, "calibrate", spy)
    cfg = SimpleNamespace(stage1_dir=str(tmp_path), dataset="uci_har", unit="repeat_01", clients_per_modality=1)
    result = selection.select_unit(cfg, torch.device("cpu"), tmp_path / "out")
    assert observed == [16, 16, 16]
    assert result["inner_validation_group"] == 3
    assert result["test_labels_used"] is False
    assert result["selected"]["acc"]["mode"] in selection.ENCODING_MODES
    with pytest.raises(FileExistsError):
        selection.select_unit(cfg, torch.device("cpu"), tmp_path / "out")


def test_session_metadata_recovery_excludes_test_rows(tmp_path):
    import json
    from MSL.hdc.selection import training_groups
    (tmp_path / "manifest.json").write_text(json.dumps({"samples": [
        {"session_id": 1, "label": "must_not_be_read"},
        {"session_id": 2, "label": 0}, {"session_id": 3, "label": 1}]}))
    dataset = {"train": {"labels": torch.tensor([0, 1])}, "processed_root": str(tmp_path),
        "split_subjects": {"train": [2, 3], "test": [1]}}
    key, groups = training_groups(dataset, "iemocap")
    assert key == "session_ids" and groups.tolist() == [2, 3]
    dataset["train"]["labels"] = torch.tensor([1, 0])
    with pytest.raises(ValueError):
        training_groups(dataset, "iemocap")
