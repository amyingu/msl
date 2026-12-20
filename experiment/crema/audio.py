"""Frozen WavLM Base+ extraction for CREMA-D, following paper_cn.pdf p. 5.

Files come from https://huggingface.co/microsoft/wavlm-base-plus/resolve/
followed by REVISION/filename. Use MAIN for the two JSON files and SAFE for
model.safetensors (the conversion in the model repository's refs/pr/2).
AudioExtractor never loads the original .bin checkpoint or remote code.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from pickletools import genops
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile
import torch


MODEL_DIR = Path("outputs/crema-v1/models/audio")
MAIN = "4c66d4806a428f2e922ccfa1a962776e232d487b"
SAFE = "98fd61b9c652129c839c0a25a05987d8f59256a4"
ORIGINAL_SHA256 = "3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51"
FILES = {
    "config.json": "fea6df1c2700a3954fc07e70588aecc9055eeb28db2ff57151a2db0d19180ed4",
    "preprocessor_config.json": "99272fe8ccfab114b68b478681ea47ee3a1ce62bb788cb92dd6e4f69fb1f1da2",
    "model.safetensors": "1a252e49ddf1897f1f07f0d73c2a7cca86a05b0ad8d0189a6edc0ad3e55f1ae6",
}
RATE = 16_000
SAMPLES = RATE * 3
SHAPE = (149, 768)


def check_digest(path, expected):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def verify_conversion(original, model_dir=MODEL_DIR):
    """Compare each named tensor's bytes against the official ZIP, without unpickling."""
    check_digest(original, ORIGINAL_SHA256)
    path = Path(model_dir) / "model.safetensors"
    check_digest(path, FILES[path.name])
    with ZipFile(original) as source, path.open("rb") as safe:
        size = int.from_bytes(safe.read(8), "little")
        header = json.loads(safe.read(size))
        header.pop("__metadata__", None)
        # This pinned archive stores the keys in the order of the numeric
        # storage IDs. Disassemble only string literals up to the dictionary.
        keys = []
        for op, value, _ in genops(source.read("archive/data.pkl")):
            if op.name == "SETITEMS":
                break
            if op.name == "BINUNICODE" and value not in ("storage", "cpu"):
                keys.append(value)
        if sorted(keys[::2]) != sorted(header) or keys[1::2] != list(map(str, range(len(header)))):
            raise ValueError("Unexpected WavLM tensor keys or storage order")
        for name, index in zip(keys[::2], keys[1::2]):
            low, high = header[name]["data_offsets"]
            safe.seek(8 + size + low)
            if source.read("archive/data/" + index) != safe.read(high - low):
                raise ValueError(f"Tensor content changed: {name}")
        return len(header)


def waveform(item):
    """Load a WAV path or a decoded 16 kHz array. Output is mono float32, 3 s."""
    rate, raw = wavfile.read(item) if isinstance(item, (str, Path)) else (RATE, np.asarray(item))
    if raw.ndim not in (1, 2) or not raw.size or rate <= 0:
        raise ValueError("Expected a nonempty wave in samples or samples × channels")
    x = raw.astype(np.float32, copy=False)
    if raw.dtype == np.uint8:
        x = (x - 128) / 128
    elif raw.dtype.kind == "i":
        x = x / float(1 << (8 * raw.itemsize - 1))
    elif raw.dtype.kind != "f":
        raise ValueError(f"Unsupported waveform dtype {raw.dtype}")
    if x.ndim == 2:
        x = x.mean(axis=1)
    if rate != RATE:
        from scipy.signal import resample_poly
        x = resample_poly(x, RATE, rate)
    if not np.isfinite(x).all() or not len(x):
        raise ValueError("Invalid waveform samples")
    return np.resize(x, SAMPLES) if len(x) < SAMPLES else x[:SAMPLES]


class AudioExtractor:
    """Return float32 CPU embeddings [batch, 149, 768] for a batch in input order."""

    def __init__(self, device="cpu", model_dir=MODEL_DIR):
        from transformers import Wav2Vec2FeatureExtractor, WavLMModel

        model_dir = Path(model_dir)
        for filename, expected in FILES.items():
            check_digest(model_dir / filename, expected)
        # Microsoft defaults to do_normalize=False. The paper explicitly
        # standardizes each 48,000-sample clip with the model preprocessor.
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(
            model_dir, local_files_only=True, do_normalize=True)
        self.model, report = WavLMModel.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True, output_loading_info=True)
        if any(report.values()):
            raise ValueError(f"WavLM weight loading mismatch: {report}")
        self.device = torch.device(device)
        self.model.eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def __call__(self, batch):
        waves = [waveform(item) for item in batch]
        if not waves:
            raise ValueError("Expected at least one waveform")
        inputs = self.processor(waves, sampling_rate=RATE, return_tensors="pt")
        features = self.model(**inputs.to(self.device)).last_hidden_state.float().cpu()
        if features.shape != (len(waves), *SHAPE) or not torch.isfinite(features).all():
            raise ValueError("Invalid WavLM output")
        return features
