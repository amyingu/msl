"""Raw DSADS and KU-HAR time series for the subject folds used in the pilot."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch


# Freeze the pilot's StratifiedGroupKFold(5, shuffle=True, random_state=42)
# groups to avoid split changes across scikit-learn releases.
HOLDOUTS = {
    "dsads": ((1, 2), (3, 4), (5, 6), (7, 8)),
    "kuhar": (
        (1001, 1003, 1017, 1018, 1022, 1029, 1036, 1043, 1044, 1048, 1055, 1057, 1061, 1070, 1074),
        (1006, 1007, 1014, 1019, 1021, 1023, 1025, 1026, 1032, 1035, 1037, 1040, 1051, 1069, 1072, 1073, 1081),
        (1008, 1028, 1030, 1031, 1033, 1038, 1039, 1041, 1046, 1047, 1058, 1065, 1067, 1071, 1077),
        (1005, 1009, 1015, 1020, 1024, 1027, 1042, 1053, 1054, 1056, 1062, 1064, 1066, 1068, 1075, 1078, 1080),
        (1002, 1004, 1010, 1011, 1013, 1016, 1034, 1045, 1049, 1050, 1052, 1060, 1063, 1076, 1079),
    ),
}
FOLDS = {name: len(parts) for name, parts in HOLDOUTS.items()}
ARCHIVES = {
    "dsads": ("dsads.zip", "f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e"),
    "kuhar": ("kuhar/2.Trimmed_interpolated_data.zip", "9fe5d0052f2f1d6711afac42ee4badd968116afa8ba4b8ba591f4fdd771c2ec2"),
}
KU_ACTIVITIES = ("0.Stand", "1.Sit", "11.Walk", "5.Lay", "8.Jump", "14.Run", "15.Stair-up", "16.Stair-down")


def spec(name: str, fold: int) -> dict:
    """Return the fixed protocol and subject partition for a zero-based fold."""
    if name not in FOLDS or not 0 <= fold < FOLDS[name]:
        raise ValueError(f"unknown dataset or fold: {name}/{fold}")
    modalities = ["acc", "gyro", "mag"] if name == "dsads" else ["acc", "gyro"]
    subjects = {p for group in HOLDOUTS[name] for p in group}
    test = list(HOLDOUTS[name][fold])
    count = len(modalities)
    return dict(
        dataset=name, unit=f"subject_fold_{fold}", num_classes=19 if name == "dsads" else len(KU_ACTIVITIES),
        modalities=modalities, encoder_types=["temporal_conv_gru"] * count,
        train_ids=sorted(subjects.difference(test)), test_ids=test, q=count, true_modalities=count,
        dropout=.2, batch_size=64, client_lr=.0002, server_lr=.0002,
        clients_per_modality=10, partition_seed=42,
        client_assignments={
            m: [f"client_{i * 10 + j:03d}" for j in range(10)] for i, m in enumerate(modalities)
        },
    )


def _dsads(z: ZipFile):
    x = np.empty((9120, 125, 45), dtype=np.float32)
    labels = np.repeat(np.arange(19), 480)
    subjects = np.tile(np.repeat(np.arange(1, 9), 60), 19)
    for i, (label, person) in enumerate(zip(labels, subjects)):
        path = f"data/a{label + 1:02d}/p{person}/s{i % 60 + 1:02d}.txt"
        segment = np.loadtxt(z.read(path).splitlines(), dtype=np.float32, delimiter=",")
        if segment.shape != (125, 45):
            raise ValueError(f"invalid shape for {path}")
        x[i] = segment
    # Columns are ordered by location, then sensor, then X/Y/Z.
    x = x.reshape(len(x), 125, 5, 3, 3)
    return [x[:, :, :, i].reshape(len(x), 125, 15) for i in range(3)], labels, subjects


def _kuhar(z: ZipFile):
    parts, labels, subjects = [], [], []
    for path in sorted(z.namelist()):
        activity, filename = path.split("/")
        if activity not in KU_ACTIVITIES or not filename.endswith(".csv"):
            continue
        pid = int(filename.split("_")[0])
        if pid == 1101:
            continue
        data = np.loadtxt(z.read(path).splitlines(), dtype=np.float32, delimiter=",")
        if data.ndim != 2 or data.shape[1] != 8:
            raise ValueError(f"invalid shape for {path}")
        # Each recording has two timestamp columns. Sample every other row
        # at 50 Hz and keep only complete windows within this recording.
        x = data[::2, [1, 2, 3, 5, 6, 7]]
        n = len(x) // 128
        if n:
            parts.append(x[:n * 128].reshape(n, 128, 6))
            labels.extend([KU_ACTIVITIES.index(activity)] * n)
            subjects.extend([pid] * n)
    if len(labels) != 8979:
        raise ValueError("unexpected number of KU-HAR windows")
    x = np.concatenate(parts)
    return [x[:, :, :3], x[:, :, 3:]], np.array(labels), np.array(subjects)


def load(name: str, fold: int, raw_root: Path) -> dict:
    """Load checked source ZIPs and normalize each channel on training subjects only."""
    from msl.datasets.pipeline import _normalize_from_train

    config = spec(name, fold)
    relative, expected = ARCHIVES[name]
    path = Path(raw_root) / relative
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"archive checksum mismatch: {path}")
    with ZipFile(path) as z:
        inputs, labels, subjects = (_dsads if name == "dsads" else _kuhar)(z)
    if set(subjects) != set(config["train_ids"] + config["test_ids"]):
        raise ValueError(f"unexpected subject IDs in {name}")
    if not all(np.isfinite(x).all() for x in inputs):
        raise ValueError(f"nonfinite sensor input in {name}")

    def select(ids):
        mask = np.isin(subjects, ids)
        return {
            "modalities": [torch.from_numpy(x[mask].transpose(0, 2, 1).copy()) for x in inputs],
            "labels": torch.as_tensor(labels[mask], dtype=torch.long),
            "subject_ids": torch.as_tensor(subjects[mask], dtype=torch.long),
        }

    train, test = _normalize_from_train(select(config["train_ids"]), select(config["test_ids"]))
    return {
        "train": train,
        "test": test,
        "modality_names": config["modalities"],
        "modality_input_shapes": [list(x.shape[1:]) for x in train["modalities"]],
        "modality_encoder_types": config["encoder_types"],
        "source_sha256": expected,
        "fold": fold,
    }
