"""Audit PAMAP2 modalities as IMU placements; production stays sensor-type."""
from collections import Counter

import numpy as np
import torch

from MSL.preprocessing.pamap2 import PAMAP2_ACTIVITY_IDS
from pamap2_standard_windows import RECIPE as WINDOW_RECIPE, activity_segments, interpolate_interior

PLACEMENT_COLUMNS = {
    "hand": [4, 5, 6, 10, 11, 12, 13, 14, 15],
    "chest": [21, 22, 23, 27, 28, 29, 30, 31, 32],
    "ankle": [38, 39, 40, 44, 45, 46, 47, 48, 49],
}

RECIPE = {
    **WINDOW_RECIPE,
    "name": "pamap2_100hz_w512_s100_placement_hand_chest_ankle_v1",
    "modalities": list(PLACEMENT_COLUMNS),
    "sources": WINDOW_RECIPE["sources"] + [
        "UCI PAMAP2: three IMUs on hand, chest, ankle",
        "ailabteam/Multi-Modal-FL and AttnSense: treat body placements as modalities, late-concat fusion",
    ],
}


def window_subject(data: np.ndarray) -> dict:
    labels = data[:, 1].astype(int)
    names = list(PLACEMENT_COLUMNS)
    column_index = sum((PLACEMENT_COLUMNS[name] for name in names), [])
    features = interpolate_interior(data[:, column_index])
    window, stride = RECIPE["window_size"], RECIPE["stride"]
    starts, targets, rejected = [], [], Counter()
    for start, end, activity in activity_segments(labels):
        length = end - start
        if length < window:
            rejected["segment_shorter_than_window"] += 1
            continue
        for origin in range(start, end - window + 1, stride):
            if not np.isfinite(features[origin:origin + window]).all():
                rejected["unfilled_gap"] += 1
                continue
            if len(set(labels[origin:origin + window].tolist())) != 1:
                rejected["mixed_activity"] += 1
                continue
            starts.append(origin)
            targets.append(activity)
    if not starts:
        raise ValueError("placement windowing produced no windows")
    arrays = [torch.from_numpy(np.stack([
        features[s:s + window, i * 9:(i + 1) * 9].T for s in starts
    ])) for i in range(3)]
    return {
        "modalities": arrays,
        "labels": torch.tensor(targets, dtype=torch.long),
        "raw_starts": starts,
        "rejected": dict(rejected),
        "recipe": RECIPE,
        "num_windows": len(starts),
        "modality_names": names,
    }
