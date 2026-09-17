"""Literature-aligned PAMAP2 windowing for audit only; production cache stays 200-sample."""
from collections import Counter

import numpy as np
import torch

from MSL.preprocessing.pamap2 import PAMAP2_ACTIVITY_IDS, modality_columns

RECIPE = {
    "name": "pamap2_100hz_w512_s100_linear_interp_activity_segments_v1",
    "sample_rate_hz": 100,
    "window_size": 512,
    "stride": 100,
    "interpolate": "linear_interior_no_edge_extrapolation",
    "segment": "contiguous_single_protocol_activity",
    "exclude_activity_ids": [0],
    "border_trim_samples": 0,
    "min_label_purity": 1.0,
    "normalization": "training_channels_only",
    "stage3_rounds": 200,
    "steps_per_round": 1,
    "sources": [
        "UCI PAMAP2 readme: exclude transient activity 0; 100Hz IMU; use ±16g accelerometer",
        "Hammerla et al. IJCAI 2016 / later HAR pipelines: 5.12s windows (512 samples at 100Hz), 1s hop",
        "mcfly tutorial_pamap2.py: linear interpolate, split by activity (no stitching across 0), then 512/100 windows",
    ],
}


def interpolate_interior(values: np.ndarray) -> np.ndarray:
    """Fill interior NaNs by linear interpolation; do not extrapolate leading/trailing gaps."""
    out = np.asarray(values, dtype=np.float32).copy()
    index = np.arange(out.shape[0])
    for column in range(out.shape[1]):
        col = out[:, column]
        finite = np.isfinite(col)
        if int(finite.sum()) < 2:
            continue
        missing = ~finite
        first, last = int(index[finite][0]), int(index[finite][-1])
        interior = missing & (index >= first) & (index <= last)
        if not interior.any():
            continue
        out[interior, column] = np.interp(index[interior], index[finite], col[finite])
    return out


def activity_segments(labels: np.ndarray):
    labels = np.asarray(labels, dtype=int)
    valid = set(PAMAP2_ACTIVITY_IDS)
    cuts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    for start, end in zip(cuts[:-1], cuts[1:]):
        activity = int(labels[start])
        if activity in valid:
            yield start, end, activity


def window_subject(data: np.ndarray) -> dict:
    labels = data[:, 1].astype(int)
    column_index = sum(modality_columns().values(), [])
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
        raise ValueError("standard windowing produced no windows")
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
    }
