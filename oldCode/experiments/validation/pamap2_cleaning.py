"""Isolated, fixed-grid PAMAP2 cleaning; never writes production caches."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from MSL.preprocessing.pamap2 import PAMAP2_ACTIVITY_IDS, modality_columns

RECIPE = {
    'name': 'pamap2_clean_shortgap20_pure_fixedgrid_v1',
    'sample_rate_hz': 100, 'window_size': 200, 'stride': 100,
    'max_interpolation_gap': 20, 'minimum_label_purity': 1.0,
    'edge_extrapolation': False, 'normalization': 'training_channels_only',
    'client_ownership': 'retain_original_membership_after_filtering',
    'stage3_rounds': 200, 'steps_per_round': 1,
}


def interpolate_short_gaps(values, labels, max_gap=20):
    """Interpolate bounded gaps only within a constant valid activity run."""
    out = np.asarray(values, dtype=np.float32).copy()
    labels = np.asarray(labels)
    cuts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    for start, end in zip(cuts[:-1], cuts[1:]):
        if int(labels[start]) not in PAMAP2_ACTIVITY_IDS:
            continue
        for column in range(out.shape[1]):
            x = out[start:end, column]
            edges = np.diff(np.r_[False, ~np.isfinite(x), False].astype(int))
            for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                if left > 0 and right < len(x) and right - left <= max_gap:
                    if np.isfinite(x[left - 1]) and np.isfinite(x[right]):
                        x[left:right] = np.linspace(x[left - 1], x[right], right - left + 2)[1:-1]
    return out


def clean_subject(data):
    """Keep original window grid and return indices into the original cache."""
    labels = data[:, 1].astype(int)
    columns = modality_columns()
    features = interpolate_short_gaps(data[:, sum(columns.values(), [])], labels)
    starts, kept, targets, original_targets = [], [], [], []
    rejected = {'mixed_activity': 0, 'unfilled_gap': 0}
    for start in range(0, len(labels) - 199, 100):
        y = labels[start:start + 200]
        values, counts = np.unique(y, return_counts=True)
        majority = int(values[counts.argmax()])
        if majority not in PAMAP2_ACTIVITY_IDS or counts.max() < 120:
            continue
        original_index = len(original_targets)
        original_targets.append(majority)
        if len(values) != 1:
            rejected['mixed_activity'] += 1
            continue
        if not np.isfinite(features[start:start + 200]).all():
            rejected['unfilled_gap'] += 1
            continue
        starts.append(start)
        kept.append(original_index)
        targets.append(majority)
    if not starts:
        raise ValueError('cleaning produced no windows')
    arrays = [torch.from_numpy(np.stack([
        features[s:s + 200, i * 9:(i + 1) * 9].T for s in starts])) for i in range(3)]
    return {
        'modalities': arrays, 'labels': torch.tensor(targets, dtype=torch.long),
        'original_indices': torch.tensor(kept, dtype=torch.long),
        'original_labels': torch.tensor(original_targets, dtype=torch.long),
        'raw_starts': starts, 'rejected': rejected, 'recipe': RECIPE,
    }
