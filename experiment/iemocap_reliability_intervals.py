"""Paired whole-dialog bootstrap sensitivity for the fixed Session 5 speakers.

Keep seeds paired and fixed, and weight sampled utterances equally. The
percentiles do not quantify variation across new speakers or sessions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment.iemocap_audit import check_manifest
from experiment.iemocap_reliability import BASE, CONTROL, PREVIOUS, REPLAY, ROOT, SEPARATE, load_runs
from experiment.submission.common import write_csv
from msl.datasets.iemocap import FEATURE_RECIPE, load_manifest
from msl.protocol import DATASETS, SEEDS
from msl.split_learning.common import _load_assignments
from msl.split_learning.reliability import fuse
from msl.split_learning.scheduling import canonicalize_groups

REPLICATES = 10_000
RNG_SEED = 42


def paired_bootstrap(dialogs, differences, replicates=REPLICATES, seed=RNG_SEED):
    """Return accuracy differences and paired percentile bounds in percentage points.

    Each column of differences is a per-utterance, seed-averaged contrast.
    """
    values = np.asarray(differences, dtype=np.float64)
    if (values.ndim != 2 or len(values) != len(dialogs) or not np.isfinite(values).all()
            or np.any(np.abs(values) > 1) or replicates < 1):
        raise ValueError("expected finite, aligned per-utterance accuracy differences")
    _, group = np.unique(dialogs, return_inverse=True)
    sizes = np.bincount(group)
    if len(sizes) < 2:
        raise ValueError("need at least two dialogs")
    sums = np.zeros((len(sizes), values.shape[1]))
    np.add.at(sums, group, values)
    draws = np.random.default_rng(seed).integers(len(sizes), size=(replicates, len(sizes)))
    samples = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1, keepdims=True)
    bounds = np.quantile(samples, [.025, .975], axis=0)
    return 100 * np.vstack((values.mean(axis=0), bounds)).T


def session5_dialogs(rows, labels):
    check_manifest(rows, DATASETS["iemocap"])
    heldout = [r for r in rows if r["session_id"] == 5]
    dialogs = [r["dialog_id"] for r in heldout]
    if (len(dialogs) != 1241 or len(set(dialogs)) != 31
            or [r["label"] for r in heldout] != labels.tolist()):
        raise ValueError("unexpected Session 5 dialog mapping or label order")
    return dialogs


def run(root):
    frozen = json.loads((root / "selection.json").read_text())
    scores, labels, names, groups, _ = load_runs(root, "final", SEEDS)
    inner = PREVIOUS / "validation/preparation/iemocap/discovery/assignments.csv"
    if (frozen["selected"] != [SEPARATE, "guard"] or names != frozen["slot_names"]
            or list(groups.values()) != frozen["groups"]
            or groups != canonicalize_groups(_load_assignments(inner, "robust"))):
        raise ValueError("this analysis requires the locked group assignments and decoupled guard")
    rows = load_manifest(BASE / "feature_cache/processed" / FEATURE_RECIPE)["samples"]
    dialogs = session5_dialogs(rows, labels)

    def correct(method, rule, mask_video=False):
        present = torch.ones(len(labels), len(names), dtype=torch.bool)
        if mask_video:
            present[:, names.index("video")] = False
        cal = frozen["calibration"].get(method)
        hits = [fuse(x, present, rule, cal).argmax(-1) == labels for x in scores[method]]
        return torch.stack(hits).double().mean(0).numpy()

    selected = correct(SEPARATE, "guard")
    replay = correct(REPLAY, "entropy")
    temperature = correct(REPLAY, "temperature")
    contrasts = {
        "selected_minus_replay_entropy": selected - replay,
        "replay_temperature_minus_replay_entropy": temperature - replay,
        "selected_minus_selected_no_video": selected - correct(SEPARATE, "guard", True),
        "control_no_video_minus_replay_no_video": correct(CONTROL, "entropy", True)
                                                - correct(REPLAY, "entropy", True),
        "selected_minus_replay_temperature": selected - temperature,
    }
    estimates = paired_bootstrap(dialogs, np.column_stack(list(contrasts.values())))
    summary = [dict(contrast=name, delta_pp=delta, p025_pp=lower, p975_pp=upper,
                    dialogs=len(set(dialogs)), utterances=len(labels), training_seeds=len(SEEDS),
                    replicates=REPLICATES, rng_seed=RNG_SEED)
               for name, (delta, lower, upper) in zip(contrasts, estimates, strict=True)]
    write_csv(root / "tables/dialog_sensitivity.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
