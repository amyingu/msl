"""Leave one IEMOCAP session out with a rotating, training-only calibration session."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment.iemocap_validation import CACHE, FEATURE_RECIPE, prepare
from experiment.submission.common import digest

ROOT = Path("outputs/iemocap-loso-v1")
SESSIONS = (1, 2, 3, 4, 5)
SPLITS = ("inner", "outer")


def lock_json(path, value):
    """Publish once, including when separate processes prepare different folds."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            ready = Path(tmp) / path.name
            ready.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
            try:
                path.hardlink_to(ready)
            except FileExistsError:
                pass
    if json.loads(path.read_text()) != value:
        raise ValueError(f"locked inputs changed at {path}, use a new output directory")


def check_cache(root, cache):
    folder = cache / "processed" / FEATURE_RECIPE
    files = ("manifest.json", "metadata.json", "audio.pt", "video.pt", "text.pt")
    lock_json(root / "cache_hashes.json", {name: digest(folder / name) for name in files})


def split_sessions(fold, split):
    if fold not in SESSIONS or split not in SPLITS:
        raise ValueError("invalid fold or split")
    calibration = SESSIONS[SESSIONS.index(fold) - 1]
    target = calibration if split == "inner" else fold
    train = tuple(s for s in SESSIONS if s not in (target, fold))
    return train, (target,)


def prepare_fold(root, cache, device, fold, split):
    train, target = split_sessions(fold, split)
    protocol = f"iemocap_loso_{fold}_{split}_v1"
    folder = root / f"fold_{fold}" / split
    report = folder / "split.json"
    if not report.is_file():
        # Readers see the entire prepared split or nothing if pretraining is interrupted.
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent) as tmp:
            stage = Path(tmp) / split
            prepare(stage, cache, device, train_sessions=train, eval_sessions=target,
                    protocol=protocol)
            stage.rename(folder)
    validate_split(root, fold, split)


def validate_split(root, fold, split):
    train, target = split_sessions(fold, split)
    protocol = f"iemocap_loso_{fold}_{split}_v1"
    folder = root / f"fold_{fold}" / split
    data = json.loads((folder / "split.json").read_text())
    if (data["protocol"] != protocol or data["train"]["sessions"] != list(train)
            or data["standardized_on"] != list(train) or data["validation"]["sessions"] != list(target)
            or data["cluster_sizes"] != [10, 10, 10] or data["ari"] != 1):
        raise ValueError(f"check partition and group alignment at {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache-root", type=Path, default=CACHE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fold", type=int, choices=SESSIONS, action="append")
    parser.add_argument("--split", choices=SPLITS, action="append")
    args = parser.parse_args()
    check_cache(args.root, args.cache_root)
    for fold in args.fold or SESSIONS:
        for split in args.split or SPLITS:
            prepare_fold(args.root, args.cache_root, args.device, fold, split)


if __name__ == "__main__":
    main()
