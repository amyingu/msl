"""Snapshot the four verified controls before adding the cycle policy."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import scipy

from experiment.order import metrics
from experiment.order.cycle import CONFIG
from experiment.submission.common import digest, export_json


ROOT = Path("outputs/order-cycle-v1")


def snapshot(base, root):
    if base.resolve() == root.resolve() or (base / "cycle.json").exists():
        raise ValueError("use separate four-policy and five-policy directories")
    manifest = base / "tables/inputs.csv"
    config = dict(**CONFIG, base_inputs_sha256=digest(manifest), scipy_version=scipy.__version__)
    stamp = root / "cycle.json"
    if stamp.exists():
        metrics.require(json.loads(stamp.read_text()) == config, stamp)
    for row in metrics.read(manifest):
        path = Path(row["source"])
        metrics.require(not path.is_absolute() and ".." not in path.parts
                        and path.suffix in (".csv", ".json"), path)
        source, dest = base / path, root / path
        metrics.require(digest(source) == row["sha256"], source)
        if path.name == "no_d2d.csv":
            # Rebuilt for all five policies after generating the new selections.
            continue
        if dest.exists():
            if path.name == "world.json":
                data = json.loads(dest.read_text())
                data["policies"].pop("cycle", None)
                metrics.require(data == json.loads(source.read_text()), dest)
            else:
                metrics.require(digest(dest) == row["sha256"], dest)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
    for source in base.glob("check_probes_*.json"):
        shutil.copyfile(source, root / source.name)
    shutil.copyfile(manifest, root / "base_inputs.csv")
    export_json(stamp, config)
    print("Verified four-policy inputs and prepared", root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--base", type=Path, default=metrics.ROOT)
    args = parser.parse_args()
    os.umask(0o077)
    snapshot(args.base, args.root)
