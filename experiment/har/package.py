"""Build a small offline archive, verify the input hashes and replay every table."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

from experiment.har.metrics import FOLDS, read, require

# Records are relative to the experimental root. No sensors, weights or sample indexes.
RESULTS = Path("outputs/har-v1")
PREFIX = "MSL-HAR/"
COMMANDS = (
    ("metrics", "--root"),
    ("timing", "--summary-root"),
    ("compare", "--root"),
)


def verify(directory):
    for module, option in COMMANDS:
        subprocess.run([sys.executable, "-m", f"experiment.har.{module}", option, str(RESULTS)],
                       cwd=directory, check=True)


def records(root=RESULTS, folds=FOLDS):
    yield from root.glob("tables/*.csv")
    for name in ("accuracy.png", "accuracy.pdf"):
        yield root / name
    for r in read(root / "tables/metric_inputs.csv"):
        p = root / r["source"]
        require(p.suffix in (".csv", ".json") and p.name != "partition.json", p)
        require(sha256(p.read_bytes()).hexdigest() == r["sha256"], p)
        yield p
    for name, count in folds.items():
        for i in range(count):
            panel = root / name / f"fold_{i}"
            for pattern in (
                "timing/*/*/*.csv", "tables/*.csv", "oracle/true_groups.csv", "oracle/seed_*.json",
                "oracle/*/isodata/seed_*.csv", "profiles/manifest.json", "profiles/*/*.json",
                "calibration/*.json", "preparation/*/discovery/isodata.json",
                "d2d_csfl_g/M1/*/*/comparison.json", "d2d_csfl_g/M1/*/*/rounds.csv",
                "sensitivity/M1/*/*/default.csv", "sensitivity/M1/*/*/default.json",
            ):
                yield from panel.glob(pattern)


def build(destination):
    verify(Path.cwd())
    files = set(records())
    files.update([Path("LICENSE"), Path("msl/evaluation/csv.py"), Path("msl/datasets/har_extension.py"),
                  Path("msl/discovery/artifacts.py"), Path("msl/discovery/clusterers.py"),
                  Path("experiment/train.py"), Path("experiment/complementarity/data.py"),
                  Path("experiment/complementarity/README.md"), Path("experiment/submission/README.md"),
                  Path("experiment/submission/timing.py"), Path("experiment/har/README.md"),
                  Path("experiment/har/RESULTS.md")])
    files.update(Path("experiment/har").glob("*.py"))
    files.update(Path("tests").glob("test_har_*.py"))
    intro = ("# MSL · DSADS 与 KU-HAR\n\n"
             "[实验结果与解释](experiment/har/RESULTS.md) · [协议与复现步骤](experiment/har/README.md)\n\n"
             "在本目录使用 Python 3.11 重算训练指标、时延和真实分组对照。核对通过时 sha256sum 不输出内容。\n\n"
             "```bash\n" + "".join(f"python3 -m experiment.har.{m} {flag} {RESULTS}\n" for m, flag in COMMANDS)
             + "sha256sum --check --quiet manifest.sha256\n```\n")
    seal(destination, files, intro, PREFIX, verify)


def seal(destination, files, intro, prefix, replay, *, read_bytes=Path.read_bytes):
    """Recompute every table in a clean extraction before publishing the archive."""
    with TemporaryDirectory(dir=destination.parent) as tmp:
        work = Path(tmp)
        archive = work / destination.name
        hashes = {}

        with zipfile.ZipFile(archive, mode="x", compression=zipfile.ZIP_DEFLATED) as out:
            def add(key, data):
                require(key not in hashes, key)
                hashes[key] = sha256(data).hexdigest()
                out.writestr(prefix + key, data)
            add("README.md", intro.encode())
            for p in sorted(files):
                require(p.is_file() and not p.is_symlink() and ".." not in p.parts and not p.is_absolute(), p)
                add(p.as_posix(), read_bytes(p))
            out.writestr(prefix + "manifest.sha256", "".join(f"{v}  {k}\n" for k,v in hashes.items()))

        with zipfile.ZipFile(archive) as z:
            z.extractall(work)
        replay(work / prefix)
        for key, value in hashes.items():
            require(sha256((work / prefix / key).read_bytes()).hexdigest() == value, key)
        archive.replace(destination)
    print(destination, len(hashes), "files checked after offline replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/MSL-HAR.zip"))
    build(parser.parse_args().output)
