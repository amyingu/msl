"""Check the five-fold CREMA-D experiment and build a media-free evidence archive."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from experiment.crema.source import EMOTIONS, EXCLUDE, OFFICIAL, ROOT
from experiment.har.metrics import CREMAD_COUNTS, CREMAD_FOLDS, require
from experiment.har.package import records, seal


COMMANDS = (
    "experiment.har.metrics --cremad",
    f"experiment.crema.timing --summary-root {ROOT}",
    "experiment.har.compare --cremad",
    f"experiment.crema.unimodal summary --root {ROOT}",
)


def verify(directory):
    for command in COMMANDS:
        subprocess.run([sys.executable, "-m", *command.split()], cwd=directory, check=True)
    feature = directory / ROOT / "features.json"
    checksum = sha256(feature.read_bytes()).hexdigest()
    info = json.loads(feature.read_text())
    require(info["revision"] == OFFICIAL and info["excluded"] == list(EXCLUDE), feature)
    require(info["emotions"] == list(EMOTIONS) and info["counts"] == list(CREMAD_COUNTS), feature)
    require(info["n"] == sum(CREMAD_COUNTS) == sum(info["clips_by_number_of_reused_boxes"]), feature)
    for fold in range(CREMAD_FOLDS["cremad"]):
        panel = directory / ROOT / "cremad" / f"fold_{fold}"
        protocol = json.loads((panel / "protocol.json").read_text())
        require(protocol["feature_manifest_sha256"] == checksum, panel)
        require(protocol["source_sha256"] == info["source_sha256"], panel)
        require(protocol["shapes"] == [info["shapes"][m] for m in protocol["modalities"]], panel)
        discovery = json.loads((panel / "discovery.json").read_text())
        for rel, expected in discovery["artifacts"].items():
            if not rel.endswith(".pt"):
                require(sha256((panel / rel).read_bytes()).hexdigest() == expected, rel)


def portable_bytes(path):
    """Remove the machine-specific prefix from the replay's curve link only."""
    data = path.read_bytes()
    if path.name == "comparison.json":
        meta = json.loads(data)
        curve = path.parents[4] / "training/M1/cremad/isodata" / f"seed_{meta['seed']}.csv"
        require(Path(meta["shared_isodata_csv"]).as_posix().endswith(curve.as_posix()), path)
        require(sha256(curve.read_bytes()).hexdigest() == meta["performance_sha256"], curve)
        data = data.replace(json.dumps(meta["shared_isodata_csv"]).encode(), json.dumps(str(curve)).encode())
    return data


def build(destination):
    verify(Path.cwd())
    files = set(records(ROOT, CREMAD_FOLDS))
    files.update([ROOT / "features.json", Path("LICENSE"), Path("experiment/train.py"), Path("tests/__init__.py"),
                  Path("experiment/submission/README.md"), Path("experiment/crema/RESULTS.md"),
                  Path("experiment/complementarity/data.py")])
    for folder in ("msl", "experiment/submission", "experiment/har", "experiment/crema"):
        files.update(Path(folder).rglob("*.py"))
    files.update(Path("tests").glob("test_crema*.py"))
    files.update(Path("experiment/crema").glob("*.md"))
    for pattern in ("unimodal/*/seed_*.csv", "unimodal/*/seed_*.json",
                    "preparation/cremad/fingerprint.csv", "preparation/cremad/discovery/*.json"):
        files.update(ROOT.glob("cremad/fold_*/" + pattern))
    intro = ("# MSL · CREMA-D\n\n"
             "[实验结果](experiment/crema/RESULTS.md) · [协议与复现](experiment/crema/README.md)"
             " · [数据来源](experiment/crema/SOURCES.md)\n\n"
             "用 Python 3.11 及以上版本在此目录核对原始记录、重算表格并复查文件摘要。"
             "压缩包不包含原始媒体、特征张量和模型权重。回放文件中的曲线路径改用相对路径。\n\n```bash\n"
             + "".join(f"python3 -m {cmd}\n" for cmd in COMMANDS)
             + "sha256sum --check --quiet manifest.sha256\n```\n")
    seal(destination, files, intro, "MSL-CREMA-D/", verify, read_bytes=portable_bytes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/MSL-CREMA-D.zip"))
    build(parser.parse_args().output)
