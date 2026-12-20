"""Bundle the order experiment and verify its tables in an offline extraction."""
from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import shlex
import subprocess
import sys

from experiment.har.package import seal
from experiment.order.metrics import ROOT, read, require


PREFIX = "MSL-order/"
OUTPUT = Path("outputs/MSL-order.zip")
SCRIPTS = Path("experiment/order")


def records(root):
    """Use the aggregator's source and sha256 columns as the evidence inventory."""
    tables = root / "tables"
    manifest = tables / "inputs.csv"
    rows = read(manifest)
    require(set(rows[0]) == {"source", "sha256"}, manifest)
    for row in rows:
        rel = Path(row["source"])
        require(not rel.is_absolute() and ".." not in rel.parts and rel.suffix in (".json", ".csv"), rel)
        path = root / rel
        require(path.resolve() == Path.cwd() / path and path.is_file(), path)
        require(sha256(path.read_bytes()).hexdigest() == row["sha256"], path)
        yield path
    yield from (p for p in tables.rglob("*") if p.is_file())
    yield from root.glob("check_probes_*.json")
    for name in ("comparison", "timing"):
        for ext in ("pdf", "png"):
            yield root / f"{name}.{ext}"
    yield from SCRIPTS.glob("*.py")
    yield SCRIPTS / "README.md"
    yield SCRIPTS / "RESULTS.md"
    for name in ("submission", "har", "crema"):
        yield Path("experiment") / name / "README.md"
    yield from Path("tests").glob("test_order_*.py")
    yield Path("tests/__init__.py")
    yield Path("tests/test_encoder_ablation.py")
    yield Path("LICENSE")
    yield Path("msl/split_learning/runner.py")


def build(destination=OUTPUT, root=ROOT):
    root = root.resolve().relative_to(Path.cwd())
    files = set(records(root))
    command = ["-S", "-m", "experiment.order.metrics", "--root", str(root)]

    def verify(directory):
        # The archive must stand on its own, even when the caller exports the repository on PYTHONPATH.
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH", None)
        subprocess.run([sys.executable, *command], cwd=directory, env=env, check=True)
        # seal checks every original file byte for byte. Also reject a missing
        # archived table if the aggregator creates it during verification.
        tables = root / "tables"
        expected = {p for p in files if tables in p.parents}
        actual = {p.relative_to(directory) for p in (directory / tables).rglob("*") if p.is_file()}
        require(actual == expected, actual ^ expected)

    intro = (
        "# MSL 客户端参与顺序对照实验\n\n"
        "[实验设计](experiment/order/README.md) · [结果与解释](experiment/order/RESULTS.md)"
        f" · [分类曲线]({root}/comparison.pdf) · [时延分解]({root}/timing.pdf)"
        f" · [输入清单]({root}/tables/inputs.csv)\n\n"
        "在解压后的本目录运行以下命令，用 Python 3.11 标准库核验逐轮记录、重算汇总表并核对所有文件。"
        "这些步骤无需 GPU 或网络。包内仅提供实验记录和相关代码，不含原始数据和模型权重。\n\n"
        f"```bash\n{shlex.join(['python3', *command])}\nsha256sum --check --quiet manifest.sha256\n```\n"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    seal(destination, files, intro, PREFIX, verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Experiment directory within the repository")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.output, args.root)
