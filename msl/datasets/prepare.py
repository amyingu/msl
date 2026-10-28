"""Build the frozen holdouts and ten-client-per-modality partitions."""

from __future__ import annotations

import os
from pathlib import Path

from msl.config import d2d_config, scheduling_config
from msl.datasets.pipeline import build_holdout
from msl.datasets.iemocap import FEATURE_RECIPE, prepare_iemocap
from msl.protocol import dataset_names


def prepare(
    source_root: Path,
    datasets: tuple[str, ...] | None = None,
    *,
    device: str = "cuda",
    data_root: Path | None = None,
) -> Path:
    """Create only this run's datasets and partitions from raw source data."""
    selected = tuple(datasets or dataset_names())
    root = Path(data_root or Path(__file__).resolve().parents[2] / "data" / "raw")
    os.environ["MSL_DATA_ROOT"] = str(root.resolve())
    scheduling_config()
    d2d_config()
    if "iemocap" in selected:
        processed = root / "IEMOCAP" / "processed" / FEATURE_RECIPE
        required = [processed / name for name in ("manifest.json", "audio.pt", "text.pt", "video.pt")]
        if not all(path.is_file() for path in required):
            prepare_iemocap(
                root / "IEMOCAP" / "IEMOCAP_full" / "IEMOCAP_full_release",
                processed,
                cache_dir=root / "IEMOCAP" / "model_cache",
                device=device,
            )
    root_out = Path(source_root)
    root_out.mkdir(parents=True, exist_ok=True)
    for dataset in selected:
        target = root_out / dataset
        required = (target / "dataset.pt", target / "partition" / "partition.json", target / "partition" / "true-modality.csv")
        if all(path.is_file() for path in required):
            continue
        if target.exists():
            raise FileExistsError(f"incomplete prepared dataset exists: {target}")
        build_holdout(dataset, root_out)
    return root_out
