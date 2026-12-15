"""Build the frozen holdouts and ten-client-per-modality partitions."""

from __future__ import annotations

from pathlib import Path

from msl.config import d2d_config, scheduling_config
from msl.datasets.pipeline import DATA_ROOT, build_holdout
from msl.datasets.iemocap import FEATURE_RECIPE, MODALITY_NAMES, prepare_iemocap
from msl.protocol import dataset_names


def prepare(
    source_root: Path,
    datasets: tuple[str, ...] | None = None,
    *,
    device: str = "cuda",
    data_root: Path | None = None,
    iemocap_cache_root: Path | None = None,
) -> Path:
    """Create only this run's datasets and partitions from raw source data."""
    selected = tuple(datasets or dataset_names())
    root = Path(data_root or DATA_ROOT)
    cache = Path(iemocap_cache_root or root / "IEMOCAP")
    scheduling_config()
    d2d_config()
    root_out = Path(source_root)
    root_out.mkdir(parents=True, exist_ok=True)
    for dataset in selected:
        target = root_out / dataset
        required = (target / "dataset.pt", target / "partition.json", target / "formal_modality.csv")
        if all(path.is_file() for path in required):
            continue
        if target.exists():
            raise FileExistsError(f"incomplete prepared dataset exists: {target}")
        if dataset == "iemocap":
            processed = cache / "processed" / FEATURE_RECIPE
            files = [processed / "manifest.json", *(processed / f"{name}.pt" for name in MODALITY_NAMES)]
            if not all(path.is_file() for path in files):
                prepare_iemocap(
                    root / "IEMOCAP" / "IEMOCAP_full" / "IEMOCAP_full_release",
                    processed,
                    cache_dir=cache / "model_cache",
                    device=device,
                )
        build_holdout(dataset, root_out, data_root=root, iemocap_cache_root=cache)
    return root_out
