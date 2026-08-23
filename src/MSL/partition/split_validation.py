"""数据划分 loader 共享的路径解析和 split 校验。"""

from __future__ import annotations

from pathlib import Path
import re


def resolve_project_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def fold_number_from_protocol(split_protocol: str) -> int:
    match = re.search(r"fold(\d+)", str(split_protocol or ""))
    if not match:
        raise ValueError(f"split_protocol must contain fold<N>: {split_protocol!r}")
    return int(match.group(1))


def validate_disjoint_groups(train_groups, test_groups, dataset_name: str) -> dict[str, set[int]]:
    splits = {
        "train": {int(value) for value in train_groups},
        "test": {int(value) for value in test_groups},
    }
    for split_name, groups in splits.items():
        if not groups:
            raise ValueError(f"{dataset_name} {split_name} groups must not be empty.")
    overlap = sorted(splits["train"] & splits["test"])
    if overlap:
        raise ValueError(f"{dataset_name} train/test groups must be disjoint, overlap={overlap}.")
    return splits
