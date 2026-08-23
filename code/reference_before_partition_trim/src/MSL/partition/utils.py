# 通用设备选择、随机种子、路径签名和配置哈希工具。
def select_device(device_cfg: str):
    import torch

    choice = str(device_cfg or "auto").lower().strip()
    if choice == "cpu":
        return torch.device("cpu")
    if choice in ("cuda", "gpu"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("device is set to cuda/gpu but CUDA is not available")
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    # Accept explicit device strings, e.g. cuda:1.
    return torch.device(choice)


import hashlib
import json
from pathlib import Path
import re


SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9._-]+")
_NON_IDENTITY_KEYS = {
    "dataset_dir",
    "output_dir",
    "run_dir",
    "run_id",
    "clients_dir",
    "discovery_dir",
    "output_root",
    "attempt",
    "root",
    "processed_root",
}


def dataset_result_name(cfg: dict) -> str:
    dataset_cfg = cfg.get("dataset", {})
    return str(dataset_cfg.get("name", dataset_cfg.get("type", "dataset"))).strip().lower()


def safe_result_component(value) -> str:
    text = str(value).strip().lower()
    text = SAFE_COMPONENT.sub("_", text)
    text = text.strip("._-")
    return text or "default"


def partition_signature(modality_names, clients_per_modality: int, split_protocol: str | None = None) -> str:
    signature = "_".join(
        f"{safe_result_component(name)}_{int(clients_per_modality)}clients"
        for name in modality_names
    )
    if split_protocol:
        signature = f"{signature}__{safe_result_component(split_protocol)}"
    return signature


def cluster_assignment_scope(cfg: dict) -> str:
    source = str(
        cfg.get("training", {}).get("cluster_assignment_source", "pred_cluster")
    ).strip().lower()
    if source == "true_cluster":
        return "oracle_true_cluster"
    if source == "pred_cluster":
        return "predicted_cluster"
    raise ValueError(
        "training.cluster_assignment_source must be 'pred_cluster' or 'true_cluster', "
        f"got {source!r}."
    )


def _identity_payload(value):
    if isinstance(value, dict):
        return {
            key: _identity_payload(item)
            for key, item in sorted(value.items())
            if key not in _NON_IDENTITY_KEYS and key not in {"seed", "device"}
        }
    if isinstance(value, (list, tuple)):
        return [_identity_payload(item) for item in value]
    return value


def experiment_config_signature(cfg: dict) -> str:
    payload = _identity_payload(cfg)
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:10]
    encoder_cfg = cfg.get("model", {}).get("encoder", {})
    dataset_cfg = cfg.get("dataset", {})
    encoder_parts = [encoder_cfg.get("type"), dataset_cfg.get("feature_recipe")]
    objective = cfg.get("fusion", {}).get("training_objective", "objective")
    # 目录名保留 loss 方式 + 配置哈希，便于快速识别训练目标。
    return f"{safe_result_component(objective)}-h-{digest}"


import random
import numpy as np


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


DATASET_RESULT_STAGES = ("partition", "discovery", "training", "d2d")


def dataset_result_root(dataset: str, results_root: Path | str = "results") -> Path:
    return Path(results_root) / safe_result_component(dataset)


def partition_result_root(dataset: str, results_root: Path | str = "results") -> Path:
    return dataset_result_root(dataset, results_root) / "partition"


def discovery_result_root(dataset: str, results_root: Path | str = "results") -> Path:
    return dataset_result_root(dataset, results_root) / "discovery"


def training_result_root(dataset: str, results_root: Path | str = "results") -> Path:
    return dataset_result_root(dataset, results_root) / "training"


def d2d_result_root(dataset: str, results_root: Path | str = "results") -> Path:
    return dataset_result_root(dataset, results_root) / "d2d"


def result_manifest(
    *,
    dataset: str,
    stage: str,
    method: str,
    fold,
    seed: int,
    clients_per_modality: int,
    git_commit: str,
    protocol_version: str,
    partition_source: str,
    discovery_source: str,
    **extra,
) -> dict:
    stage = str(stage)
    if stage not in DATASET_RESULT_STAGES:
        raise ValueError(f"stage must be one of {DATASET_RESULT_STAGES}, got {stage!r}")
    payload = {
        "dataset": safe_result_component(dataset),
        "stage": stage,
        "method": str(method),
        "fold": fold,
        "seed": int(seed),
        "clients_per_modality": int(clients_per_modality),
        "git_commit": str(git_commit),
        "protocol_version": str(protocol_version),
        "partition_source": str(partition_source),
        "discovery_source": str(discovery_source),
    }
    payload.update(extra)
    return payload
