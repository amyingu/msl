"""Safe-stage forward/backward profiling. Does not use leaf-module cuts."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch import nn

from msl.d2d.profiling.environment import configure_single_thread, pin_current_process
from msl.d2d.profiling.frequency import mhz_to_hz, read_cpu_mhz
from msl.d2d.profiling.profiler import load_holdout_dataset, training_batch_size
from msl.d2d.stages import run_all_stages, run_stage, stage_specs
from msl.encoders import create_encoder
from msl.protocol import DATASETS

OUTPUT = Path("outputs/d2d/encoder-profile/stage_profiles.jsonl")


def _hz(cpu_id: int) -> float:
    return mhz_to_hz(read_cpu_mhz(cpu_id))


def _tensor_bytes(t: torch.Tensor) -> float:
    return float(t.numel() * t.element_size())


def _param_bytes(module: nn.Module) -> float:
    return float(sum(p.numel() * p.element_size() for p in module.parameters()))


def _time_forward(fn, repeats: int) -> float:
    for _ in range(3):
        fn()
    started = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - started) / repeats


def _time_backward(stage_fn, x: torch.Tensor, lengths, repeats: int) -> float:
    def one():
        inp = x.detach().requires_grad_(True)
        y = stage_fn(inp, lengths)
        torch.autograd.backward(y, torch.ones_like(y))
    for _ in range(2):
        one()
    started = time.perf_counter()
    for _ in range(repeats):
        one()
    return (time.perf_counter() - started) / repeats


def profile_encoder(dataset: str, modality: str, encoder: nn.Module, x: torch.Tensor, lengths, batch: int, cpu_id: int, repeats: int) -> list[dict]:
    encoder.train()
    refs = []
    current = x
    for spec in stage_specs(encoder):
        refs.append(current.detach())
        current = run_stage(encoder, spec.stage_id, current, lengths)
    rows = []
    freq = _hz(cpu_id)
    for spec, xin in zip(stage_specs(encoder), refs):
        def fwd(tensor=xin, sid=spec.stage_id):
            with torch.no_grad():
                run_stage(encoder, sid, tensor, lengths)
        gru_like = "gru" in spec.name.lower()
        t_fwd = _time_forward(fwd, 4 if gru_like else repeats)
        t_bwd_repeats = 3 if gru_like else max(4, repeats // 2)
        t_bwd = _time_backward(lambda t, lng, sid=spec.stage_id: run_stage(encoder, sid, t, lng), xin, lengths, t_bwd_repeats)
        y = run_stage(encoder, spec.stage_id, xin, lengths)
        rows.append(
            {
                "dataset": dataset,
                "modality": modality,
                "stage_id": spec.stage_id,
                "stage_name": spec.name,
                "batch_size": batch,
                "avg_frequency_hz": freq,
                "forward_cycles_per_sample": t_fwd * freq / batch,
                "backward_cycles_per_sample": t_bwd * freq / batch,
                "activation_bytes_per_sample": _tensor_bytes(y) / batch,
                "gradient_bytes_per_sample": _tensor_bytes(y) / batch,
                "parameter_bytes": _param_bytes(spec.module),
                "repeats": repeats,
            }
        )
    return rows


def _completed_datasets(path: Path) -> set[str]:
    if not path.exists():
        return set()
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            seen.add(json.loads(line)["dataset"])
    return seen


def profile_dataset(dataset: str, project_root: Path, cpu_id: int = 0, repeats: int = 8) -> list[dict]:
    spec = DATASETS[dataset]
    payload = load_holdout_dataset(dataset, project_root)
    batch = training_batch_size(dataset)
    names = list(payload["modality_names"])
    types = payload.get("modality_encoder_types") or ["time_series"] * len(names)
    train = payload["train"]
    rows = []
    for mid, name in enumerate(names):
        x = train["modalities"][mid][:batch]
        lengths = None if train.get("modality_lengths") is None else train["modality_lengths"][mid][:batch]
        encoder = create_encoder(dataset, str(types[mid]), list(x.shape[1:]))
        encoder.eval()
        with torch.no_grad():
            ref = encoder(x, lengths)
            staged = run_all_stages(encoder, x, lengths)
        if not torch.allclose(ref, staged, atol=1e-4, rtol=1e-4):
            raise RuntimeError(f"stage mismatch {dataset}/{name} max={(ref - staged).abs().max().item()}")
        encoder.train()
        rows.extend(profile_encoder(dataset, name, encoder, x, lengths, batch, cpu_id, repeats))
    return rows


def main() -> int:
    configure_single_thread()
    pin_current_process(0)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    done = _completed_datasets(OUTPUT)
    for dataset in DATASETS:
        if dataset in done:
            print(f"stage-profile skip {dataset}", flush=True)
            continue
        print(f"stage-profile {dataset}", flush=True)
        rows = profile_dataset(dataset, Path(".").resolve())
        with OUTPUT.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        print(f"wrote {OUTPUT} dataset={dataset} n={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
