"""Command line for encoder layer-wise forward profiling."""

from __future__ import annotations

import argparse
from pathlib import Path

from msl.d2d.profiling.output import DEFAULT_OUTPUT_ROOT
from msl.d2d.profiling.profiler import DATASETS, run_profiling


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Layer-wise encoder forward profiling. "
            "cycles_per_sample is equivalent CPU cycles from measured time × mean /proc/cpuinfo frequency, "
            "not hardware PMU retired cycles."
        )
    )
    parser.add_argument("--all", action="store_true", help="Profile every hold-out dataset/modality.")
    parser.add_argument("--dataset", choices=DATASETS, help="Single dataset.")
    parser.add_argument("--modality", help="Single modality within --dataset.")
    parser.add_argument("--cpu-id", type=int, default=0, help="Benchmark logical CPU.")
    parser.add_argument("--monitor-cpu-id", type=int, default=1, help="Frequency sampler logical CPU.")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--min-measurement-seconds", type=float, default=0.5)
    parser.add_argument("--frequency-sample-interval-ms", type=float, default=50.0)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--project-root", default=".")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.all and (args.dataset or args.modality):
        parser.error("--all cannot be combined with --dataset/--modality")
    if not args.all and not args.dataset:
        parser.error("provide --all or --dataset")
    if args.modality and not args.dataset:
        parser.error("--modality requires --dataset")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    datasets = list(DATASETS) if args.all else [args.dataset]
    run_profiling(
        datasets=datasets,
        modality=None if args.all else args.modality,
        project_root=Path(args.project_root).resolve(),
        output_root=Path(args.output_root),
        benchmark_cpu_id=args.cpu_id,
        monitor_cpu_id=args.monitor_cpu_id,
        warmup=args.warmup,
        repeats=args.repeats,
        min_measurement_seconds=args.min_measurement_seconds,
        frequency_sample_interval_ms=args.frequency_sample_interval_ms,
    )
    return 0
