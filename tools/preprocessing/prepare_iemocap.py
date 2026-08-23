"""Prepare IEMOCAP frozen feature cache."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.preprocessing.iemocap import FEATURE_RECIPE, prepare_iemocap


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Prepare IEMOCAP frozen feature cache.")
    parser.add_argument("--raw-root", default="./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release")
    parser.add_argument("--processed-root", default=f"./local/datasets/IEMOCAP/processed/{FEATURE_RECIPE}")
    parser.add_argument("--cache-dir", default="./local/datasets/IEMOCAP/model_cache")
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=["manifest", "audio", "text", "video"],
        default=["manifest", "audio", "text", "video"],
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--text-batch-size", type=int, default=32)
    parser.add_argument("--max-audio-frames", type=int, default=1200)
    parser.add_argument("--max-text-tokens", type=int, default=64)
    parser.add_argument("--video-frames", type=int, default=16)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    raw_root = Path(args.raw_root)
    processed_root = Path(args.processed_root)
    cache_dir = Path(args.cache_dir)
    if not raw_root.is_absolute():
        raw_root = ROOT / raw_root
    if not processed_root.is_absolute():
        processed_root = ROOT / processed_root
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    result = prepare_iemocap(
        raw_root,
        processed_root,
        cache_dir=cache_dir,
        steps=args.steps,
        device=args.device,
        text_batch_size=args.text_batch_size,
        max_audio_frames=args.max_audio_frames,
        max_text_tokens=args.max_text_tokens,
        video_frames=args.video_frames,
        resume=not args.no_resume,
    )
    print(f"IEMOCAP preprocessing complete: output={processed_root} status={result['status']}")
    return result


if __name__ == "__main__":
    main()
