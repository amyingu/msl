"""Resumable, ordered batches for two frozen encoders. Keep private tensors locally."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np

from experiment.crema.source import ROOT, RAW, NAMES

SHAPES = {"audio": (149, 768), "video": (6, 1280)}
CHUNK = 64


def clips():
    with (ROOT / "manifest.csv").open(newline="") as f:
        return [r for r in csv.DictReader(f) if not int(r["excluded"])]


def batches():
    data = clips()
    return [(i, data[i:i+CHUNK]) for i in range(0, len(data), CHUNK)]


def paths(key, offset):
    base = ROOT / "features" / key / f"{offset:05d}"
    return base.with_suffix(".npy"), base.with_suffix(".json")


def check(key, offset, rows):
    array, stamp = paths(key, offset)
    info = json.loads(stamp.read_text())
    if info["clips"] != [r["clip"] for r in rows] or info["sha256"] != sha256(array.read_bytes()).hexdigest():
        raise ValueError(f"invalid {stamp}")
    x = np.load(array, allow_pickle=False)
    if x.shape != (len(rows), *SHAPES[key]) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError(array)
    return x


def save(key, offset, rows, features, audit):
    array, stamp = paths(key, offset)
    if stamp.exists():
        raise FileExistsError(stamp)
    tmp = array.with_suffix(".part")
    with tmp.open("wb") as f:
        np.save(f, features, allow_pickle=False)
    tmp.replace(array)
    value = dict(clips=[r["clip"] for r in rows], sha256=sha256(array.read_bytes()).hexdigest(), audit=audit)
    tmp.write_text(json.dumps(value, sort_keys=True))
    tmp.replace(stamp)
    check(key, offset, rows)
    return offset + len(rows)


def inputs(key, rows):
    directory, suffix = NAMES[key]
    result = []
    for r in rows:
        p = RAW / directory / (r["clip"] + suffix)
        if sha256(p.read_bytes()).hexdigest() != r[key+"_sha256"]:
            raise ValueError(p)
        result.append(p)
    return result


def video_batch(job):
    global visual
    if "visual" not in globals():
        from experiment.crema.video import VideoExtractor
        visual = VideoExtractor(threads=1)
    offset, rows = job
    x, audit = visual.extract(inputs("video", rows))
    return save("video", offset, rows, x, audit)


def audio_batches(jobs, device, batch):
    import torch
    from experiment.crema.audio import AudioExtractor
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.05)
        free = torch.cuda.mem_get_info()[0] // 2**20
        print("available MiB", free, flush=True)
        if free < 2100:
            raise RuntimeError("insufficient headroom")
    model = AudioExtractor(device=device)
    for offset, rows in jobs:
        files = inputs("audio", rows)
        data = []
        for start in range(0, len(rows), batch):
            if device == "cuda" and torch.cuda.mem_get_info()[0] < 700 * 2**20:
                raise RuntimeError("low VRAM headroom during extraction")
            data.append(model(files[start:start+batch]))
        audit = dict(device=device, batch=batch, peak=torch.cuda.max_memory_reserved() if device=="cuda" else 0)
        yield save("audio", offset, rows, torch.cat(data).numpy(), audit)


def run(args):
    os.umask(0o077)
    key = args.mode
    (ROOT / "features" / key).mkdir(parents=True, exist_ok=True)
    jobs = []
    for offset, rows in batches():
        if paths(key, offset)[1].exists():
            check(key, offset, rows)
        else:
            jobs.append((offset, rows))
    if not jobs:
        return
    start = time.monotonic()
    def progress(results):
        for end in results:
            print(key, end, round(time.monotonic()-start, 2), flush=True)
    if key == "audio":
        progress(audio_batches(jobs, args.device, args.batch))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            progress(pool.map(video_batch, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=tuple(SHAPES))
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args())
