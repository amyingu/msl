"""Offline aggregate-only checks of the four-class IEMOCAP feature cache."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch

from msl.datasets.iemocap import (
    FEATURE_RECIPE, LABEL_PROTOCOL, MODALITY_NAMES, TASK, assert_complete_cache,
    load_manifest, normalize_emotion_label,
)
from msl.protocol import DATASETS
from msl.run import write_json

EXPECTED_SAMPLES = 5531
EXTRACTORS = {
    "audio": (40, "max_frames", dict(type="mfcc", sample_rate=16000, n_mfcc=40,
                                    window_ms=25, hop_ms=10, long_sequence_policy="adaptive_average_pool")),
    "video": (384, "frames_per_utterance", dict(type="mobilevit_frame_embedding",
                                                model="mobilevit_xs.cvnets_in1k", frozen=True,
                                                speaker_crop="dialog_actor_left_else_right",
                                                vertical_content_crop=[0.20, 0.80])),
    "text": (768, "max_tokens", dict(type="distilbert_token_embedding",
                                    model="distilbert-base-uncased", frozen=True)),
}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def diversity(values, train):
    """Measure duplicates without retaining any identifiers in the report."""
    in_train = {v for v, flag in zip(values, train, strict=True) if flag}
    held_out = [v for v, flag in zip(values, train, strict=True) if not flag]
    return dict(distinct=len(set(values)), distinct_train=len(in_train),
                distinct_test=len(set(held_out)), shared_distinct=len(in_train.intersection(held_out)),
                test_rows_seen_in_train=sum(v in in_train for v in held_out))


def check_manifest(rows, spec):
    ids = [row["utterance_id"] for row in rows]
    require(len(set(ids)) == len(rows), "duplicate utterance IDs")
    for row, uid in zip(rows, ids):
        session = row["session_id"]
        dialog = row["dialog_id"]
        require(uid.startswith(f"Ses{session:02d}") and uid.startswith(dialog + "_")
                and uid.rsplit("_", 1)[0] == dialog and row["speaker"] in ("F", "M")
                and uid.rsplit("_", 1)[1].startswith(row["speaker"]), "session/dialog/speaker mismatch")
        require(row["audio_path"] == f"Session{session}/sentences/wav/{dialog}/{uid}.wav"
                and row["video_path"] == f"Session{session}/dialog/avi/DivX/{dialog}.avi",
                "manifest media path mismatch")
        require(0 <= row["start_time"] < row["end_time"] and math.isfinite(row["end_time"]),
                "invalid time interval")
        require(bool(row["transcript"].strip()), "empty transcript")
        require(type(row["label"]) is int and row["label"] == normalize_emotion_label(row["original_emotion"]),
                "invalid emotion mapping")
    sessions = Counter(row["session_id"] for row in rows)
    train_ids, test_ids = set(spec["train_ids"]), set(spec["test_ids"])
    require(train_ids.isdisjoint(test_ids) and train_ids | test_ids == set(sessions),
            "holdout sessions must be disjoint and complete")
    train = [row["session_id"] in train_ids for row in rows]
    splits = {}
    for name, group in (("train", train_ids), ("test", test_ids)):
        subset = [r for r in rows if r["session_id"] in group]
        counts = Counter(r["label"] for r in subset)
        require(set(counts) == set(range(spec["num_classes"])), "split missing an emotion class")
        splits[name] = dict(samples=len(subset), sessions=sorted(group), labels=dict(counts),
                            speakers=len({(r["session_id"], r["speaker"]) for r in subset}),
                            original_emotions=dict(Counter(r["original_emotion"] for r in subset)))
    summary = dict(samples=len(rows), by_session=dict(sessions), splits=splits,
                   utterances=diversity(ids, train),
                   dialogs=diversity([r["dialog_id"] for r in rows], train),
                   transcripts=diversity([" ".join(r["transcript"].casefold().split()) for r in rows], train))
    return summary, ids, train


def video_diagnostics(x, rows, digests, fallback):
    """Constant clips and repeated final frames are separate observations."""
    repeated = (x == x[:, -1:]).all(-1).flip(1).cumprod(1).sum(1)
    constant = repeated == x.size(1)
    indexes = torch.where(constant)[0].tolist()
    return dict(tail_frame_fallback_count=int(fallback), constant_clips=len(indexes),
                constant_distinct=len({digests[i] for i in indexes}),
                affected_dialogs=len({rows[i]["dialog_id"] for i in indexes}),
                constant_by_session=dict(Counter(rows[i]["session_id"] for i in indexes)),
                constant_by_label=dict(Counter(rows[i]["label"] for i in indexes)),
                nonconstant_repeated_tail_frames=int((repeated[~constant] - 1).sum()))


def check_features(cache, name, ids, train, metadata, rows):
    payload = torch.load(cache / f"{name}.pt", map_location="cpu", weights_only=True)
    require(payload["sample_ids"] == ids, f"{name} sample order mismatch")
    x, lengths, recipe = payload["features"], payload["lengths"], payload["feature_extractor"]
    width, limit, expected = EXTRACTORS[name]
    require(all(recipe.get(k) == v for k, v in expected.items()), f"{name} extractor mismatch")
    require(x.shape == (len(ids), recipe[limit], width) and x.dtype == torch.float16,
            f"{name} feature shape or dtype mismatch")
    require(lengths.shape == (len(ids),) and lengths.dtype == torch.long
            and 0 < int(lengths.min()) <= int(lengths.max()) <= x.size(1), f"{name} invalid lengths")
    if name == "video":
        require(int(lengths.min()) == x.size(1), "video frame count mismatch")
    details = dict(shape=list(x.shape), length_min=int(lengths.min()), length_max=int(lengths.max()))
    if metadata is not None:
        require(all(metadata.get(k) == v for k, v in details.items())
                and metadata["feature_extractor"] == recipe, f"{name} metadata mismatch")

    digests = []
    for start in range(0, len(ids), 64):
        chunk = x[start:start+64]
        require(bool(torch.isfinite(chunk).all()), f"{name} contains nonfinite values")
        valid = torch.arange(x.size(1))[None, :] < lengths[start:start+64, None]
        nonzero = (chunk != 0).any(-1)
        require(not bool((nonzero & ~valid).any()), f"{name} nonzero padding")
        require(bool(nonzero.any(1).all()), f"{name} all-zero sequence")
        # Compare valid bytes only. Repeated words may give identical text embeddings.
        for i, seq in enumerate(chunk):
            data = seq[:int(lengths[start+i])].contiguous().numpy()
            digests.append(hashlib.sha256(data).digest())
    details.update(dtype=str(x.dtype), distinct_sequences=diversity(digests, train),
                   at_max_length=int((lengths == x.size(1)).sum()),
                   all_finite=True, zero_padding=True, aligned=True)
    if name == "video":
        details.update(video_diagnostics(x, rows, digests, recipe["tail_frame_fallback_count"]))
    return details, digests


def audit(cache):
    assert_complete_cache(cache)
    manifest = load_manifest(cache)
    meta_path = cache / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else None
    header = dict(dataset="iemocap", variant="full", task=TASK, label_protocol=LABEL_PROTOCOL,
                  feature_recipe=FEATURE_RECIPE, num_samples=EXPECTED_SAMPLES)
    for source in (manifest, meta):
        if source is not None:
            require(all(source.get(k) == v for k, v in header.items()), "cache header mismatch")
    rows = manifest["samples"]
    require(len(rows) == EXPECTED_SAMPLES, "unexpected number of utterances")
    summary, ids, train = check_manifest(rows, DATASETS["iemocap"])
    details, signatures = {}, []
    for name in MODALITY_NAMES:
        stats = meta["modalities"][name] if meta is not None else None
        details[name], digests = check_features(cache, name, ids, train, stats, rows)
        signatures.append(digests)
    joint = diversity(list(zip(*signatures, strict=True)), train)
    require(joint["shared_distinct"] == 0, "identical multimodal features across train and test")
    warnings = []
    if details["video"]["constant_clips"]:
        warnings.append("constant_video_features")
    if details["text"]["distinct_sequences"]["shared_distinct"]:
        warnings.append("shared_text_features_across_sessions")
    return dict(**header, manifest=summary, modalities=details, joint_features=joint,
                metadata_checked=meta is not None, status="passed", warnings=warnings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/iemocap-v1"))
    args = parser.parse_args()
    report = audit(args.root / "feature_cache" / "processed" / FEATURE_RECIPE)
    write_json(args.root / "audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
