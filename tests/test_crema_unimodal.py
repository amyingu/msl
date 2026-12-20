"""Synthetic checks for stream isolation and the compact offline evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiment.crema import unimodal as uni
from experiment.har import metrics
from msl.run import digest, write_json
from tests.test_crema_metrics import splits


def make_fold(folder, split):
    panel = folder / "preparation/cremad"
    ids = [f"client_{i:03d}" for i in range(20)]
    truth = {c: uni.STREAMS[i//10] for i, c in enumerate(ids)}
    metrics.write(panel / "formal_modality.csv",
                  [dict(client_id=c, true_modality_id=i//10, true_modality_name=truth[c]) for i, c in enumerate(ids)])
    groups = [dict(client_id=c, method="isodata", pred_cluster=i//10) for i, c in enumerate(ids)]
    stats = dict(method="isodata", q_hat="2", true_q="2", ari="1", q_correct="True", exact_partition="True")
    metrics.write(panel / "discovery/assignments.csv", groups)
    metrics.write(panel / "discovery/metrics.csv", [stats])
    metrics.write(folder / "training/M1/schedule_budget.csv",
                  [dict(dataset="cremad", method=m, discovery_method="isodata", q_hat=2, clients_per_round=2)
                   for m in split["methods"]])
    split.update(client_assignments=dict(audio=ids[:10], video=ids[10:]), pretraining={}, dropout=.2,
                 server_lr=.0002, client_lr=.0002, artifacts={"dataset.pt": "data", "partition.json": "partition",
                 "formal_modality.csv": digest(panel / "formal_modality.csv")})
    write_json(folder / "protocol.json", split)
    files = {str(path.relative_to(folder)): digest(path) for path in folder.rglob("*") if path.is_file()}
    files.update({f"preparation/cremad/encoders/{c}.pt": "weights-" + c for c in ids})
    fold = split["fold"]
    write_json(folder / "discovery.json", dict(dataset="cremad", fold=fold, isodata=stats, artifacts=files))
    sha = digest(folder / "discovery.json")
    for seed in uni.SEEDS:
        for key in ("msl", "audio", "video"):
            score = dict(msl=.8, audio=1. if seed == 101 else .5, video=.75)[key]
            rows = [dict(round=i, accuracy=1., macro_f1=score, weighted_f1=score) for i in metrics.expected_rounds()]
            if key == "msl":
                path = folder / "training/M1/cremad/isodata" / f"seed_{seed}.csv"
                metrics.write(path, rows)
                write_json(folder / "runs/isodata" / f"seed_{seed}.json",
                           dict(dataset="cremad", fold=fold, method="isodata", seed=seed, discovery_sha256=sha,
                                artifacts={str(path.relative_to(folder)): digest(path)}))
            else:
                path = folder / "unimodal" / key / f"seed_{seed}.csv"
                metrics.write(path, rows)
                write_json(path.with_suffix(".json"), dict(**uni.metadata(folder, split, truth, sha, key),
                                                          seed=seed, csv_sha256=digest(path)))


class UnimodalTests(unittest.TestCase):
    def test_offline_summary_and_integrity(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for i, split in enumerate(splits()):
                make_fold(root / "cremad" / f"fold_{i}", split)
            uni.summarize(root)
            summary = metrics.read(root / "tables/unimodal_summary.csv")
            self.assertEqual(len(metrics.read(root / "tables/unimodal_curves.csv")), 45*21)
            row = next(row for row in summary if row["metric"] == "macro_f1")
            self.assertEqual((row["run_wins"], row["fold_wins"]), ("10", "5"))
            self.assertAlmostEqual(float(row["msl_minus_best_pp"]), 5.)
            self.assertAlmostEqual(float(row["run_mean_gain_vs_best_pp"]), -10/3)
            path = root / "cremad/fold_0/unimodal/video/seed_101.json"
            stamp = json.loads(path.read_text())
            for key, value in (("pretrained_sha256", {}), ("clients_per_round", 2), ("assignments", {}),
                               ("train", 0), ("csv_sha256", "wrong")):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    write_json(path, dict(stamp, **{key: value}))
                    uni.summarize(root)

    def test_video_view_retains_original_client_partition_and_only_video(self):
        try:
            import torch
        except ImportError:
            self.skipTest("training dependency unavailable")
        from experiment.har.protocol import settings
        from msl.datasets.pipeline import write_partition
        split = settings("cremad", 0)
        split.update(source_sha256="fixture", shapes=[[3, 4], [2, 5]])
        payload = dict(dataset="cremad", fold=0, source_sha256="fixture", modality_names=split["modalities"],
                       modality_input_shapes=split["shapes"], modality_encoder_types=split["encoder_types"])
        for side in ("train", "test"):
            ids = torch.tensor(split[side+"_ids"])
            labels = torch.arange(len(ids)) % 6
            split[side], split[side+"_counts"] = len(ids), torch.bincount(labels).tolist()
            payload[side] = dict(subject_ids=ids, labels=labels,
                                 modalities=[torch.zeros(len(ids), *shape) for shape in split["shapes"]])
        with TemporaryDirectory() as temp:
            write_partition(Path(temp), "cremad", payload)
            original = json.loads((Path(temp) / "partition.json").read_text())
            panel, data = uni.project(original, payload, split, "video")
            self.assertEqual(panel["clients"], original["clients"][10:])
            self.assertEqual(panel["modalities"][0]["modality_id"], 0)
            self.assertEqual(data["modality_names"], ["video"])
            self.assertIs(data["test"]["modalities"][0], payload["test"]["modalities"][1])
            original["clients"][10]["sample_indices"].reverse()
            with self.assertRaises(ValueError):
                uni.project(original, payload, split, "video")
