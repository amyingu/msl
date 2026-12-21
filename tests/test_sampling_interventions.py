"""Check both priority rules and the equal-step pretraining diagnostic."""
from collections import Counter
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, RandomSampler

from experiment.alignment.sampling_results import ARMS, summarize
from experiment.alignment.sampling_train import prepared
from msl.discovery.encoder_pretraining import EqualBatches
from msl.split_learning.alignment import LeastUsedIdBinder, SampleIdBinder


class SamplingInterventionTest(TestCase):
    def test_priority_with_changing_availability_and_rare_classes(self):
        rng = random.Random(100)
        for strict in (False, True):
            for test in range(60):
                sizes = [rng.randrange(1, 16) for _ in range(rng.randrange(1, 12))]
                data = {i: [f"{i}/{j}" for j in range(n)] for i,n in enumerate(sizes)}
                size = rng.randint(1, max(1, sum(sizes)//2))
                binder = LeastUsedIdBinder(size, test, {}, strict=strict)
                labels = SampleIdBinder(size, test, {})
                history = Counter()
                for _ in range(20):
                    pools = {y: rng.sample(ids, rng.randint((len(ids)+1)//2, len(ids))) for y,ids in data.items()}
                    targets, picked = binder._draw(pools)
                    expected, _ = labels._draw(pools)
                    self.assertEqual(len(set(picked)), size)
                    self.assertTrue(all(uid in pools[y] for y,uid in zip(targets,picked,strict=True)))
                    if not strict:
                        self.assertEqual(expected, targets)
                    buckets = [set().union(*pools.values())] if strict else [set(v) for v in pools.values()]
                    for bucket in buckets:
                        taken, rest = bucket.intersection(picked), bucket.difference(picked)
                        if taken and rest:
                            self.assertLessEqual(max(history[i] for i in taken), min(history[i] for i in rest))
                    history.update(picked)
                    self.assertEqual(history, binder.uses)

    def test_same_epoch_shuffles_no_duplicate_training_rows(self):
        for n in (1406, 1411):
            for k in (22, 23):
                data = torch.arange(n)
                a, b = (torch.Generator().manual_seed(42) for _ in range(2))
                original = DataLoader(data, batch_size=64, shuffle=True, generator=a)
                balanced = DataLoader(data, batch_sampler=EqualBatches(RandomSampler(data, generator=b), k),
                                      generator=b)
                for _ in range(5):
                    target, actual = torch.cat(list(original)), list(balanced)
                    self.assertEqual(len(actual), k)
                    self.assertTrue(torch.equal(target, torch.cat(actual)))
                    self.assertLessEqual(max(map(len, actual))-min(map(len, actual)), 1)
        for k in (0, 5):
            with self.assertRaises(ValueError):
                EqualBatches(range(4), k)

    def test_encoder_override_never_changes_split_or_discovery(self):
        with TemporaryDirectory() as work:
            base = Path(work)
            original = base / "preparation/d"
            original.mkdir(parents=True)
            for name in ("dataset.pt", "partition.json", "formal_modality.csv", "discovery", "encoders"):
                (original/name).touch()
            legacy = base / "legacy"
            legacy.mkdir()
            active = prepared(base/"run", base, "d", legacy) / "d"
            self.assertTrue((active/"encoders").samefile(legacy))
            for name in ("dataset.pt", "partition.json", "formal_modality.csv", "discovery"):
                self.assertTrue((original/name).samefile(active/name))

    def test_paired_effect_sign_and_mismatched_draws(self):
        rows = []
        for v, s in ARMS:
            for seed in (101,202,303):
                x = 75 + int(v=="old") + 2*int(s!="random")
                rows.append(dict(dataset="d", fold=0, seed=seed, weights=v,sampler=s, accuracy_pct=x,
                                 macro_f1_pct=x, accuracy_20_pct=60, accuracy_100_pct=70,
                                 distinct=500, seen_pct=50., max_uses=8, repeated=20, class_tv_pct=0.,
                                 batch_sha256=f"{s}-{seed}"))
        with patch("experiment.alignment.sampling_results.PANELS", {"d":1}):
            summary, pairs = summarize(rows)
            self.assertEqual(len(summary), 6)
            change = next(r for r in pairs if r["treatment"]=="old/least" and r["reference"]=="new/random")
            self.assertEqual((change["accuracy_pp"],change["wins"]), (3,3))
            rows[-1]["batch_sha256"] = "other"
            with self.assertRaisesRegex(ValueError, "encoder control"):
                summarize(rows)
