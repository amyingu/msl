"""Small independent checks for full-cycle scheduling and radio causality."""
from dataclasses import replace
from itertools import permutations, product
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiment.order import cycle, extend, metrics, package, plan
from experiment.submission.common import digest, export_json
from msl.config import d2d_config
from msl.d2d.wireless import assign_physical_world


class CycleTest(unittest.TestCase):
    def test_extend_preserves_original_controls_and_rejects_changes(self):
        with TemporaryDirectory() as tmp:
            base, root = Path(tmp) / "base", Path(tmp) / "new"
            meta = dict(policies=dict(shuffle={"time": 1.5}))
            old = dict(policy="shuffle", round=1, selected="a b")
            metrics.write(base / "no_d2d.csv", [old])
            export_json(base / "world.json", meta)
            export_json(base / "run.json", dict(seed=101))
            manifest = [dict(source=p.name, sha256=digest(p)) for p in base.iterdir()]
            metrics.write(base / "tables/inputs.csv", manifest)
            with self.assertRaises(ValueError):
                extend.snapshot(base, base)
            extend.snapshot(base, root)
            self.assertEqual(metrics.policies(root), (*metrics.POLICIES, "cycle"))
            meta["policies"]["cycle"] = {"time": 1.}
            export_json(root / "world.json", meta)
            metrics.write(root / "no_d2d.csv", [old, dict(old, policy="cycle")])
            extend.snapshot(base, root)
            files = set(root.iterdir())
            package.verify_controls(root, files)
            self.assertNotIn("cycle", json.loads((base / "world.json").read_text())["policies"])
            meta["policies"]["shuffle"]["time"] = .1
            export_json(root / "world.json", meta)
            with self.assertRaises(ValueError):
                package.verify_controls(root, files)
            with self.assertRaises(ValueError):
                extend.snapshot(base, root)

    def test_cover_matches_exhaustive_two_to_four_groups(self):
        rng = random.Random(508)
        for count, n in product((2, 3, 4), range(1, 5)):
            groups = [[(g, i) for i in range(n)] for g in range(count)]
            for _ in range(4):
                scores = {k: rng.random() for k in product(*groups)}
                result = cycle.minimum_cover(groups, scores)
                best = min(sum(scores[k] for k in zip(groups[0], *rest, strict=True))
                           for rest in product(*(permutations(ids) for ids in groups[1:])))
                self.assertEqual(len(result), n)
                self.assertEqual([scores[k] for k in result], sorted(scores[k] for k in result))
                self.assertAlmostEqual(sum(scores[k] for k in result), best)

    def test_avoid_front_loading_when_it_forces_a_slow_last_round(self):
        scores = {("a", "c"): 1., ("a", "d"): 2., ("b", "c"): 3., ("b", "d"): 100.}
        self.assertEqual(cycle.minimum_cover(["ab", "cd"], scores), [("a", "d"), ("b", "c")])
        for invalid in ([], ["a"], ["ab", "c"], ["ab", "bc"], ["", ""]):
            with self.assertRaises(ValueError):
                cycle.minimum_cover(invalid, scores)
        for bad in (float("nan"), -1, float("inf")):
            with self.assertRaises(ValueError):
                cycle.minimum_cover(["a", "b"], {("a", "b"): bad})

    def test_static_matching_and_current_round_offloading(self):
        for count in (2, 3):
            groups = {f"{g}{i}": g for g in range(count) for i in range(10)}
            world = assign_physical_world(sorted(groups), 101, d2d_config(), "test")
            # Supplying no sampled channels at all must be valid at planning time.
            blind = replace(world, uplink_fading_power={}, downlink_fading_power={})
            visits = []

            def choose(method, ids, stages, batches, channel, i):
                self.assertEqual(method, "msl")
                visits.append((channel is world, i))
                if channel is not world:
                    self.assertEqual(i, 1)
                    self.assertEqual(channel.uplink_fading_power, {1: dict.fromkeys(groups, 1.)})
                    self.assertEqual(channel.downlink_fading_power, channel.uplink_fading_power)
                    return []
                return [(ids[0], ids[1], 0)] if i % 2 == 1 else []

            def costs(ids, pairs, stages, batches, channel, i):
                return 1 + max(int(c[1]) for c in ids), 8 if pairs else 0

            with (patch.object(cycle, "choose", side_effect=choose),
                  patch.object(cycle, "costs", side_effect=costs),
                  patch.object(cycle, "flow", return_value={"t": 0.125})):
                order, scores = cycle.build(dict(reversed(list(groups.items()))), {}, {}, blind, 64)
                visits.clear()
                rows = list(plan.decisions("cycle", groups, 101, {}, world))
            plan.verify_rounds(rows, groups)
            self.assertEqual(visits, [(False, 1)]*(10**count) + [(True, i) for i in range(1, 201)])
            self.assertEqual([tuple(row["selected"].split()) for row in rows], order * 20)
            self.assertEqual([row["score_s"] for row in rows], [scores[k] for k in order] * 20)
            for i, row in enumerate(rows, 1):
                self.assertEqual(row["setup_s"] > 0, i == 1)
                self.assertGreaterEqual(row["select_s"], row["setup_s"])
                self.assertEqual(row["pairs"], i % 2)
                self.assertEqual(len(json.loads(row["plan"])), i % 2)
                self.assertEqual(row["candidates"], 10**count if i == 1 else 1)


if __name__ == "__main__":
    unittest.main()
