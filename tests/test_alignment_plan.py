"""Feasibility, causality and accounting checks for ID-constrained schedules."""
from itertools import permutations, product
import unittest
from unittest.mock import patch

from experiment.alignment import plan
from msl.config import d2d_config
from msl.d2d.clock import StageCost
from msl.d2d.wireless import assign_physical_world
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler


class AlignmentPlanTest(unittest.TestCase):
    def test_exact_common_batch_and_no_fallback(self):
        queues = ["ab", "cd", "ef"]
        local = {c: list(range(64)) for c in "abcdef"}
        local["b"][-1] = 85
        eligible = plan.candidates(queues, local)
        self.assertEqual(eligible, {k: 64 for k in product("a", "cd", "ef")})
        with self.assertRaisesRegex(ValueError, "no feasible"):
            plan.repair_shuffle(queues, eligible, 101)
        with self.assertRaisesRegex(ValueError, "no tuple"):
            plan.feasible_cover(queues, {})
        local["b"][-1] = 0
        with self.assertRaisesRegex(ValueError, "duplicate"):
            plan.candidates(queues, local)

    def test_shuffle_minimizes_changes_and_cycle_minimizes_cost(self):
        for queues in (["abc", "def"], ["abc", "def", "ghi"]):
            groups = {c: i for i, q in enumerate(queues) for c in q}
            sched = FixedBudgetGroupRoundRobinScheduler(groups, len(queues), 202)
            initial = [tuple(sched.sample_round()) for _ in queues[0]]
            scores = {k: float((i + 3) ** 2 % 19) for i, k in enumerate(product(*queues))}
            self.assertEqual(plan.repair_shuffle(queues, scores, 202), initial)
            del scores[initial[0]]
            covers = [list(zip(queues[0], *others, strict=True))
                      for others in product(*(permutations(q) for q in queues[1:]))]
            valid = [cover for cover in covers if all(k in scores for k in cover)]

            def changes(order):
                by_first = {k[0]: k for k in order}
                return sum(a != b for row in initial for a, b in zip(row, by_first[row[0]], strict=True))

            repaired = plan.repair_shuffle(queues, scores, 202)
            self.assertEqual([r[0] for r in repaired], [r[0] for r in initial])
            self.assertEqual(changes(repaired), min(map(changes, valid)))
            result = plan.feasible_cover(queues, scores)
            self.assertAlmostEqual(sum(scores[k] for k in result),
                                   min(sum(scores[k] for k in cover) for cover in valid))
            self.assertEqual([scores[k] for k in result], sorted(scores[k] for k in result))

    def test_full_replay_uses_only_valid_tuples_and_charges_catalog_once(self):
        groups = {f"{g}{i}": g for g in range(2) for i in range(10)}
        local = {c: [f"opaque-{c[1]}-{i}" for i in range(70)] for c in groups}
        world = assign_physical_world(sorted(groups), 101, d2d_config(), "test")
        stages = {c: [StageCost(0, "test", 1, 1, 4, 4, 4)] for c in groups}
        ref = [dict(round=i, sync_s=0., server_s=1., up_bytes=512, down_bytes=1536)
               for i in range(1, 201)]
        info = dict(groups=groups, server_s=1., aggregation_s=0., sync_bytes={})
        start = dict(init_s=2., init_up=100, init_down=200)

        def choose(method, ids, stages, batches, channel, i):
            self.assertEqual(method, "msl")
            self.assertEqual(ids[0][1], ids[1][1])
            if channel is not world:
                self.assertEqual(i, 1)
                self.assertEqual(channel.uplink_fading_power, {1: dict.fromkeys(groups, 1.)})
                self.assertEqual(channel.uplink_fading_power, channel.downlink_fading_power)
                return []
            return [(ids[0], ids[1], 0)] if i % 2 else []

        def flow(channel, i, payload, direction):
            self.assertEqual(set(payload.values()), {16 * (70 if len(payload) == 20 else 64)})
            if len(payload) == 20:
                self.assertEqual((i, direction), (1, "uplink"))
            return {"c": 0.5 if direction == "uplink" else 0.25}

        for policy in ("shuffle", "cycle"):
            with (patch.object(plan.plan, "inputs", return_value=(info, stages, world, ref)),
                  patch.object(plan, "initialization", return_value=start),
                  patch.object(plan, "choose", side_effect=choose) as offload,
                  patch.object(plan, "costs", return_value=(2., 20)),
                  patch.object(plan, "flow", side_effect=flow)):
                rows = plan.build_plan("test", 0, 101, policy, groups, local)
            self.assertEqual(offload.call_count, 200 + (10 if policy == "cycle" else 0))
            self.assertEqual([r["selected"] for r in rows], [r["selected"] for r in rows[:10]] * 20)
            self.assertNotIn("opaque-", str(rows))
            self.assertEqual(sum(r["catalog_bytes"] for r in rows), 70 * 20 * 16)
            self.assertEqual(sum(r["catalog_s"] for r in rows), 0.5)
            size = 300 + 70 * 20 * 16
            elapsed = 2.5
            for i, row in enumerate(rows, 1):
                self.assertEqual((row["pairs"], row["common_ids"]), (i % 2, 70))
                self.assertEqual(row["up_bytes"], 512 + 2 * 64 * 16)
                self.assertEqual(row["down_bytes"], row["up_bytes"])
                size += 2 * row["up_bytes"] + 20
                self.assertEqual(row["cumulative_bytes"], size)
                elapsed += 3.75 + row["select_s"] + row["search_s"]
                self.assertAlmostEqual(row["cumulative_s"], elapsed)


if __name__ == "__main__":
    unittest.main()
