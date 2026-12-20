"""Small deterministic checks for the online order policies, without archived runs."""
from contextlib import ExitStack
from hashlib import sha256
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiment.order import plan
from msl.d2d.clock import StageCost
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler


class OrderPlanTest(unittest.TestCase):
    def setUp(self):
        self.groups = {f"{g}{i}": g for g in range(2) for i in range(10)}
        self.world = SimpleNamespace(frequency_hz={c: 1 + int(c[1]) for c in self.groups})
        self.stages = {c: [StageCost(0, "test", 1, 1, 4, 4, 4)] for c in self.groups}
        patches = ExitStack()
        self.addCleanup(patches.close)
        self.flow = patches.enter_context(patch.object(plan, "flow", return_value={"c": .25}))
        self.choose = patches.enter_context(patch.object(plan, "choose", return_value=[]))
        self.costs = patches.enter_context(patch.object(plan, "costs", return_value=(1., 0)))

    def rows(self, policy):
        return list(plan.decisions(policy, self.groups, 101, self.stages, self.world))

    def test_static_permutations_and_hash(self):
        original = FixedBudgetGroupRoundRobinScheduler(self.groups, 2, 101)
        initial = [" ".join(original.sample_round()) for _ in range(plan.ROUNDS)]
        shuffled = self.rows("shuffle")
        self.assertEqual([r["selected"] for r in shuffled], initial)
        self.assertEqual(plan.selection_digest(shuffled), sha256("\n".join(initial).encode()).hexdigest())
        fast = self.rows("fast")
        self.assertEqual([r["selected"] for r in fast], [f"0{i} 1{i}" for i in reversed(range(10))] * 20)
        for rows in (shuffled, fast):
            plan.verify_rounds(rows, self.groups)
        fast[3]["selected"] = fast[0]["selected"]
        with self.assertRaises(ValueError):
            plan.verify_rounds(fast, self.groups)
        fast[3]["selected"] = "16 06"
        with self.assertRaises(ValueError):
            plan.verify_rounds(fast, self.groups)

    def test_dynamic_current_channel_and_eligibility(self):
        def coord(world, index, sizes, direction):
            self.assertEqual((world, index, direction), (self.world, 1, "downlink"))
            self.assertEqual(set(sizes.values()), {64 * 8})
            return {"c": 0. if tuple(sizes) == ("07", "18") else 2.}

        self.flow.side_effect = coord
        row = next(plan.decisions("dynamic", self.groups, 101, self.stages, self.world))
        self.assertEqual((row["selected"], row["score_s"], row["candidates"]), ("07 18", 1., 9))
        self.assertEqual(self.choose.call_count, 1)
        self.assertEqual(self.choose.call_args.args[1], ["07", "18"])
        tested = {tuple(call.args[0]) for call in self.costs.call_args_list}
        self.assertEqual(tested, {(f"0{i}", f"1{j}") for i in (7, 8, 9) for j in (7, 8, 9)})
        self.assertTrue(all(call.args[1] == [] for call in self.costs.call_args_list))

    def test_joint_retains_plan_and_includes_search_cpu(self):
        self.choose.side_effect = lambda _, ids, *args: [(ids[0], ids[1], 0)]

        def modeled(ids, pairs, stages, batches, world, index):
            self.assertEqual(index, 1)
            self.assertEqual(pairs, [(ids[0], ids[1], 0)])
            return (0.5 if ids == ["08", "17"] else 1.), 42

        self.costs.side_effect = modeled
        with patch.object(plan.time, "process_time_ns", side_effect=range(0, 100000, 1000)):
            row = next(plan.decisions("joint", self.groups, 101, self.stages, self.world))
        self.assertEqual(self.choose.call_count, 9)
        self.assertEqual((row["selected"], row["d2d_bytes"], row["score_s"]), ("08 17", 42, .75))
        self.assertEqual(row["search_s"], 9e-6)
        self.assertAlmostEqual(row["select_s"] + row["search_s"], 20e-6)

    def test_ties_use_local_cost_then_client_id(self):
        for policy in ("dynamic", "joint"):
            rows = self.rows(policy)
            plan.verify_rounds(rows, self.groups)
            self.assertEqual([r["candidates"] for r in rows], ([9] * 8 + [4, 1]) * 20)
            self.assertEqual(rows[0]["selected"], "09 19")
            self.assertEqual(rows[9]["selected"], "00 10")
        self.world.frequency_hz = dict.fromkeys(self.groups, 1.)
        self.assertEqual(self.rows("dynamic")[0]["selected"], "00 10")

    def test_cumulative_costs_include_startup_and_periodic_sync(self):
        info = dict(init_s=7., init_up=9, init_down=11, sync_bytes=dict.fromkeys(self.groups, 4),
                    server_s=1., aggregation_s=.5, groups=self.groups)
        rows = self.rows("shuffle")
        reference = []
        for r in rows:
            sync = int(r["round"] % 10 == 0)
            reference.append(dict(**r, sync_s=sync, server_s=1., up_bytes=512 + sync * 80,
                                  down_bytes=1536 + sync * 80,
                                  round_s=2.25 + sync + r["select_s"] + r["search_s"]))
        replay = plan.replay(info, self.stages, self.world, reference, "shuffle", rows)
        self.assertAlmostEqual(replay[-1]["cumulative_s"], 7. + sum(r["round_s"] for r in replay))
        self.assertEqual(replay[-1]["cumulative_bytes"], 20 + 200 * 2048 + 20 * 160)
        reference[0]["device_network_s"] = 99
        with self.assertRaises(ValueError):
            plan.replay(info, self.stages, self.world, reference, "shuffle", rows)


if __name__ == "__main__":
    unittest.main()
