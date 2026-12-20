"""Small synthetic order experiment for the standard-library audit CLI."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch as mock_patch

from experiment.order import metrics as m


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def patch(path, **updates):
    data = json.loads(path.read_text())
    data.update(updates)
    path.write_text(json.dumps(data))


def fixture(root):
    folder = root / "pamap2/fold_0"
    folder.mkdir(parents=True)
    weights = folder / "weights.json"
    weights.write_text('{"fixture": true}')
    groups = {f"{g}{i}": g for g in range(2) for i in range(10)}
    for seed in m.SEEDS:
        for policy in m.POLICIES:
            dest = folder / f"seed_{seed}" / policy
            key = dict(dataset="pamap2", fold=0, seed=seed, policy=policy)
            interval = dict(shuffle=2., fast=1.5, joint=1.25, dynamic=.75)[policy]
            shift = dict(shuffle=0, fast=1, dynamic=2, joint=1)[policy]
            rounds = []
            for i in range(1, 201):
                ids = " ".join(f"{g}{(i+shift)%10}" for g in range(2))
                rounds.append(dict(round=i, selected=ids, pairs=1, d2d_bytes=256, select_s=.25,
                                   search_s=.125, round_s=interval, cumulative_s=10+i*interval))
            m.write(dest / "rounds.csv", rounds)
            order = sha256("\n".join(r["selected"] for r in rounds).encode()).hexdigest()
            plan = dict(**key, groups=groups, world_hash=f"world-{seed}", init_s=10, selection_sha256=order,
                        rounds_sha256=digest(dest / "rounds.csv"))
            (dest / "plan.json").write_text(json.dumps(plan))
            hit = {101: 20, 202: 40, 303: 500} if policy == "shuffle" else {101: 10, 202: 500, 303: 10}
            curve = [dict(round=i, accuracy=.8 if i >= hit[seed] else .5, macro_f1=.5, weighted_f1=.6)
                     for i in range(201)]
            m.write(dest / "curve.csv", curve[::10])
            m.write(dest / "early.csv", curve[:11])
            run = dict(**key, plan_sha256=digest(dest / "plan.json"), weights_sha256=digest(weights),
                       selection_sha256=order, curve_sha256=digest(dest / "curve.csv"),
                       early_sha256=digest(dest / "early.csv"), reused_from="fast" if policy == "joint" else "")
            if policy == "shuffle":
                m.write(dest / "reference.csv", curve[::10])
                run.update(reference_sha256=digest(dest / "reference.csv"))
            (dest / "run.json").write_text(json.dumps(run))
    return folder


def find(rows, **key):
    return next(r for r in rows if all(r[k] == v for k, v in key.items()))


class OrderMetricsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = fixture(self.root)

    def test_observed_budgets_cap_at_200_and_no_interpolation(self):
        tables = m.aggregate(self.root, ["pamap2"])
        self.assertEqual((len(tables["runs"]), len(tables["curves"])), (12, 12*30))
        self.assertEqual(len(tables["seeds"]), 12)
        self.assertEqual(len(m.read(self.root / "tables/folds.csv")), 4)
        for policy, budget, completed, point in (("dynamic", 5, 13, 10), ("joint", 5, 8, 8),
                                                 ("fast", 50, 66, 60), ("fast", 200, 200, 200)):
            row = find(tables["budgets"], policy=policy, seed=101, shuffle_round=budget)
            self.assertEqual((row["completed_round"], row["observed_round"]), (completed, point))
            self.assertLessEqual(row["observed_s"], row["deadline_s"])
        self.assertIsNone(m.observe(m.Trace({}, [10.], {}, {}, {}), 9.)["accuracy_pct"])
        fast = find(tables["summary"], policy="fast")
        self.assertEqual((fast["first5_s"], fast["first10_s"], fast["warm_s"], fast["cold_s"]), (7.5,15,300,310))
        self.assertEqual((fast["cold_wins"], fast["cold_saved_s"], fast["d2d_bytes"]), (3, 100, 51200))
        self.assertEqual((fast["accuracy_wins"], fast["accuracy_ties"], fast["accuracy_losses"]), (1,1,1))
        self.assertIsNone(fast["accuracy_sd_fold"])

    def test_paired_targets_include_startup_and_preserve_censoring(self):
        tables = m.aggregate(self.root, ["pamap2"])
        fast = find(tables["target_summary"], policy="fast", target_pct=80)
        self.assertEqual((fast["hits"], fast["shuffle_hits"], fast["paired_count"]), (2,2,1))
        self.assertIsNone(fast["first_s"])
        self.assertEqual((fast["paired_first_s"], fast["paired_shuffle_first_s"], fast["paired_saved_s"]), (25,50,25))
        missing = find(tables["target_seeds"], policy="fast", seed=202, target_pct=80)
        self.assertEqual(missing["paired_count"], 0)
        self.assertIsNone(missing["paired_saved_s"])
        self.assertEqual({r["target_pct"] for r in tables["targets"]}, {75,80})
        trace = m.Trace({}, [10.], {0: {"accuracy_pct": 72}}, {}, {})
        extra = {"runs": [], "targets": [], "curves": [], "budgets": []}
        trace.times *= 201
        trace.scores = {i: {"accuracy_pct": 72} for i in (0,*m.BUDGETS)}
        trace.record = dict.fromkeys((*m.CLOCK, *(k+"_pct" for k in m.METRICS)), 1)
        m.collect(extra, dict(dataset="cremad"), trace, trace)
        self.assertEqual(find(extra["targets"], target_pct=70)["first_round"], 0)

    def test_reuse_requires_identical_order_and_no_cycle(self):
        seed = self.folder / "seed_101"
        joint = seed / "joint/run.json"
        patch(joint, reused_from="dynamic")
        with self.assertRaisesRegex(ValueError, "reuse mismatch"):
            m.aggregate(self.root, ["pamap2"])
        patch(joint, reused_from="fast")
        patch(seed / "fast/run.json", reused_from="joint")
        with self.assertRaisesRegex(ValueError, "invalid reuse source"):
            m.aggregate(self.root, ["pamap2"])

    def test_rehashed_bad_timings_and_checkpoint_mismatch_fail(self):
        dest = self.folder / "seed_101/shuffle"
        path = dest / "rounds.csv"
        rows = m.read(path)
        for update in (dict(cumulative_s=17), dict(d2d_bytes=-1), dict(round_s="nan"), dict(selected="01 11")):
            m.write(path, [rows[0], dict(rows[1], **update), *rows[2:]])
            patch(dest / "plan.json", rounds_sha256=digest(path))
            patch(dest / "run.json", plan_sha256=digest(dest / "plan.json"))
            with self.subTest(update=update), self.assertRaises(ValueError):
                m.aggregate(self.root, ["pamap2"])
        m.write(path, rows)
        patch(dest / "plan.json", rounds_sha256=digest(path))
        early = dest / "early.csv"
        rows = m.read(early)
        rows[-1]["accuracy"] = .9
        m.write(early, rows)
        patch(dest / "run.json", plan_sha256=digest(dest / "plan.json"), early_sha256=digest(early))
        with self.assertRaisesRegex(ValueError, "early checkpoints"):
            m.aggregate(self.root, ["pamap2"])

    def test_world_and_weights_are_paired(self):
        seed = self.folder / "seed_101"
        dest = seed / "dynamic"
        patch(dest / "plan.json", world_hash="wrong")
        patch(dest / "run.json", plan_sha256=digest(dest / "plan.json"))
        with self.assertRaisesRegex(ValueError, "unmatched inputs"):
            m.aggregate(self.root, ["pamap2"])
        patch(dest / "plan.json", world_hash="world-101")
        patch(dest / "run.json", plan_sha256=digest(dest / "plan.json"))
        for policy in m.POLICIES:
            patch(seed / policy / "run.json", weights_sha256="wrong")
        with self.assertRaisesRegex(ValueError, "weights across seeds"):
            m.aggregate(self.root, ["pamap2"])

    def test_check_initialization_even_if_both_files_match(self):
        dest = self.folder / "seed_101/dynamic"
        for name in ("early", "curve"):
            path = dest / f"{name}.csv"
            rows = m.read(path)
            rows[0]["accuracy"] = .3
            m.write(path, rows)
            patch(dest / "run.json", **{name + "_sha256": digest(path)})
        with self.assertRaisesRegex(ValueError, "unmatched initialization"):
            m.aggregate(self.root, ["pamap2"])

    def test_local_execution_replay_requires_identical_participants(self):
        folder = self.folder / "seed_101/shuffle"
        path = folder / "rounds.csv"
        rows = m.read(path)
        plan = json.loads((folder / "plan.json").read_text())
        plan["stages_sha256"] = "stages"
        local = []
        for row in rows:
            row.update(device_network_s=1.5, coordinate_s=.025, server_s=.05, sync_s=.05)
            local.append(dict(round=row["round"], selected=row["selected"], world_hash="world-101",
                              stages_sha256="stages", device_network_s=1.5, local_network_s=2.5))
        m.write(path, rows)
        _, record, _ = m.clock(path, plan, local)
        self.assertEqual(record["d2d_saved_s"], 200.)
        self.assertAlmostEqual(record["overhead_s"], 75.)
        self.assertAlmostEqual(record["other_s"], 25.)
        local[0]["selected"] = local[1]["selected"]
        with self.assertRaisesRegex(ValueError, "D2D replay"):
            m.clock(path, plan, local)

    def test_scenario_clocks_do_not_add_training_samples(self):
        shared = dict(stages_sha256="stage-costs", groups_sha256="", server_s=.01,
                      aggregation_s=.02, sync_bytes={})
        seed = self.folder / "seed_101"
        other = self.root / "scenarios/pamap2/seed_1001"
        other.mkdir(parents=True)
        policies = {}
        for policy in m.POLICIES:
            path = seed / policy / "plan.json"
            plan = json.loads(path.read_text())
            groups = plan["groups"]
            shared["groups_sha256"] = sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest()
            patch(path, **shared)
            patch(path.with_name("run.json"), plan_sha256=digest(path))
            rows = m.read(path.with_name("rounds.csv"))
            for row in rows:
                row["cumulative_s"] = float(row["cumulative_s"]) - 10
            target = other / f"{policy}.csv"
            m.write(target, rows)
            policies[policy] = dict(rounds_sha256=digest(target), selection_sha256=plan["selection_sha256"],
                                    total_s=rows[-1]["cumulative_s"])
        info = dict(dataset="pamap2", seed=1001, world_hash="new", init_s=0, policies=policies,
                    groups=groups, **shared)
        (other / "world.json").write_text(json.dumps(info))
        with mock_patch.object(m, "EXTRA_SEEDS", [1001]):
            data = m.aggregate(self.root, ["pamap2"])
            self.assertEqual(len(data["runs"]), 12)
            self.assertEqual(len(data["scenario_runs"]), 4)
            row = find(data["scenario_summary"], policy="dynamic")
            self.assertEqual((row["fastest"], row["warm_saved_pct"], row["completed_at_5"]), (1, 62.5, 13))
            patch(other / "world.json", init_s=1)
            with self.assertRaises(ValueError):
                m.aggregate(self.root, ["pamap2"])
