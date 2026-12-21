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


def fixture(root, policies=m.POLICIES):
    folder = root / "pamap2/fold_0"
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / "weights.json"
    weights.write_text('{"fixture": true}')
    groups = {f"{g}{i}": g for g in range(2) for i in range(10)}
    for seed in m.SEEDS:
        for policy in policies:
            dest = folder / f"seed_{seed}" / policy
            key = dict(dataset="pamap2", fold=0, seed=seed, policy=policy)
            interval = dict(shuffle=2., fast=1.5, joint=1.25, dynamic=.75, cycle=1.)[policy]
            shift = dict(shuffle=0, fast=1, dynamic=2, joint=1, cycle=3)[policy]
            rounds = []
            for i in range(1, 201):
                ids = " ".join(f"{g}{(i+shift)%10}" for g in range(2))
                rounds.append(dict(round=i, selected=ids, pairs=1, d2d_bytes=256, select_s=.25,
                                   search_s=.125, round_s=interval, cumulative_s=10+i*interval))
                if policy == "cycle":
                    rounds[-1].update(setup_s=.125 if i == 1 else 0., score_s=.1 + (i-1) % 10)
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

    def enable_cycle(self):
        config = self.root / "cycle.json"
        config.write_text(json.dumps(dict(policy="cycle", period=10, version=1,
                                          nominal_fading_power=1., base_commit="fixture")))
        fixture(self.root, ("cycle",))
        return config

    def test_cycle_is_opt_in_and_included_in_measurements(self):
        self.assertEqual(m.policies(self.root), m.POLICIES)
        config = self.enable_cycle()
        self.assertEqual(m.policies(self.root), (*m.POLICIES, "cycle"))
        tables = m.aggregate(self.root, ["pamap2"])
        self.assertEqual(len(tables["runs"]), 15)
        self.assertEqual(len(tables["budgets"]), 15 * len(m.BUDGETS))
        self.assertEqual(find(tables["inputs"], source=Path("cycle.json"))["sha256"], digest(config))
        row = find(tables["summary"], policy="cycle")
        self.assertEqual((row["first10_s"], row["warm_s"], row["cold_s"], row["select_s"]),
                         (10., 200., 210., 50.))
        self.assertEqual(find(tables["budgets"], policy="cycle", seed=101, shuffle_round=5)["observed_round"], 10)
        self.assertEqual(find(tables["target_summary"], policy="cycle", target_pct=80)["hits"], 2)
        for invalid in (dict(policy="fast"), dict(period=5), dict(version=True), dict(nominal_fading_power=.9)):
            original = config.read_text()
            patch(config, **invalid)
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "cycle.json"):
                m.aggregate(self.root, ["pamap2"])
            config.write_text(original)
        config.unlink()
        self.assertEqual(len(m.aggregate(self.root, ["pamap2"])["runs"]), 12)

    def test_cycle_optional_base_inventory_is_bound_to_config(self):
        config = self.enable_cycle()
        path = self.root / "base_inputs.csv"
        m.write(path, [dict(source="pamap2/fold_0/weights.json", sha256=digest(self.folder / "weights.json"))])
        patch(config, base_inputs_sha256=digest(path))
        result = m.aggregate(self.root, ["pamap2"])
        self.assertEqual(find(result["inputs"], source=Path("base_inputs.csv"))["sha256"], digest(path))
        path.write_text("tampered")
        with self.assertRaisesRegex(ValueError, "base_inputs.csv"):
            m.aggregate(self.root, ["pamap2"])

    def test_cycle_rejects_rehashed_schedule_changes(self):
        self.enable_cycle()
        folder = self.folder / "seed_101/cycle"
        path = folder / "rounds.csv"
        plan = json.loads((folder / "plan.json").read_text())

        def reject(rows, message):
            order = "\n".join(r["selected"] for r in rows)
            m.write(path, rows)
            with self.assertRaisesRegex(ValueError, message):
                m.clock(path, dict(plan, selection_sha256=sha256(order.encode()).hexdigest()))

        rows = m.read(path)
        # Swap two tuples in one period while preserving every participation count.
        changed = [r.copy() for r in rows]
        changed[10]["selected"], changed[11]["selected"] = rows[11]["selected"], rows[10]["selected"]
        reject(changed, "cycle order")
        changed = [r.copy() for r in rows]
        for i in range(0, 200, 10):
            changed[i]["selected"] = rows[1]["selected"]
        reject(changed, "rotation")
        for i, field, value in ((1, "score_s", 0.), (19, "score_s", 10.), (0, "setup_s", 0.),
                                (0, "setup_s", .5), (10, "setup_s", .01)):
            changed = [r.copy() for r in rows]
            changed[i][field] = value
            reject(changed, "cycle scores" if field == "score_s" else "cycle setup")

    def test_cycle_initial_weights_and_startup_match_shuffle(self):
        self.enable_cycle()
        folder = self.folder / "seed_101/cycle"
        run = folder / "run.json"
        plan = folder / "plan.json"
        patch(run, weights_sha256="wrong")
        with self.assertRaisesRegex(ValueError, "unmatched inputs"):
            m.aggregate(self.root, ["pamap2"])
        patch(plan, fingerprint_s=1.)
        patch(run, weights_sha256=digest(self.folder / "weights.json"), plan_sha256=digest(plan))
        with self.assertRaisesRegex(ValueError, "unmatched plan"):
            m.aggregate(self.root, ["pamap2"])

    def test_cycle_local_network_times_are_required_when_ablation_exists(self):
        self.enable_cycle()
        local = []
        for seed in m.SEEDS:
            for policy in m.policies(self.root):
                folder = self.folder / f"seed_{seed}" / policy
                path = folder / "rounds.csv"
                rows = m.read(path)
                for row in rows:
                    net = float(row["round_s"]) - .375
                    row.update(device_network_s=net, coordinate_s=0., server_s=0., sync_s=0.)
                    local.append(dict(dataset="pamap2", seed=seed, policy=policy, round=row["round"],
                                      selected=row["selected"], stages_sha256="stages", world_hash=f"world-{seed}",
                                      device_network_s=net, local_network_s=net+.5))
                m.write(path, rows)
                patch(folder / "plan.json", stages_sha256="stages", rounds_sha256=digest(path))
                patch(folder / "run.json", plan_sha256=digest(folder / "plan.json"))
        path = self.root / "no_d2d.csv"
        m.write(path, local)
        result = m.aggregate(self.root, ["pamap2"])
        self.assertEqual(find(result["summary"], policy="cycle")["d2d_saved_s"], 100.)
        m.write(path, [r for r in local if r["policy"] != "cycle"])
        with self.assertRaises(ValueError):
            m.aggregate(self.root, ["pamap2"])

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

    def make_scenario(self):
        shared = dict(stages_sha256="stage-costs", groups_sha256="", server_s=.01,
                      aggregation_s=.02, sync_bytes={})
        seed = self.folder / "seed_101"
        other = self.root / "scenarios/pamap2/seed_1001"
        other.mkdir(parents=True)
        policies = {}
        for policy in m.policies(self.root):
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
        return other

    def test_cycle_scenario_has_same_policy_set_and_period_checks(self):
        self.enable_cycle()
        folder = self.make_scenario()
        path = folder / "world.json"
        meta = json.loads(path.read_text())
        with mock_patch.object(m, "EXTRA_SEEDS", [1001]):
            data = m.aggregate(self.root, ["pamap2"])
            self.assertEqual((len(data["runs"]), len(data["scenario_runs"])), (15, 5))
            self.assertEqual(find(data["scenario_summary"], policy="cycle")["warm_saved_pct"], 50.)
            patch(path, policies={k: meta["policies"][k] for k in m.POLICIES})
            with self.assertRaises(ValueError):
                m.aggregate(self.root, ["pamap2"])
            csv = folder / "cycle.csv"
            rows = m.read(csv)
            rows[10]["setup_s"] = .1
            m.write(csv, rows)
            meta["policies"]["cycle"]["rounds_sha256"] = digest(csv)
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "cycle setup"):
                m.aggregate(self.root, ["pamap2"])

    def test_scenario_clocks_do_not_add_training_samples(self):
        other = self.make_scenario()
        with mock_patch.object(m, "EXTRA_SEEDS", [1001]):
            data = m.aggregate(self.root, ["pamap2"])
            self.assertEqual(len(data["runs"]), 12)
            self.assertEqual(len(data["scenario_runs"]), 4)
            row = find(data["scenario_summary"], policy="dynamic")
            self.assertEqual((row["fastest"], row["warm_saved_pct"], row["completed_at_5"]), (1, 62.5, 13))
            patch(other / "world.json", init_s=1)
            with self.assertRaises(ValueError):
                m.aggregate(self.root, ["pamap2"])
