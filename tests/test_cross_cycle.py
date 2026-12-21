"""Feasibility, cost and participation invariants of the new cross-cycle schedules."""
from collections import Counter
from unittest import TestCase
from unittest.mock import patch

from experiment.alignment import rotation as rot
from experiment.alignment.plan import candidates
from experiment.alignment.rotation_results import POLICIES, summarize


class CrossCycleTest(TestCase):
    @staticmethod
    def panel(k=3):
        queues = [[f"{a}-{i}" for i in range(10)] for a in range(k)]
        groups = {cid: i for i, q in enumerate(queues) for cid in q}
        first = tuple(zip(*queues, strict=True))
        other = tuple((*row[:-1], first[i ^ 1][-1]) for i, row in enumerate(first))
        catalog = {cid: [] for cid in groups}
        for i, edge in enumerate(first + other):
            for c in edge:
                catalog[c].extend(f"{i}/{j}" for j in range(120))
        sizes = candidates(queues, catalog)
        return groups, catalog, first, other, sizes

    def test_two_choices_and_disjoint_complete_covers(self):
        for k in (2, 3):
            groups, _, first, other, sizes = self.panel(k)
            options = rot.covers(first, sizes)
            self.assertEqual(len(options), 32)
            for cover in options:
                self.assertEqual(Counter(c for edge in cover for c in edge), Counter(groups.keys()))
            self.assertEqual([c for c in options if set(c).isdisjoint(first)], [other])
            del sizes[first[0]]
            with self.assertRaisesRegex(ValueError, "two eligible"):
                rot.covers(first, sizes)

    def test_adaptive_optimizes_cycle_ratio_with_starvation_constraint(self):
        _, _, first, other, sizes = self.panel()
        options = rot.covers(first, sizes)
        costs = dict.fromkeys(first, 1.0) | dict.fromkeys(other, 1.1)
        visits = Counter(first + other)
        chosen = rot.adaptive_cover(options, sizes, costs, visits, [first, other])
        self.assertEqual(chosen, first)
        visits.update(first)
        self.assertEqual(rot.adaptive_cover(options, sizes, costs, visits, [other, first]), other)
        # A very expensive pool cannot be left out three cycles in a row.
        costs.update(dict.fromkeys(other, 1000.))
        self.assertEqual(rot.adaptive_cover(options, sizes, costs, visits, [first, first]), other)
        # A sum of per-edge ratios would prefer (0.1, 10) over (1, 1).
        costs.update({first[0]: .1, first[1]: 10., other[0]: 1., other[1]: 1.})
        best = rot.adaptive_cover(options, sizes, costs, Counter(), [first, other])
        self.assertEqual(best[:2], other[:2])
        self.assertEqual(best[2:], first[2:])

    def test_cycle_switching_keeps_execution_online_and_all_clients_active(self):
        groups, catalog, first, other, sizes = self.panel()
        nominal = dict.fromkeys(first, 1.) | dict.fromkeys(other, 20.)
        for p in rot.POLICIES:
            with (patch.object(rot, "rotation", return_value=(first, sizes, nominal if p != "rotate_shuffle" else {})),
                  patch.object(rot, "choose", return_value=[]) as choose,
                  patch.object(rot, "costs", return_value=(1., 0)),
                  patch.object(rot, "coordination", return_value=.001)):
                rows = list(rot.decisions(p, groups, 101, catalog, {}, None))
            self.assertEqual([call.args[-1] for call in choose.call_args_list], list(range(1, 201)))
            seq = rot.validate_schedule(rows, groups, catalog, p)
            self.assertEqual(seq[:20], first + other)
            self.assertTrue(all(r["select_s"] >= r["setup_s"] >= 0 and
                                (i % 10 == 0 or r["setup_s"] == 0) for i, r in enumerate(rows)))
            if p == "adaptive":
                self.assertNotEqual(seq, (first + other)*10)
                self.assertGreater(Counter(seq)[first[0]], Counter(seq)[other[0]])
            else:
                self.assertEqual(seq, (first + other)*10)
            rows[10]["visit"] += 1
            with self.assertRaisesRegex(ValueError, "visit"):
                rot.validate_schedule(rows, groups, catalog, p)

    def test_failure_on_repeated_first_cover(self):
        groups, catalog, first, _, sizes = self.panel()
        rows = [dict(round=i+1, selected=" ".join(edge), visit=i//10+1, common_ids=sizes[edge])
                for i, edge in enumerate(first*20)]
        for p in rot.POLICIES:
            with self.assertRaisesRegex(ValueError, "first two"):
                rot.validate_schedule(rows, groups, catalog, p)

    def test_comparison_needs_all_paired_runs(self):
        rows = [dict(dataset="d", fold=0, seed=seed, policy=p, accuracy_pct=81 if p=="adaptive" else 80,
                     seen_pct=87, reachable_pct=100, macro_f1_pct=77, warm_s=98 if p=="adaptive" else 100,
                     cold_s=200, budget_round=90, budget_accuracy_pct=70, d2d_saved_s=1, pairs=10)
                for p in POLICIES for seed in (101, 202, 303)]
        with patch("experiment.alignment.rotation_results.PANELS", {"d": 1}):
            _, paired = summarize(rows)
            delta = next(r for r in paired if r["policy"] == "adaptive" and r["reference"] == "rotate_cycle")
            self.assertEqual((delta["accuracy_pp"], delta["wins"]), (1, 3))
            self.assertAlmostEqual(delta["warm_saved_pct"], 2)
            with self.assertRaisesRegex(ValueError, "missing"):
                summarize(rows[:-1])
