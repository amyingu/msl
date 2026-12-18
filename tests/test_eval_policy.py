"""Small counterexamples for the paper's time and traffic accounting."""
from itertools import product
from unittest import TestCase
from unittest.mock import patch

from experiment.eval_sensor import crossings, indexed_curve
from experiment.eval_native import summarize


class EvaluationPolicyTest(TestCase):
    def test_first_hit_is_not_sustained(self):
        trace = [dict(accuracy=a, step=i) for i,a in enumerate((.8, .79, .81, .8))]
        self.assertEqual(crossings(trace,.8)["step"],0)
        self.assertEqual(crossings(trace,.8,True)["step"],2)
        self.assertIsNone(crossings(trace,.85))
        self.assertIsNone(crossings(trace,.81,True))

    def test_incomplete_and_nonmonotone_trajectories_are_rejected(self):
        curve = [dict(round=i,cumulative_s=100+i,payload_MB=i+1) for i in range(0,201,10)]
        self.assertEqual(indexed_curve(curve),curve)
        with self.assertRaises(ValueError):
            indexed_curve(curve[:-1])
        for k in ("cumulative_s","payload_MB"):
            with self.assertRaises(ValueError):
                indexed_curve(curve[:5]+[{**curve[5],k:curve[4][k]}]+curve[6:])

    def test_native_caps_use_latest_feasible_point_in_each_pair(self):
        # The highest accuracy is at round zero. A budget must still pick the
        # last affordable checkpoint, even when that checkpoint is worse.
        points = []
        for seed,method,i in product((101,202),("fedavg_lf","random"),range(3)):
            sizes = (0,10,20 if seed==101 else 40) if method=="fedavg_lf" else (0,10,21)
            score = (.6,.4,.5)[i] if seed==101 else (.59,.4,.5)[i]
            points.append(dict(fold=1,seed=seed,method=method,variant="native",round=100*i,
                               accuracy=score,cumulative_s=10*i,cumulative_bytes=sizes[i],
                               cumulative_pairs=0))
        with patch("experiment.eval_native.METHODS",{"random":"RandomSL"}), \
                patch("experiment.eval_native.FOLDS",(1,)), patch("experiment.eval_native.SEEDS",(101,202)):
            data, summary, tex = summarize(points)
        self.assertEqual([r["budget100_round"] for r in data],[100,200])
        self.assertEqual([r["budget50_round"] for r in data],[100,100])
        self.assertEqual(summary[0]["a100_pct"],45.)
        self.assertIsNone(summary[0]["t60_h"])
        self.assertIn("(1/2)",tex)
