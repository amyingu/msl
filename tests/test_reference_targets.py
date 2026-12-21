from unittest import TestCase

from experiment.alignment.reference_targets import hit, summarize


class ReferenceTargetTest(TestCase):
    def test_exact_threshold_reset_and_no_hit(self):
        points = [dict(round=t*10, accuracy_pct=x) for t,x in enumerate((6,80,79,81,80))]
        self.assertEqual(hit(points,80,1)["round"],10)
        self.assertEqual(hit(points,80,2)["round"],40)
        self.assertIsNone(hit(points,82,1))

    def test_unmatched_outcomes_and_ratio_of_means(self):
        def row(a,b):
            return {arm+"_"+k:v for arm,v in (("first",a),("fedavg",b))
                    for k in ("round","seconds","mib")}
        out = summarize([row(20,10),row(80,70),row(None,40),row(None,None)])
        self.assertEqual([out[k] for k in ("n","paired","first_hits","fedavg_hits")],[4,2,2,3])
        self.assertAlmostEqual(out["seconds_savings_pct"],20)
        self.assertEqual(out["joint_wins"],2)
        empty = summarize([row(30,None),row(None,40)])
        self.assertEqual(empty["paired"],0)
        self.assertIsNone(empty["first_seconds"])
        self.assertIsNone(empty["mib_savings_pct"])
