from unittest import TestCase

from experiment.alignment.factor_results import differences


class FactorTest(TestCase):
    def test_single_changes_and_signs(self):
        levels = dict(A=0,B=1,C=2,D=4,E=3,F=5,G=6,H=7,P=1)
        rows = {a:dict(accuracy_pct=n,macro_f1_pct=n,seconds=100-n,mib=n)
                for a,n in levels.items()}
        comparisons = list(differences(rows))
        self.assertEqual(len({r["pair"] for r in comparisons}),13)
        for r in comparisons:
            bit = dict(alignment=1,schedule=2,initialization=4,same_batch=0)[r["factor"]]
            a,b = r["pair"]
            self.assertEqual(levels[a]^levels[b],bit)
            for k in ("accuracy_pp","f1_pp","saved_s","extra_mib"):
                self.assertEqual(r[k],bit)
