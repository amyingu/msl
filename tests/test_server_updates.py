import math
import unittest

from experiment.weak_formal.update_train import Policy


class ServerUpdateTest(unittest.TestCase):
    def counts(self,mode,losses):
        p=Policy(mode,10)
        result=[]
        for i,loss in enumerate(losses,1):
            result.append(p.select(i))
            p.observe(i,['a','b'],loss*math.log(10),['a','b'])
        return result

    def test_ten_round_warmup(self):
        self.assertEqual(self.counts('warm10',[1.]*200),[5]*10+[1]*190)

    def test_fixed_counts(self):
        self.assertEqual(self.counts('warm20',[0.]*200),[5]*20+[1]*180)
        self.assertEqual(self.counts('five',[0.]*200),[5]*200)

    def test_feedback_only_after_completed_cycle(self):
        values=[.1]*10+[.4]*10+[.6]*10+[.3]*10
        self.assertEqual(self.counts('adaptive',values),[5]*10+[1]*20+[5]*10)

    def test_unknown_schedule(self):
        with self.assertRaises(ValueError):
            Policy('other',10)

    def test_mismatched_update_rejected(self):
        p=Policy('five',10)
        p.select(1)
        with self.assertRaises(AssertionError):
            p.observe(1,['a','b'],1.,['a'])
