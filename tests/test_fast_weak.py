import unittest

from experiment.weak_formal.fast_train import Feedback


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.base=tuple((str(i),str(10+i)) for i in range(10))
        self.cost=[dict(score_s=1.) for _ in self.base]

    def test_feedback_applies_after_complete_period(self):
        policy=Feedback(self.base*20,self.cost,True)
        for j,ids in enumerate(self.base,1):
            self.assertEqual(policy.select(j),ids)
            policy.observe(j,ids,j,[1.,1.])
        for j,ids in enumerate(reversed(self.base),11):
            self.assertEqual(policy.select(j),ids)
            policy.observe(j,ids,1.,[0.,0.])

    def test_same_schedule_and_cost_tiebreak(self):
        for active in (False,True):
            policy=Feedback(self.base*20,self.cost,active)
            for i,key in enumerate(self.base*20,1):
                self.assertEqual(policy.select(i),key)
                policy.observe(i,key,1.,[1.,1.])

    def test_reject_nonrepeating_plan(self):
        with self.assertRaises(AssertionError):
            Feedback(self.base*19+tuple(reversed(self.base)),self.cost,True)
