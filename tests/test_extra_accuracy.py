import unittest

from experiment.weak_formal.extra_report import average


class TimeAccuracyTest(unittest.TestCase):
    def test_clipped_checkpoint_intervals(self):
        p = [(0, 30), (2, 90), (4, 60), (8, 10)]
        self.assertEqual(average(p, 1, 6), (30+180+120)/5)
        self.assertEqual(average(p, 2, 4), 90)
        self.assertEqual(average(p, 4, 8), 60)
