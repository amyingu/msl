import unittest
from experiment.weak_formal.time_accuracy import crossing, common_grid, curves


class TimeAccuracyTest(unittest.TestCase):
    def test_inclusive_and_consecutive(self):
        pts=[(1,70),(2,65),(4,71),(9,72)]
        self.assertEqual(crossing(pts,70),1)
        self.assertEqual(crossing(pts,70,2),9)
        self.assertIsNone(crossing(pts,75))

    def test_wait_for_startup_and_hold_last(self):
        self.assertEqual(list(common_grid([[(2,5),(4,25)],[(3,15),(5,35)]])),
                         [(3,10),(4,20),(5,30)])

    def test_all_archived_scenarios(self):
        self.assertEqual(len(curves()),240)
