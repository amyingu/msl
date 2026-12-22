from unittest import TestCase

from experiment.alignment.speed_prepare import roster
from experiment.alignment.speed_results import waiting


class SpeedTest(TestCase):
    def test_speed_and_coverage(self):
        ids = list(range(10))
        cpu = {i:10-i for i in ids}
        rows = roster(ids,cpu)
        self.assertEqual(rows,[ids[5:],ids[:5]]*2)
        self.assertEqual(rows,roster(ids[::-1],cpu))
        records = {0:dict(history=[dict(ids=row) for row in rows])}
        self.assertEqual(waiting(records,cpu),40)

    def test_equal_times(self):
        ids = list(range(10))
        self.assertEqual(roster(ids[::-1],dict.fromkeys(ids,1)),[ids[:5],ids[5:]]*2)

    def test_mix_exchanges_boundary_once(self):
        ids = list(range(10))
        cpu = {i:10-i for i in ids}
        rows = roster(ids,cpu,mix=True)
        self.assertEqual(rows[:2],roster(ids,cpu)[:2])
        self.assertEqual(rows[2:],[[4,6,7,8,9],[0,1,2,3,5]])
        self.assertEqual(sorted(rows[2]+rows[3]),ids)
