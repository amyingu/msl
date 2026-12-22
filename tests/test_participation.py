"""Tests for equal-work comparisons between full and balanced participation."""
from collections import Counter
from unittest import TestCase
from unittest.mock import patch

from experiment.alignment.warm_prepare import schedule
from experiment.alignment.warm_results import overhead


class ParticipationTest(TestCase):
    def test_half8_extends_existing_roster(self):
        ids = list(range(10))
        args = ids, "dsads", 2, 1, True
        rows = schedule(*args, rounds=8)
        self.assertEqual(rows[:4], schedule(*args))
        for i in range(0, 8, 2):
            self.assertEqual(sorted(rows[i]+rows[i+1]), ids)
        for t in (2, 4):
            full = schedule(ids, "dsads", 2, 1, False, rounds=t)
            self.assertEqual(Counter(sum(rows[:2*t], [])), Counter(sum(full, [])))

    @patch("experiment.alignment.warm_results.flow")
    def test_double_barriers_equal_bytes(self, flow):
        flow.side_effect = lambda world,i,sizes,direction,ready=None: {
            c: (ready or {}).get(c,0) for c in sizes}
        counts = {i:i+1 for i in range(10)}
        cpu = {i:3 for i in counts}

        def replay(n, half):
            rows = schedule(list(counts), "dsads", 1, 0, half, rounds=n)
            history = [dict(ids=row,examples=sum(counts[i] for i in row)) for row in rows]
            return overhead([dict(history=history,state_bytes=7,source=None)],
                            counts,cpu,None,1)

        for n in (2,4):
            full, half = replay(n,False), replay(n*2,True)
            self.assertEqual(full["extra_mib"], half["extra_mib"])
            self.assertEqual(full["joint_examples"], half["joint_examples"])
            self.assertEqual(full["extra_s"], 4*n-12)
            self.assertEqual(half["extra_s"], 8*n-12)
