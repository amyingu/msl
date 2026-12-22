import unittest

from experiment.weak_formal.compare import timeline


class TimelineTest(unittest.TestCase):
    def test_startup_and_d2d_counted_once(self):
        trace = [dict(round=i,round_s=.5,cumulative_s=1+i*.5,up_bytes=4,down_bytes=7,
                      d2d_bytes=2,cumulative_bytes=5+13*i) for i in range(1,201)]
        times = timeline(trace,1,5)
        self.assertEqual(times[0],(1,5))
        self.assertEqual(times[-1],(101,2605))
        trace[15]["d2d_bytes"]=0
        with self.assertRaises(ValueError):
            timeline(trace,1,5)
