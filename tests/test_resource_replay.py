from unittest import TestCase

from experiment.weak_formal.resources import restrict
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world
from experiment.submission.timing import flow


class ResourceReplayTests(TestCase):
    def setUp(self):
        self.world = assign_physical_world(['a','b'],101,load_config(),dataset='cremad')

    def test_control_and_isolation(self):
        w = self.world
        before = w.digest()
        self.assertEqual(restrict(w,1,1).digest(), before)
        limited = restrict(w,.2,.2)
        self.assertEqual(w.digest(), before)
        self.assertEqual(w.positions_m, limited.positions_m)
        self.assertEqual(w.uplink_fading_power, limited.uplink_fading_power)
        self.assertEqual(limited.config['d2d']['bandwidth_hz'],.2*w.config['d2d']['bandwidth_hz'])
        for c,f in w.frequency_hz.items():
            self.assertEqual(limited.frequency_hz[c],.2*f)

    def test_bandwidth_is_not_a_time_multiplier(self):
        w = self.world
        for direction in ['uplink','downlink']:
            def transfer(world):
                return flow(world,1,{'a':4096},direction)['a']
            t = transfer(w)
            self.assertEqual(transfer(restrict(w,.2,1)),t)
            limited = transfer(restrict(w,1,.2))
            self.assertGreater(limited,t)
            self.assertLess(limited,5*t)
