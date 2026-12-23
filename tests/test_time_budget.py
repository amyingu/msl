from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from experiment.weak_formal.budget import Tracker, deadlines, grid, stop_round, targets


class TimeBudgetTest(unittest.TestCase):
    def test_last_complete_cycle(self):
        t = [2,4,8]
        self.assertEqual([stop_round(t,x) for x in (2,3.99,4,7,8)], [0,0,10,10,20])
        for x in (1,9,float('nan')):
            with self.assertRaises(ValueError):
                stop_round(t,x)

    def test_equal_grid_holds_published_values_only(self):
        series = {'a':[(2,5),(4,8),(6,1)],'b':[(3,7),(5,9),(7,8)]}
        self.assertEqual(list(grid(series,5.5)),[
            (3,{'a':5,'b':7}),(4,{'a':8,'b':7}),
            (5,{'a':8,'b':9}),(5.5,{'a':8,'b':9})])

    def test_auto_no_extrapolation(self):
        archive = {('dsads','x'):[(1,0),(7,0)],('dsads','y'):[(2,0),(9,0)]}
        self.assertEqual(deadlines('auto',archive),{'dsads':7})
        self.assertEqual(deadlines('dsads=6.5',archive),{'dsads':6.5})
        self.assertEqual(deadlines('1000',archive),{'dsads':1000})
        with self.assertRaisesRegex(ValueError,'replay ends'):
            deadlines('7.1',archive,replay=True)
        for spec in ('2','nan','inf','unknown=5'):
            with self.assertRaises(ValueError):
                deadlines(spec,archive)

    def test_first_hit_and_misses(self):
        levels = targets(['dsads=90,70,80,75,80'])['dsads']
        tracker = Tracker(('dsads','cycle','0','101'),[1,3,8,12],levels)
        for i,a in enumerate([.7,.8,.6,.81]):
            tracker(dict(round=10*i,accuracy=a))
        with TemporaryDirectory() as out:
            records = tracker.save(Path(out))
        self.assertEqual([r['first_s'] for r in records],[1,3,3,None])
        self.assertEqual([r['reached'] for r in records],[1,1,1,0])
        for arg in ('dsads=-2','dsads=101','dsads=nan'):
            with self.assertRaises(ValueError):
                targets([arg])

    def test_extension_fading_and_budget_boundary(self):
        from types import SimpleNamespace
        from experiment.weak_formal.extension import Extension
        from msl.d2d.physics import load_config
        from msl.d2d.wireless import assign_physical_world
        ids = ['a','b']
        config = load_config()
        clock = Extension.__new__(Extension)
        clock.world = assign_physical_world(ids,101,dict(config,rounds=200),'dsads')
        clock.method = 'cycle'
        clock.elapsed = 100.
        clock.tracker = SimpleNamespace(times=[100.])
        clock.limit = 112.
        clock.overhead = 0.
        clock.trace = []
        clock.split = lambda i, clients: (0.8,0.2,0,0,0)
        for i in range(201,213):
            self.assertTrue(clock(i,ids))
        self.assertFalse(clock(213,ids))
        self.assertEqual(clock.tracker.times,[100.,110.])
        self.assertEqual(clock.elapsed,112.)
        self.assertEqual(clock.trace[-1]['within_budget'],0)
        ref = assign_physical_world(ids,101,dict(config,rounds=213),'dsads')
        self.assertEqual(clock.world.uplink_fading_power,ref.uplink_fading_power)
        self.assertEqual(clock.world.downlink_fading_power,ref.downlink_fading_power)

    def test_no_cosine_restart(self):
        from experiment.weak_formal.update_train import Policy
        policy = Policy('decay',6)
        for i in range(1,601):
            policy.select(i)
            policy.observe(i,['a'],1.,['a'])
            if i>=200:
                self.assertAlmostEqual(policy.server_scale,.1)
                self.assertEqual(policy.count,1)
