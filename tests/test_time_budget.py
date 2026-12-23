from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from experiment.weak_formal.budget import Tracker, deadlines, grid, stop_round, targets


class TimeBudgetTest(unittest.TestCase):
    def test_plot_starts_when_each_method_has_all_seeds(self):
        from experiment.weak_formal.budget import method_curve
        series = {('d','a',1):[(2,5),(4,9)], ('d','a',2):[(3,7)],
                  ('d','b',1):[(5,1)]}
        self.assertEqual(method_curve(series,'d','a',6),[(3,6),(4,8),(6,8)])
        self.assertEqual(method_curve(series,'d','b',6),[(5,1),(6,1)])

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

    def test_fine_clock_stops_at_evaluation(self):
        times = list(range(1,202))
        self.assertEqual(stop_round(times,18.7,1),17)
        self.assertEqual(stop_round(times,18.7,3),15)
        t = Tracker(('dsads','cycle','0','101'),times,[75],3)
        for i in range(0,201,3):
            t.record(i,76 if i==9 else 60)
        t.record(200,72)
        self.assertEqual(t.hits[75],(9,10,76))
        self.assertEqual(t.rows[-1]['seconds'],201)

    def test_dense_extension_resume(self):
        from experiment.weak_formal.retrain import train
        from experiment.weak_formal.update_train import digest,export_json,write_csv
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/'pamap2/0/random/101'
            rows = [dict(round=i,accuracy=.5,macro_f1=.5,weighted_f1=.5)
                    for i in range(0,207,3)]
            trace = [dict(round=i,cumulative_s=i,within_budget=int(i<=206)) for i in range(201,208)]
            write_csv(dest/'curve.csv',rows)
            write_csv(dest/'extension.csv',trace)
            export_json(dest/'complete.json',dict(device='cpu',sha256=digest(dest/'curve.csv'),
                        extend_to=206,trace_sha=digest(dest/'extension.csv')))
            key = ('pamap2','random','0','101')
            t = Tracker(key,list(range(201)),[60],3)
            train(key,Path(tmp),'cpu',200,{}, {},t,extend_to=206)
            self.assertEqual(t.rows[-1]['round'],204)
            self.assertEqual(t.rows[-1]['seconds'],204)

    def test_final_checkpoint_is_opt_in(self):
        from msl.evaluation.csv import expected_rounds
        with self.assertRaises(ValueError):
            expected_rounds(10,3)
        self.assertEqual(expected_rounds(10,3,include_final=True),[0,3,6,9,10])
        self.assertEqual(expected_rounds(10,5,include_final=True),[0,5,10])

    def test_dense_probes_do_not_change_updates_or_sync(self):
        import torch
        from unittest.mock import patch
        from tests.test_encoder_ablation import _fixture
        from msl.split_learning import runner
        from msl.evaluation.csv import validate_formal_csv

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture(root/'uci_har')
            for n in (10,1,3,7,20):
                with self.subTest(n=n), patch.object(runner,'aggregate_predicted_clusters',
                        wraps=runner.aggregate_predicted_clusters) as sync:
                    path = runner.train_formal('uci_har','isodata',101,root,root/str(n),'cpu',
                        rounds=20,eval_every=n,sync_every=10,include_final=True)
                    points = validate_formal_csv(path,20,n,include_final=True)
                    self.assertEqual(sync.call_count,2)
                    if n==10:
                        state = torch.get_rng_state()
                        control = {p['round']:p for p in points}
                    else:
                        self.assertTrue(torch.equal(state,torch.get_rng_state()))
                        for p in points:
                            if p['round'] in control:
                                self.assertEqual(p,control[p['round']])

            path = runner.train_formal('uci_har','isodata',101,root,root/'aggregate','cpu',
                    rounds=20,eval_every=1,sync_every=10,include_final=True,aggregate_eval=True)
            self.assertTrue(torch.equal(state,torch.get_rng_state()))
            for p in validate_formal_csv(path,20,1,include_final=True):
                if p['round'] in control:
                    self.assertEqual(p,control[p['round']])

    def test_corrected_clocks(self):
        from experiment.weak_formal.clocks import rebase, frozen_costs
        from experiment.weak_formal.budget import archived, NAMES, DATA
        for raw in (archived(NAMES,False),archived(DATA,True)):
            e,_ = rebase(raw,'end-to-end')
            t,_ = rebase(raw,'training')
            self.assertEqual(rebase(raw,'legacy')[0],raw)
            for k,curve in raw.items():
                d,m,f,s = k
                full,refs = frozen_costs()[d,f,s]
                saved = full-refs if m in ('fedavg_lf','cool_inspired') else 0
                self.assertAlmostEqual(e[k][0][0],curve[0][0]-saved)
                self.assertEqual(t[k][0][0],0)
                for (old,a),(te,b),(tt,c) in zip(curve,e[k],t[k],strict=True):
                    self.assertEqual((a,a),(b,c))
                    self.assertAlmostEqual(te,old-saved)
                    self.assertAlmostEqual(tt,old-curve[0][0])
