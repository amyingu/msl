"""Online continuation of the paper's simulated clock beyond its archived trace."""
from collections import Counter
from math import isfinite
from statistics import mean
from types import SimpleNamespace

from experiment.crema.timing import group_payloads
from experiment.order import plan
from experiment.weak_formal.extra import assignment
from experiment.weak_formal.update_train import CYCLE
from msl.d2d.wireless import round_fading
from msl.protocol import FEDERATED_METHODS


class Extension:
    """Charge each actual post-archive selection; publish only completed cycles."""

    def __init__(self, key, tracker, limit, clusters):
        ds, self.method, f, s = key
        root, source, _ = plan.paths(ds, int(f))
        self.info, self.stages, self.world, _ = plan.inputs(
            ds, int(f), int(s), assignments_file=assignment(ds))
        self.profile = plan.load(root/'calibration'/f'{ds}.json')
        self.names = {r['client_id']:r['true_modality_name']
                      for r in plan.read_csv(source/ds/'formal_modality.csv')}
        self.batch = dict.fromkeys(self.stages, 64)
        self.tracker = tracker
        self.limit = limit
        self.elapsed = tracker.times[-1]
        self.trace = []
        if key in clusters:
            groups, _ = clusters[key]
            ctx = SimpleNamespace(source=source, dataset=ds)
            self.info['sync_bytes'] = group_payloads(ctx, groups)['sync']
            path = CYCLE.parent/'weak-cluster'/'timing'/ds/f/s/(self.method+'.csv')
        elif self.method=='cycle':
            path = CYCLE/ds/f'fold_{f}'/f'seed_{s}'/'cycle/rounds.csv'
        else:
            path = root/'timing'/ds/s/(self.method+'.csv')
        # Calibrate CPU overhead from steady-state rounds. Exclude initial planning.
        samples = plan.read_csv(path)[20:]
        self.overhead = mean(float(r['select_s'])+float(r.get('search_s',0)) for r in samples)

    def federated(self,i,ids,fusion):
        cool = self.method=='cool_inspired'
        p = self.profile
        models = {c:p['clients'][self.names[c]] for c in ids}
        sizes = {c:v['encoder_bytes']+v['head_bytes'] for c,v in models.items()}
        downloads = plan.flow(self.world,i,sizes,'downlink')
        ready = {c:downloads[c]+(v['local']['cycles']+(v['observe']['cycles'] if cool else 0))
                 /self.world.frequency_hz[c] for c,v in models.items()}
        classes = plan.DATASETS[self.world.dataset]['num_classes']
        extra = 64*(128*4+8)+4*(classes+1) if cool else 0
        uploads = {c:size+extra for c,size in sizes.items()}
        work = max(plan.flow(self.world,i,uploads,'uplink',ready).values())
        counts = Counter(self.names[c] for c in ids)
        server = sum(p['clients'][name]['average'][str(n)]['seconds'] for name,n in counts.items())
        if fusion:
            server += p['fusion']['seconds']
        return work,server,0.,0.,0

    def split(self,i,ids):
        m = self.method
        rule = {'cycle':'msl','csfl_g':'csfl_g'}.get(m,'isodata')
        pairs = plan.choose(rule,ids,self.stages,self.batch,self.world,i)
        work,_ = plan.costs(ids,pairs,self.stages,self.batch,self.world,i)
        server = self.profile['server'][m if m in ('mu_splitfed','random') else 'isodata']['seconds']
        coord = max(plan.flow(self.world,i,dict.fromkeys(ids,512),'downlink').values())
        sync = 0. if m=='random' else plan.synchronization(self.info,self.world,i)[0]
        return work,server,coord,sync,len(pairs)

    def __call__(self,i,ids,fusion=False):
        world = self.world
        for direction in ('uplink','downlink'):
            power = getattr(world,direction+'_fading_power')
            power[i] = round_fading(world.dataset,world.seed,direction,i,world.frequency_hz)
        if self.method in FEDERATED_METHODS:
            parts = self.federated(i,ids,fusion)
        else:
            parts = self.split(i,ids)
        work,server,coord,sync,pairs = parts
        duration = work+server+coord+sync+self.overhead
        end = self.elapsed+duration
        if not isfinite(end) or end<=self.elapsed:
            raise ValueError('Invalid simulated time increment')
        accepted = end<=self.limit
        self.trace.append(dict(round=i,selected=' '.join(ids),device_network_s=work,
            server_s=server,coordinate_s=coord,sync_s=sync,overhead_s=self.overhead,
            pairs=pairs,round_s=duration,cumulative_s=end,within_budget=int(accepted)))
        if accepted:
            self.elapsed = end
            if i%getattr(self.tracker,'stride',10)==0:
                self.tracker.times.append(end)
        return accepted
