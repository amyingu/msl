"""Individual seed reports using fresh network replay and measured test results."""
import argparse
from math import ceil
from time import process_time
from types import SimpleNamespace

from experiment.crema.timing import group_payloads
from experiment.submission.timing import RandomScheduler, FED
from experiment.weak_formal import fast_report
from experiment.weak_formal.extension import Extension
from experiment.submission.common import digest
from experiment.weak_formal.seed_study import ROOT, SEEDS, DATA, b, context, plan, retrain

DEST = b.OUT/'seed_study'


def initialize(d,s,m,info,stages,world, *, cost_root=ROOT, discovery_root=ROOT):
    info = info.copy()
    root,source,_ = plan.paths(d,0)
    p = plan.load(root/'calibration'/f'{d}.json')
    names = {r['client_id']:r['true_modality_name'] for r in b.read_csv(source/d/'formal_modality.csv')}
    counts = {c['client_id']:len(c['sample_indices']) for c in plan.load(source/d/'partition.json')['clients']}
    clients = {k:p['clients'][g] for k,g in names.items()}
    pre = {k:5*counts[k]/64*v['pretrain']['cycles']/world.frequency_hz[k] for k,v in clients.items()}
    groups = info['groups']
    members = {g:sorted(k for k in groups if groups[k]==g) for g in set(groups.values())}
    n = len(members)
    if m in FED or m=='random':
        init = plan.startup(m,world,stages,clients,p,members,counts)
        start = init['init_s']
        if m in FED:
            start = init['init_network_s']+max(pre[v[0]] for v in members.values())
    elif m in ('stat_cluster','update_cluster'):
        data = plan.load(cost_root/'cost'/d/'0'/str(s)/(m+'.json'))
        groups = data['groups']
        payload = group_payloads(SimpleNamespace(source=source,dataset=d),groups)
        info['sync_bytes'] = payload['sync']
        refs = [min(k for k in groups if groups[k]==g) for g in set(groups.values())]
        uploads = {k:clients[k]['encoder_bytes'] for k in refs}
        features = dict.fromkeys(groups,4*data['dim']+ceil(plan.DATASETS[d]['num_classes']/8))
        network = sum(max(plan.flow(world,1,v,link).values(),default=0) for v,link in
                      [(features,'uplink'),(uploads,'uplink'),(payload['downloads'],'downlink')])
        start = network+data['server']+max(v/world.frequency_hz[k] for k,v in data['cycles'].items())
        if m=='stat_cluster':
            start += max(pre[k] for k in pre if k not in payload['downloads'])
            start += max(plan.flow(world,1,dict.fromkeys(groups,1),'downlink').values())
        else:
            start += max(pre.values())
    else:
        info.update(plan.startup('msl',world,stages,clients,p,members,counts))
        start,_ = fast_report.startup(d,0,s,info,world,5,root=discovery_root)
    return start,info,groups,p,names,n


def replay(d,s,m,info,stages,world):
    start,info,groups,p,names,n = initialize(d,s,m,info,stages,world)
    local = ROOT/d/'0'/m/str(s)
    batch = dict.fromkeys(names,64)
    sched = RandomScheduler(sorted(names),n,s)
    if m in FED:
        audit = plan.load(local/'audit.json')
        if m=='cool_inspired':
            assert audit['world_sha256']==world.digest()
        ctx = SimpleNamespace(method=m,profile=p,names=names,world=world)
    if m=='cycle':
        schedule = b.read_csv(local/'schedule.csv')
        events = b.read_csv(local/'events.csv')
        plan.verify_rounds(schedule,groups)
    if m not in FED and m!='random':
        sched = plan.FixedBudgetGroupRoundRobinScheduler(groups,n,s)
    elapsed = 0.
    trace = []
    for i in range(1,201):
        search = sync = coord = 0.
        if m=='cycle':
            r,e = schedule[i-1],events[i-1]
            assert r['selected']==e['selected'] and int(e['steps'])==(5 if i<=20 else 1)
            ids = r['selected'].split()
            select = float(r['select_s'])+float(e['select_s'])
            search,coord,work = (float(r[k]) for k in ('search_s','coordinate_s','device_network_s'))
            server = p['server']['mu_splitfed' if i<=20 else 'isodata']['seconds']
            sync = plan.synchronization(info,world,i)[0]
        else:
            t = process_time()
            ids = sched.sample_round()
            select = process_time()-t
            if m in FED:
                event = audit['rounds'][i-1]
                if m=='cool_inspired':
                    ids = event['selected']
                    select = p['selection']['seconds']
                assert ids==event['selected'] and event['round']==i
                work,server,*_ = Extension.federated(ctx,i,ids,event['fusion_updates'])
            else:
                pairs = []
                if m=='csfl_g':
                    t = process_time()
                    pairs = plan.choose(m,ids,stages,batch,world,i)
                    search = process_time()-t
                work,_ = plan.costs(ids,pairs,stages,batch,world,i)
                coord = max(plan.flow(world,i,dict.fromkeys(ids,512),'downlink').values())
                server = p['server'][m if m in ('mu_splitfed','random') else 'isodata']['seconds']
                if m!='random':
                    sync = plan.synchronization(info,world,i)[0]
        assert len(set(ids))==len(ids)==n
        elapsed += select+search+coord+work+server+sync
        trace.append(dict(round=i,selected=' '.join(ids),select_s=select,search_s=search,
                          coordination_s=coord,work_s=work,server_s=server,sync_s=sync,training_s=elapsed))
    b.write_csv(local/'timing.csv',trace)
    return start,[0.]+[r['training_s'] for r in trace]


def collect(s):
    rows,metadata = [],[]
    for d in DATA:
        info,stages,world = context(d,s)
        for m in b.METHODS:
            folder = ROOT/d/'0'/m/str(s)
            stamp = plan.load(folder/'complete.json')
            assert stamp['device']=='cuda' and stamp['sha256']==digest(folder/'curve.csv')
            curve = retrain.validate_formal_csv(folder/'curve.csv',200,1)
            initial,times = replay(d,s,m,info,stages,world)
            metadata.append(dict(dataset=d,method=m,seed=s,device='cuda',world=world.digest(),
                                 sha256=stamp['sha256'],startup_s=initial))
            for t,r in zip(times,curve,strict=True):
                rows.append(dict(dataset=d,method=m,seed=s,round=r['round'],training_s=t,
                                 end_to_end_s=initial+t,accuracy=100*float(r['accuracy']),
                                 macro_f1=r['macro_f1'],weighted_f1=r['weighted_f1']))
    b.write_csv(DEST/str(s)/'sources.csv',metadata)
    b.write_csv(DEST/str(s)/'checkpoints.csv',rows)


def full_plot(root,series,clock,s):
    fig,axes = b.plt.subplots(3,2,figsize=(13,11))
    for d,ax in zip(b.NAMES,axes.flat,strict=True):
        for m in b.METHODS:
            x,y = zip(*series[d,m])
            ax.plot(x,y,markevery=[-1],**b.style(m))
        ax.set(title=f'{b.NAMES[d]} | seed {s} | 200 rounds',ylim=(0,100),
               xlabel=f'Simulated time (s), {clock}',ylabel='Test accuracy (%)')
        ax.grid(alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(root/'full200.pdf')
    b.plt.close(fig)


def tables(root,stats,targets,s):
    lines = [f'# Seed {s}', '']
    for clock in ('training','end-to-end'):
        lines.extend([f'## {clock}', '',
                      'Accuracy (%) at the shared deadline in simulated seconds. NA indicates unfinished initialization.', '',
                      '|Dataset|Seconds|'+'|'.join(b.LABELS[m] for m in b.METHODS)+'|',
                      '|---|'+'---:|'*(1+len(b.METHODS))])
        for d in b.NAMES:
            group = [r for r in stats if r['clock']==clock and r['dataset']==d]
            best = max(r['accuracy'] for r in group if r['initialized'])
            row = [b.NAMES[d],f"{group[0]['budget_s']:.2f}"]
            for r in group:
                a = r['accuracy']
                row.append('NA' if a is None else f'**{a:.2f}**' if a==best else f'{a:.2f}')
            lines.append('|'+'|'.join(row)+'|')
        lines.extend(['',f'[Curves]({clock}/budget_lines.pdf) · [Zoom]({clock}/budget_lines_zoom.pdf) · [Full trajectories]({clock}/full200.pdf)','',
                      'First observed time (s) over all 200 rounds. A dash indicates an unreached target.', '',
                      '|Dataset|Target|'+'|'.join(b.LABELS[m] for m in b.METHODS)+'|',
                      '|---|'+'---:|'*(1+len(b.METHODS))])
        for d in b.NAMES:
            for goal in b.DEFAULTS[d]:
                row = [b.NAMES[d],f'{goal}%']
                group = [r for r in targets if r['clock']==clock and r['dataset']==d and r['target']==goal]
                row.extend('—' if r['first_s'] is None else f"{r['first_s']:.2f}" for r in group)
                lines.append('|'+'|'.join(row)+'|')
        lines.append('')
    (root/'README.md').write_text('\n'.join(lines),encoding='utf-8')


ARCHIVED = (101,202,303)


def extract_archive(s):
    """Keep the original instrumented timestamps, including CPU overhead."""
    src = b.OUT/'dense_clocks'
    rows,starts = [],{}
    for r in b.read_csv(src/'checkpoints.csv'):
        if int(r['seed'])!=s:
            continue
        assert r.pop('fold')=='0'
        key = r['dataset'],r['method']
        end = float(r.pop('seconds'))
        if int(r['round'])==0:
            assert key not in starts
            starts[key] = end
        rows.append(dict(**r,training_s=end-starts[key],end_to_end_s=end))
    sources = [dict(**r,startup_s=starts[r['dataset'],r['method']])
               for r in b.read_csv(src/'sources.csv') if int(r['seed'])==s]
    assert len(starts)==len(sources)==48 and len(rows)==48*201
    b.write_csv(DEST/str(s)/'sources.csv',sources)
    b.write_csv(DEST/str(s)/'checkpoints.csv',rows)


def report(s):
    from collections import defaultdict
    root = DEST/str(s)
    raw = defaultdict(list)
    for r in b.read_csv(root/'checkpoints.csv'):
        assert int(r['seed'])==s
        raw[r['dataset'],r['method']].append(r)
    assert len(raw)==48
    stats,targets = [],[]
    for clock,field in [('training','training_s'),('end-to-end','end_to_end_s')]:
        series = {}
        for d in b.NAMES:
            for m in b.METHODS:
                p = raw[d,m]
                assert [int(r['round']) for r in p]==list(range(201))
                series[d,m] = [(float(r[field]),float(r['accuracy'])) for r in p]
                assert all(u[0]<v[0] for u,v in zip(series[d,m],series[d,m][1:]))
        limits = {d:min(series[d,m][-1][0] for m in b.METHODS) for d in b.NAMES}
        for (d,m),p in series.items():
            i = max((j for j,(t,_) in enumerate(p) if t<=limits[d]),default=None)
            stats.append(dict(seed=s,dataset=d,method=b.LABELS[m],clock=clock,budget_s=limits[d],
                              initialized=int(i is not None),last_round=i,last_s=p[i][0] if i is not None else None,
                              accuracy=p[i][1] if i is not None else None,final200=p[-1][1],
                              finish_s=p[-1][0],start_s=p[0][0]))
            for goal in b.DEFAULTS[d]:
                j = next((j for j,(_,a) in enumerate(p) if a>=goal),None)
                targets.append(dict(seed=s,dataset=d,method=b.LABELS[m],clock=clock,target=goal,
                                    hit_round=j,first_s=p[j][0] if j is not None else None,
                                    within_budget=int(j is not None and i is not None and j<=i)))
        (root/clock).mkdir(exist_ok=True)
        full_plot(root/clock,series,clock,s)
        b.plot(root/clock,series,limits,clock,seed=s)
    tables(root,stats,targets,s)
    b.write_csv(root/'summary.csv',stats)
    b.write_csv(root/'targets.csv',targets)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--collect',action='store_true')
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS+ARCHIVED,default=SEEDS)
    args = parser.parse_args()
    for seed in args.seeds:
        if seed in ARCHIVED:
            extract_archive(seed)
        elif args.collect:
            collect(seed)
        report(seed)
