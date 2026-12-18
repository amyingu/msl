"""From the repository root, run with Python 3.11 and the local experiment outputs."""
import csv, hashlib, json, sys
if not __debug__:
    raise RuntimeError("Enable Python assertions to run the audit.")
from statistics import mean, stdev
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from msl.split_learning.scheduling import RandomScheduler, FixedBudgetGroupRoundRobinScheduler
from msl.evaluation.csv import validate_formal_csv

out = Path('paper/evidence')
out.mkdir(parents=True, exist_ok=True)
inputs = set()
base, opt, emo = [Path('outputs') / i for i in ('submission-v1','optimized-v1','iemocap-v1')]
names = dict(uci_har='UCI-HAR', mhealth='MHEALTH', pamap2='PAMAP2', iemocap='IEMOCAP (S5)')
methods = dict(random='RandomSL', fedavg_lf='FedAvg-LF', cool_inspired='COOL-inspired',
               mu_splitfed='MU-SplitFed', isodata='MSL-Base / CSFL-G', msl_robust='MSL-R')
seeds = (101,202,303)
def read(p):
    inputs.add(p)
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def save(name, rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

for src in [base,opt,Path('outputs/iemocap-adaptive-v1')]:
    manifest = src / ('protocol.json' if 'adaptive' in src.name else 'inputs.json')
    inputs.add(manifest)
    items=json.loads(manifest.read_text())
    items=items.get("hashes",items)
    for p,h in items.items():
        inputs.add(Path(p))
        assert digest(p)==h,p
    print(src,len(items),'input hashes OK')
for file,h in json.loads(Path('outputs/iemocap-loso-v1/cache_hashes.json').read_text()).items():
    inputs.add(emo/'feature_cache/processed/mfcc_mobilevit_xs_distilbert_v1'/file)
    assert digest(emo/'feature_cache/processed/mfcc_mobilevit_xs_distilbert_v1'/file)==h
assert json.loads((emo/'audit.json').read_text())['manifest']['splits']['test']['sessions']==[5]
paired = {(r['dataset'],r['method'],int(r['seed'])):r for r in read(opt/'paired.csv')}
fixed = {(r['method'],int(r['seed'])):r for r in read(emo/'tables/paired.csv')}
raw, summary, coverage, offloads, curves = [], [], [], [], {}
for d in names:
    iem=d=='iemocap'
    prep=(emo if iem else opt/'robust_check')/'preparation'/d
    truth={r['client_id']:r['true_modality_id'] for r in read(prep/'formal_modality.csv')}
    group={r['client_id']:int(r['pred_cluster']) for r in read(prep/'discovery/assignments.csv') if r['method']=='robust'}
    k=len(set(group.values()))
    assert k==len(set(truth.values())) and set(truth)==set(group)
    for m in methods:
        for s in seeds:
            folder=emo if iem else opt if m=='msl_robust' else base
            path=folder/f'training/M1/{d}/{m}/seed_{s}.csv'
            inputs.add(path)
            run=validate_formal_csv(path)
            assert [int(e['round']) for e in run]==list(range(0,201,10))
            curves[d,m,s]=run
            ref=fixed[m,s] if iem else paired[d,m,s]
            vals={key:100*float(run[-1][key]) for key in ('accuracy','macro_f1','weighted_f1')}
            for key,value in vals.items():
                assert abs(value-(100 if iem else 1)*float(ref[key])) < 1e-8
                if not iem and m=='isodata':
                    assert all(abs(value-float(paired[d,t,s][key]))<1e-8 for t in ('msl','csfl_g'))
            raw.append(dict(dataset=d,method=m,seed=s,**vals,source=str(path),sha256=digest(path)))
            if m not in ('msl_robust','random'):
                continue
            rng=RandomScheduler(sorted(truth),k,s) if m=='random' else FixedBudgetGroupRoundRobinScheduler(group,k,s)
            ids=[rng.sample_round() for _ in range(200)]
            if m=='msl_robust':
                inputs.add(path.with_suffix(".json"))
                audit=json.loads(path.with_suffix('.json').read_text())
                assert [r['selected'] for r in audit['rounds']]==ids
                assert sum(r['server_updates'] for r in audit['rounds'])==280
            full=sum(len({truth[i] for i in clients})==k for clients in ids)
            if not iem:
                rec=read(folder/f'timing/{d}/{s}/{m}.csv')
                assert [x['selected'].split() for x in rec]==ids
                assert sum(int(x['coverage']) for x in rec)==full
            coverage.append(dict(dataset=d,method=m,seed=s,rounds=200,full=full,coverage_pct=full/2,
                                 source='scheduler replay' if iem and m=='random' else 'replay checked against records'))
        rows=raw[-3:]
        record=dict(dataset=d,method=m)
        for key in vals:
            numbers=[e[key] for e in rows]
            record[key]=mean(numbers)
            record[key+'_sd']=stdev(numbers)
        summary.append(record)
    if iem:
        continue
    for s in seeds:
        sub=opt/f'timing/{d}/{s}'
        common=read(sub/'msl_robust.csv')
        ref=read(sub/'msl_robust_curve.csv')
        for policy in ['isodata','csfl_g','msl','msl_robust']:
            # All policies use the robust training and startup. Only the execution plan changes.
            path=(opt if policy=='msl_robust' else base)/f'timing/{d}/{s}/{policy}.csv'
            events=read(path)
            assert len(common)==len(events)==200
            assert paired[d,policy,s]['world_hash']==paired[d,'msl_robust',s]['world_hash']
            t=float(ref[0]['cumulative_s'])
            size=1e6*float(ref[0]['payload_MB'])
            d2d=0.
            hit=None
            for i,(c,e) in enumerate(zip(common,events),1):
                assert c['round']==e['round']==str(i) and c['selected']==e['selected']
                assert all(c[k]==e[k] for k in ('coordinate_s','sync_s','up_bytes','down_bytes'))
                t+=sum(float(c[k]) for k in ('select_s','coordinate_s','sync_s','server_s'))
                t+=float(e['search_s'])+float(e['device_network_s'])
                d2d+=float(e['d2d_bytes'])
                size+=sum(float(e[k]) for k in ('up_bytes','down_bytes','d2d_bytes'))
                if policy=='msl_robust':
                    assert abs(t-float(c['cumulative_s']))<1e-7 and abs(size-float(c['cumulative_bytes']))<1e-4
                if i%10==0 and hit is None and float(ref[i//10]['accuracy'])>=.80:
                    hit=t
            assert hit is not None and float(ref[0]['accuracy'])<.80
            if policy=='msl_robust':
                assert abs(hit-float(paired[d,policy,s]['hit80_s']))<1e-7
            offloads.append(dict(dataset=d,seed=s,training='msl_robust',policy={'isodata':'no_d2d','msl':'unpriced_d2d','msl_robust':'priced_d2d','csfl_g':'csfl_g'}[policy],
                                 hit80_s=hit,cold_s=t,d2d_MB=d2d/1e6,total_MB=size/1e6,source=str(path)))
save('runs.csv',raw)
save('fixed_curves.csv',[dict(dataset=d,method=m,seed=s,**r) for (d,m,s),v in curves.items() for r in v])
inputs.update([emo/'audit.json',Path('outputs/iemocap-loso-v1/cache_hashes.json')])
(out/'fixed_inputs.sha256').write_text(''.join(f'{digest(p)}  {p}\n' for p in sorted(inputs)))
save('classification.csv',summary)
save('coverage.csv',coverage)
save('matched_replay.csv',offloads)
print('Checked',len(raw),'training curves,',len(coverage),'coverage records,',len(offloads),'matched timing replays')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42,'font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#bdc9d1','axes.labelcolor':'#193245','text.color':'#193245',
                     'xtick.color':'#394958','ytick.color':'#394958'})
fig, axes=plt.subplots(2,2,figsize=(10,6.4),sharex=True,sharey=True)
fig.subplots_adjust(left=.071,right=.98,bottom=.132,top=.831,hspace=.33,wspace=.105)
styles=[('#777279','--','v'),('#2b66af','-','s'),('#bf5313','-.','^'),('#82559a',':','D'),
        ('#73522f','--','x'),('#007a69','-','o')]
for j,(d,label) in enumerate(names.items()):
    ax=axes.ravel()[j]
    ax.set_title('('+chr(97+j)+')   '+label,loc='left',fontweight='bold',fontsize=11)
    for (m,title),(c,ls,marker) in zip(methods.items(),styles):
        values=[mean(float(curves[d,m,s][k]['accuracy'])*100 for s in seeds) for k in range(21)]
        ax.plot(range(0,201,10),values,color=c,ls=ls,marker=marker,markevery=4,markersize=3.8,
                linewidth=2.2 if m=='msl_robust' else 1.55,label=title)
    ax.grid(color='#e5ebef',linewidth=.7)
    ax.set(xlim=(-2,202),ylim=(0,102),xticks=range(0,201,40),yticks=range(0,101,20))
    if j%2==0: ax.set_ylabel('Accuracy (%)')
    if j>=2: ax.set_xlabel('Communication round')
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,frameon=False,loc='upper center',
           bbox_to_anchor=(.5,.995),columnspacing=3.6,handlelength=3.2)
fig.text(.5,.022,'Three-seed means at 10-round intervals. IEMOCAP uses Session 5 only. MSL-Base and CSFL-G share a training curve.',
         ha='center',fontsize=9,color='#425a6d')
fig.savefig('paper/generated/convergence.pdf',metadata={'CreationDate':None})
plt.close(fig)
