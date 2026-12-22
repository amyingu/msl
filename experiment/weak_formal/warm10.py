"""Compare ten vs twenty warm-up rounds, keeping the original reports intact."""
import argparse
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path

from experiment.weak_formal import update_report, update_plot
from experiment.weak_formal.time_accuracy import DATA, TARGET, curves, crossing, OUT, read_csv, write_csv
from experiment.weak_formal.update_train import ROOT, CYCLE, paths, digest

MODES=('one','warm20','warm10')
LABELS=['Ref-5 (one step)','Warm-20','Warm-10','MU-SplitFed']


def compare(candidate='warm10'):
    series=curves()
    table=[]
    source=read_csv(OUT/f'{candidate}_targets.csv')
    for ds in DATA:
        for target in (TARGET[ds]-5,TARGET[ds],TARGET[ds]+5):
            rows=[r for r in source
                  if r['dataset']==ds and int(r['target'])==target]
            values={(r['mode'],r['fold'],r['seed']):float(r['hit_s']) if r['hit_s'] else None for r in rows}
            cases=[(r['fold'],r['seed']) for r in rows if r['mode']==candidate]
            for f,s in cases:
                values['mu_splitfed',f,s]=crossing(series[ds,'mu_splitfed',f,s],target)
            for ref in ('one','warm20','mu_splitfed'):
                both=[(values[candidate,f,s],values[ref,f,s]) for f,s in cases]
                pairs=[(a,b) for a,b in both if a and b]
                table.append(dict(dataset=ds,target=target,reference=ref,n=len(cases),both=len(pairs),
                    **{'only_'+candidate:sum(bool(a) and not b for a,b in both)},
                    only_reference=sum(bool(b) and not a for a,b in both),
                    faster_over_1s=sum(a<b-1 for a,b in pairs),
                    saved_pct=100*(1-sum(a for a,b in pairs)/sum(b for a,b in pairs)) if pairs else None))
    write_csv(OUT/f'{candidate}_paired.csv',table)


def verify_and_pack(candidate='warm10', prefix=10, steps=240):
    files=set(OUT.glob(f'{candidate}*.*')) | set(ROOT.glob(f'{candidate}*.log'))
    files.update(OUT.parent/p for p in [candidate.upper()+'.md',candidate+'.py','warm10.py','update_train.py','update_report.py',
                                        'update_plot.py','time_accuracy.py'])
    files.update([Path('tests/test_server_updates.py'),Path('msl/split_learning/runner.py'),
                  Path('msl/split_learning/step.py')])
    files.update(OUT/p for p in ['eight_curves.csv','fast_runs.csv','fast_shared_runs.csv'])
    for row in read_csv(OUT/f'{candidate}_runs.csv'):
        if row['mode']!=candidate:
            continue
        ds,f,s=row['dataset'],row['fold'],row['seed']
        parent=ROOT/ds/f/s
        a,b=(parent/m for m in (candidate,'warm20'))
        assert read_csv(a/'curve.csv')[:1+prefix//10]==read_csv(b/'curve.csv')[:1+prefix//10]
        for x,y in zip(read_csv(a/'events.csv')[:prefix],read_csv(b/'events.csv')[:prefix],strict=True):
            assert all(x[k]==y[k] for k in ('loss','steps','selected'))
        assert int(row['steps'])==steps
        files.add(paths(ds,int(f))[0]/'calibration'/f'{ds}.json')
        files.update(CYCLE/ds/f'fold_{f}'/f'seed_{s}'/'cycle'/p for p in ('rounds.csv','curve.csv'))
        files.update(folder/p for folder in (a,b) for p in ('events.csv','curve.csv','run.json'))
    assert sum(p.name=='curve.csv' for p in files)==90
    dest=ROOT/f'{candidate}-evidence.zip'
    with ZipFile(dest,'w',ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p)
        z.writestr('SHA256SUMS',''.join(f'{digest(p)}  {p}\n' for p in sorted(files)))
    with ZipFile(dest) as z:
        assert z.testzip() is None


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    update_report.main(args.pilot,modes=MODES,stem='warm10')
    if not args.pilot:
        compare()
        update_plot.main(modes=MODES,labels=LABELS,stem='warm10')
        verify_and_pack()
