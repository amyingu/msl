"""Verify and collect the evidence without local samples or weights."""
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path

from experiment.weak_formal.fast_report import ROOT, OUT, digest, read_csv, load, validate_formal_csv


def main():
    files=set(OUT.glob('fast*.*')) | set(OUT.parent.glob('fast*.py'))
    files.update([OUT.parent/'FAST.md',OUT/'eight_curves.csv',OUT/'eight_runs.csv',
                  OUT/'cluster_timing.csv',Path('msl/split_learning/runner.py'),Path('tests/test_fast_weak.py')])
    files.update(ROOT.glob('*.log'))
    files.update(ROOT.glob('*/*/client.json'))
    files.update(ROOT.glob('*/*/discovery.csv'))
    files.update(ROOT.glob('*/*/short/*/ready.json'))
    for row in read_csv(OUT/'fast_reference_check.csv'):
        assert digest(Path(row['path']))==row['sha256']
    runs=read_csv(OUT/'fast_runs.csv')
    assert len(runs)==150
    for row in runs:
        p=Path(row['curve'])
        assert digest(p)==row['sha256']
        validate_formal_csv(p)
        files.add(p)
        for name in ('events.csv','run.json','rounds.csv','timing.csv','plan.json'):
            if p.with_name(name).is_file():
                files.add(p.with_name(name))
        if row['mode']=='feedback':
            assert len(read_csv(p.with_name('timing.csv')))==200
        if row['mode']=='short':
            target=ROOT/row['dataset']/row['fold']/'short'/row['dataset']/'encoders'
            for g in set(load(target.parent/'ready.json').values()):
                assert isinstance(g,int)
    assert sum(p.name=='curve.csv' for p in files)==90
    assert sum(p.name=='events.csv' for p in files)==60
    dest=ROOT/'fast-evidence.zip'
    with ZipFile(dest,'w',ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p)
        z.writestr('SHA256SUMS',''.join(f'{digest(p)}  {p}\n' for p in sorted(files)))
    with ZipFile(dest) as z:
        assert z.testzip() is None
    print(dest,len(files),digest(dest))


if __name__=='__main__':
    main()
