"""Collect training traces, provenance and timing evidence without training samples."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from experiment.submission.common import digest, read_csv
from experiment.weak_formal.cluster_train import OUT, ROOT


def main():
    files=set(OUT.glob('*.*')) | set(OUT.parent.glob('*.py')) | set(OUT.parent.glob('*.md'))
    files.update([Path('tests/test_cluster_sl.py'),Path('msl/split_learning/runner.py')])
    for name in ('sources','cluster_sources','cluster_timing'):
        for r in read_csv(OUT/(name+'.csv')):
            for key,h in [('curve','sha256'),('timing','timing_sha' if name=='cluster_timing' else 'timing_sha256')]:
                if key in r:
                    p=Path(r[key])
                    assert digest(p)==r[h],p
                    files.add(p)
                    if r.get('origin')=='cuda':
                        files.add(p.with_suffix('.json'))
                    if name=='sources' and r['method']=='csfl_g' and key=='timing':
                        files.add(p.with_name('isodata.csv'))
    files.update((ROOT/'cost').rglob('*.json'))
    files.update(Path('outputs/weak-formal').glob('cluster*.log'))
    if (OUT/'cluster_backends.csv').exists():
        for r in read_csv(OUT/'cluster_backends.csv'):
            p=Path(r['cpu_path'])
            assert digest(p)==r['cpu_sha256']
            files.update([p,p.with_suffix('.json')])
    dest=ROOT/'eight-evidence.zip'
    with ZipFile(dest,'w',ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p)
        z.writestr('SHA256SUMS',''.join(f'{digest(p)}  {p}\n' for p in sorted(files)))
    with ZipFile(dest) as z:
        assert z.testzip() is None
    print(dest,len(files),digest(dest))


if __name__=='__main__':
    main()
