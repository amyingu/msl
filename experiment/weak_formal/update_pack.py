"""Bundle curves, loss logs, timing inputs, and checksums. No raw training data."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from experiment.weak_formal.update_train import ROOT, MODES, PANELS, SEEDS, CYCLE, paths, digest
from experiment.weak_formal.time_accuracy import OUT


def main():
    files=set(OUT.glob('update*.*')) | set(OUT.parent.glob('update*.py'))
    files.update([OUT.parent/'UPDATES.md',OUT.parent/'time_accuracy.py',OUT/'eight_curves.csv',
                  OUT/'fast_shared_runs.csv',OUT/'fast_runs.csv',OUT/'fast_reference_check.csv',
                  Path('msl/split_learning/runner.py'),Path('msl/split_learning/step.py'),
                  Path('tests/test_server_updates.py'),ROOT/'tests.log',ROOT/'train.log'])
    for ds,n in PANELS.items():
        for f in range(n):
            files.add(paths(ds,f)[0]/'calibration'/f'{ds}.json')
            for s in SEEDS:
                archived=CYCLE/ds/f'fold_{f}'/f'seed_{s}'/'cycle'
                files.update(archived/p for p in ('curve.csv','rounds.csv','plan.json'))
                for mode in MODES:
                    files.update(ROOT/ds/str(f)/str(s)/mode/p for p in ('curve.csv','events.csv','run.json'))
    assert sum(p.name=='curve.csv' for p in files)==120
    dest=ROOT/'update-evidence.zip'
    with ZipFile(dest,'w',ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p)
        z.writestr('SHA256SUMS',''.join(f'{digest(p)}  {p}\n' for p in sorted(files)))
    with ZipFile(dest) as z:
        assert z.testzip() is None
    print(dest,len(files),digest(dest))


if __name__=='__main__':
    main()
