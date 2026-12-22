"""Independent CPU replication of the newly trained GPU cases, without picking winners."""
from experiment.weak_formal.cluster_train import ROOT, OUT, jobs, verify, digest, validate_formal_csv
from experiment.submission.common import write_csv


def main(destination=OUT):
    pairs=[]
    for ds,f,s,m,g,reuse,gpu in jobs():
        if reuse:
            continue
        cpu=ROOT/f'fold_{f}'/ds/m/gpu.name
        assert cpu != gpu
        if not cpu.with_suffix(".json").exists():
            continue
        for path in [cpu,gpu]:
            verify(path,g)
        a,b=(validate_formal_csv(p)[-1] for p in (cpu,gpu))
        pairs.append(dict(dataset=ds,fold=f,seed=s,method=m,cpu_path=str(cpu),gpu_path=str(gpu),
                          cpu_sha256=digest(cpu),gpu_sha256=digest(gpu),cpu_acc=100*float(a['accuracy']),
                          gpu_acc=100*float(b['accuracy']),gpu_minus_cpu_pp=100*(float(b['accuracy'])-float(a['accuracy']))))
    print("Available CPU replications:",len(pairs),"/ 27")
    assert pairs
    write_csv(destination/'cluster_backends.csv',pairs)


if __name__=='__main__':
    main()
