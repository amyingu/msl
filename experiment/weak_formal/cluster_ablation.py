"""Pair representation changes under a fixed clusterer, scheduler and no D2D."""
from collections import defaultdict
from statistics import mean

from experiment.weak_formal.cluster_train import OUT, read_csv, jobs, canonicalize_groups
from experiment.submission.common import write_csv
from experiment.weak_formal.cluster_report import index


def main():
    rows={index(r):r for r in read_csv(OUT/'eight_runs.csv')}
    reps={(r['dataset'],int(r['fold']),int(r['seed']),r['method'],r['representation']):
          [int(k) for k in r['membership'].split()] for r in read_csv(OUT/'representations.csv')}
    iso={(r['dataset'],int(r['fold']),int(r['seed'])):list(map(int,r['membership'].split()))
         for r in read_csv(OUT/'benchmark.csv') if r['mode']=='full' and r['method']=='isodata'}
    data=defaultdict(list)
    for ds,f,s,m,g,reuse,_ in jobs():
        def partition(values):
            return canonicalize_groups(dict(zip(sorted(g),values,strict=True)))
        target=partition(iso[ds,f,s])
        algo,base=('kmeans_sil','update') if m=='update_cluster' else ('ward_sil','input_stats')
        assert partition(reps[ds,f,s,algo,base])==g
        for name in ('archived','fingerprint','input_distance'):
            assert partition(reps[ds,f,s,algo,name])==target
        assert reuse==(target==g)
        control=rows[ds,f,s,'rr_local']
        baseline=rows[ds,f,s,m]
        gain=float(control['accuracy'])-float(baseline['accuracy'])
        if reuse:
            assert abs(gain)<1e-8
        data[ds,m,algo].append((gain,float(control['f1'])-float(baseline['f1']),reuse))
    summary=[]
    for (ds,m,algo),values in data.items():
        summary.append(dict(dataset=ds,baseline=m,clusterer=algo,n=len(values),
            identical=sum(r[2] for r in values),accuracy_pp=mean(r[0] for r in values),
            f1_pp=mean(r[1] for r in values),wins=sum(r[0]>1e-8 for r in values),
            losses=sum(r[0]<-1e-8 for r in values)))
    write_csv(OUT/'cluster_ablation.csv',summary)


if __name__=='__main__':
    main()
