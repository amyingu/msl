"""Rebase calibrated traces without changing any measured round or accuracy."""
from functools import lru_cache

FED = {'fedavg_lf','cool_inspired'}


@lru_cache(None)
def pretraining(dataset,fold,seed):
    from experiment.order.plan import paths, load, read_csv, assign_physical_world
    root,source,_ = paths(dataset,int(fold))
    src = source/dataset
    labels = {r['client_id']:r['true_modality_name'] for r in read_csv(src/'formal_modality.csv')}
    refs = {min(k for k in labels if labels[k]==g) for g in set(labels.values())}
    meta = load(root/'sensitivity/M1'/dataset/seed/'default.json')
    world = assign_physical_world(sorted(labels),int(seed),meta['physical'],dataset=dataset)
    if world.digest()!=meta['world_hash']:
        raise ValueError('Mismatched device profile')
    sizes = {r['client_id']:len(r['sample_indices']) for r in load(src/'partition.json')['clients']}
    profile = load(root/'calibration'/f'{dataset}.json')['clients']
    times = {k:5*sizes[k]/64*profile[g]['pretrain']['cycles']/world.frequency_hz[k]
             for k,g in labels.items()}
    return max(times.values()),max(times[k] for k in refs)


@lru_cache(None)
def frozen_costs():
    from experiment.weak_formal.budget import OUT, read_csv
    return {(r['dataset'],r['fold'],r['seed']):(float(r['all_s']),float(r['refs_s']))
            for r in read_csv(OUT/'clocks'/'pretraining.csv')}


def rebase(archive,clock):
    shifted,audit = {},[]
    for k,p in archive.items():
        d,m,f,s = k
        old = p[0][0]
        start = old
        if clock=='end-to-end' and m in FED:
            full,refs = frozen_costs()[d,f,s]
            if old+1e-7<full or refs>full:
                raise ValueError(f'Invalid pretraining cost for {k}')
            start = max(0.,old-full)+refs
        elif clock=='training':
            start = 0.
        elif clock not in ('end-to-end','legacy'):
            raise ValueError(clock)
        shifted[k] = [(start+(t-old),a) for t,a in p] if start!=old else p
        audit.append(dict(dataset=d,method=m,fold=f,seed=s,original_s=old,start_s=start,
                          removed_s=old-start,training_200_s=p[-1][0]-old))
    return shifted,audit


def calibrate():
    from experiment.weak_formal.budget import NAMES, DATA, OUT, archived, write_csv
    keys = set(archived(NAMES,False)) | set(archived(DATA,True))
    rows = []
    for d,f,s in sorted({(d,f,s) for d,_,f,s in keys}):
        full,refs = pretraining(d,f,s)
        rows.append(dict(dataset=d,fold=f,seed=s,all_s=full,refs_s=refs))
    write_csv(OUT/'clocks'/'pretraining.csv',rows)


if __name__=='__main__':
    calibrate()
