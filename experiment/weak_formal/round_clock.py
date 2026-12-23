"""Recover sub-cycle timing from hardware traces; never interpolate accuracy."""
from math import isclose

from experiment.weak_formal.update_train import CYCLE, ROOT, paths, read_csv


def round_times(key, anchors):
    d,m,f,s = key
    root = paths(d,int(f))[0]
    if m=='cycle':
        trace = read_csv(CYCLE/d/f'fold_{f}'/f'seed_{s}'/'cycle/rounds.csv')
        events = read_csv(ROOT/d/f/s/'decay/events.csv')
        import json
        profile = json.loads((root/'calibration'/f'{d}.json').read_text())['server']
        delta = profile['mu_splitfed']['seconds']-profile['isodata']['seconds']
        durations = [float(r['round_s'])+float(e['select_s'])+(delta if int(e['steps'])==5 else 0)
                     for r,e in zip(trace,events,strict=True)]
    elif d=='kuhar' and m in ('csfl_g','mu_splitfed'):
        # Rebuild the balanced controls, not the older 5/15-client traces.
        from experiment.weak_formal.extra_report import matched_control, assignment, plan
        info,stages,world,_ = plan.inputs(d,int(f),int(s),assignments_file=assignment(d))
        durations = []
        matched_control(m,int(s),info,stages,world,anchors[0],durations=durations)
    else:
        if m in ('stat_cluster','update_cluster'):
            path = CYCLE.parent/'weak-cluster'/'timing'/d/f/s/(m+'.csv')
        else:
            path = root/'timing'/d/s/(m+'.csv')
        trace = read_csv(path)
        durations = [float(r['round_s']) for r in trace]
    if len(durations)!=200 or len(anchors)!=21 or not all(t>0 for t in durations):
        raise ValueError(f'Invalid timing trace: {key}')
    times = [anchors[0]]
    for j in range(20):
        block = durations[10*j:10*j+10]
        elapsed = anchors[j+1]-anchors[j]
        # Remeasured CPU overhead may differ slightly. Preserve archived cycle totals.
        if not isclose(elapsed,sum(block),rel_tol=.01,abs_tol=.005):
            raise ValueError(f'Inconsistent timing trace: {key} cycle {j+1}')
        for dt in block[:-1]:
            times.append(times[-1]+dt*elapsed/sum(block))
        times.append(anchors[j+1])
    return times
