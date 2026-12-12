"""Sensitivity only. Leave startup, selection cost, server and radio assumptions fixed."""
from dataclasses import replace

from msl.d2d.clock import neural_trace
from msl.protocol import SEEDS
from .common import DATA, ROOT, SOURCE, read_csv, write_csv
from .sensitivity import setup
from .timing import FED, TIMED
from msl.datasets.pipeline import read_true_modality


def rescale(ds, seed, factors):
    g,world,stages = setup(ds,seed)
    truth = read_true_modality(SOURCE/ds/"formal_modality.csv")
    corrected = {}
    for cid, sequence in stages.items():
        f = factors[ds,truth[cid][1]]
        corrected[cid] = [replace(s, forward_cycles=s.forward_cycles*f, backward_cycles=s.backward_cycles*f,
                                  optimizer_cycles=s.optimizer_cycles*f) for s in sequence]
    folder = ROOT/"timing"/ds/str(seed)
    results = []
    for method in TIMED:
        metrics = read_csv(folder/f"{method}_curve.csv")
        rounds = read_csv(folder/f"{method}.csv")
        times = [float(metrics[0]["cumulative_s"])]
        offloaded = 0
        for row in rounds:
            duration = float(row["round_s"])
            if method not in FED:
                selected = row["selected"].split()
                policy = {"msl":"ours_d2d","csfl_g":"csfl_g"}.get(method,"ours_no_d2d")
                event = neural_trace(policy,selected,corrected,dict.fromkeys(selected,64),world,int(row["round"]),0)
                duration += event["round_s"]-float(row["device_network_s"])
                offloaded += event["pairing"]["accepted_pairs"]
            times.append(times[-1]+duration)
        hit = next((int(r["round"]) for r in metrics if float(r["accuracy"])>=.8),None)
        results.append(dict(dataset=ds,seed=seed,method=method,original_s=float(metrics[-1]["cumulative_s"]),
                            alternative_s=times[-1],alternative_hit80_s=times[hit] if hit is not None else None,
                            alternative_pairs=offloaded))
    for r in results:
        r["alternative_speedup"] = results[-1]["alternative_s"]/r["alternative_s"]
    return results


if __name__=="__main__":
    table=ROOT/"tables"
    factors={(r["dataset"],r["modality"]):float(r["measured_cycles"])/float(r["simulated_cycles"])
             for r in read_csv(table/"intact_clock_check.csv")}
    rows=[row for ds in DATA for seed in SEEDS for row in rescale(ds,seed,factors)]
    write_csv(table/"calibration_sensitivity.csv",rows)
