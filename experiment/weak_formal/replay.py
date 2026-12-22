"""Additional execution-only controls with identical cycle participants."""
from math import isclose
from pathlib import Path
from time import process_time_ns

from experiment.order import plan
from experiment.order.train import PANELS,selection,require
from experiment.submission.sensitivity import choose,costs
from experiment.submission.common import write_csv,read_csv,digest
from msl.protocol import SEEDS

CYCLE = Path("outputs/order-cycle-v1")
OUT = Path("outputs/weak-formal")


def main():
    for ds,n in PANELS.items():
        for f in range(n):
            for seed in SEEDS:
                info,stages,world,_ = plan.inputs(ds,f,seed)
                run = CYCLE/ds/f"fold_{f}"/f"seed_{seed}"/"cycle"
                selected,_ = selection(run,ds,f,seed,"cycle",info["groups"])
                path = run/"rounds.csv"
                trace = read_csv(path)
                batches = dict.fromkeys(stages,64)
                for method in ("isodata","csfl_g"):
                    rows = []
                    elapsed = info["init_s"]
                    volume = info["init_up"]+info["init_down"]
                    for i,(ids,r) in enumerate(zip(selected,trace,strict=True),1):
                        ids = list(ids)
                        if method=="isodata":
                            matched = choose("msl",ids,stages,batches,world,i)
                            sec,size = costs(ids,matched,stages,batches,world,i)
                            require(isclose(sec,float(r["device_network_s"])) and
                                    size==float(r["d2d_bytes"]),(run,i))
                        start = process_time_ns()
                        assignments = choose(method,ids,stages,batches,world,i)
                        search = (process_time_ns()-start)/1e9 if method=="csfl_g" else 0.
                        net,payload = costs(ids,assignments,stages,batches,world,i)
                        duration = net+search+sum(float(r[k]) for k in
                            ("coordinate_s","server_s","sync_s","select_s"))
                        elapsed += duration
                        volume += float(r["up_bytes"])+float(r["down_bytes"])+payload
                        rows.append(dict(round=i,round_s=duration,cumulative_s=elapsed,
                            cumulative_bytes=volume,search_s=search,d2d_bytes=payload,pairs=len(assignments)))
                    write_csv(OUT/ds/f"fold_{f}"/str(seed)/(method+".csv"),rows)
                print(ds,f,seed,digest(path),flush=True)


if __name__=="__main__":
    main()
