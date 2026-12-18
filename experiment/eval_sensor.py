"""Recheck sensor costs, replay a known-modality schedule and audit participation.

Run from the MSL root. This uses recorded checkpoints, CPU profiles and schedules.
Neither the audit nor the plotting code runs a model.
"""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from experiment.paper_results import BASE, OPT, GEN, EV, SEEDS, SENSORS, TIMED, tex, fmt, equal
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups

INPUTS = {}
PROFILE = Path("outputs/baseline-check-v1/profiles/measurements/server.json")
POLICIES = ("isodata", "csfl_r", "csfl_g", "fixed_cut", "msl", "priced", "exhaustive")
ROUND = list(range(0,201,10))


def load(p):
    data = p.read_bytes()
    INPUTS[str(p)] = hashlib.sha256(data).hexdigest()
    if p.suffix == ".json":
        return json.loads(data)
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))


def save(name, rows):
    with (EV / ("new_sensor_"+name+".csv")).open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def indexed_curve(curve):
    if [int(v["round"]) for v in curve] != ROUND:
        raise ValueError("incomplete checkpoint sequence")
    if any(float(b[k]) <= float(a[k]) for a,b in zip(curve,curve[1:]) for k in ("cumulative_s","payload_MB")):
        raise ValueError("nonmonotone costs")
    return curve


def crossings(curve, target, sustained=False):
    for j, v in enumerate(curve):
        if float(v["accuracy"]) >= target and (not sustained or
                all(float(x["accuracy"]) >= target for x in curve[j:])):
            return v
    return None


def curves(cost):
    result = []
    for d in SENSORS:
        for seed in SEEDS:
            for m in TIMED:
                row = cost[d,seed,m]
                folder = OPT if m in ("msl_fast","msl_robust") else BASE
                curve = indexed_curve(load(folder/f"timing/{d}/{seed}/{m}_curve.csv"))
                method = "isodata" if m in ("msl","csfl_g") else m
                raw = load(folder/f"training/M1/{d}/{method}/seed_{seed}.csv")
                if len(raw) != 21:
                    raise ValueError((d,m,seed))
                for v,point in zip(raw,curve):
                    for k in ("round","accuracy","macro_f1","weighted_f1"):
                        equal(point[k],v[k])
                    result.append(dict(dataset=d,method=m,seed=seed,**point))
                equal(curve[-1]["cumulative_s"],row["cold_s"])
                equal(curve[-1]["payload_MB"],row["payload_MB"])
                equal(curve[0]["cumulative_s"],row["init_s"])
                for k in (75,80,85,"stable80"):
                    stable = k=="stable80"
                    hit = crossings(curve, .8 if stable else k/100., stable)
                    for measure,source in (("s","cumulative_s"),("round","round")):
                        val = row[f"{k if stable else 'hit'+str(k)}_{measure}"]
                        if hit is None:
                            if val:
                                raise ValueError(f"unexpected hit {d} {seed} {m} {k}")
                        else:
                            equal(val,hit[source])
            a,b = (cost[d,seed,m] for m in ("msl_fast","msl_robust"))
            equal(float(a["hit80_s"])-float(a["init_s"]),float(b["hit80_s"])-float(b["init_s"]))
    save("points",result)
    return result


def participation(cost):
    results, oracle = [], []
    profile = load(PROFILE)["rows"]
    for d in SENSORS:
        prep = OPT/"robust_check/preparation"/d
        truth = {r["client_id"]: int(r["true_modality_id"]) for r in load(prep/"formal_modality.csv")}
        members = load(prep/"discovery/assignments.csv")
        for m in ("isodata", "robust"):
            groups = {r["client_id"]:int(r["pred_cluster"]) for r in members if r["method"]==m}
            if canonicalize_groups(groups)!=canonicalize_groups(truth):
                raise ValueError(f"oracle partition differs {d} {m}")
        for seed in SEEDS:
            for mult in (1,2):
                size = len(set(truth.values()))*mult
                folder = BASE/f"sensitivity/M{mult}/{d}/{seed}"
                world = load(folder/"default.json")["world_hash"]
                if world != cost[d,seed,"msl_robust"]["world_hash"]:
                    raise ValueError("mismatched physical environment")
                server = float(profile[d][f"M{mult}"]["neural"]["mean_seconds"])
                data = load(folder/"default.csv")
                sweep = load(OPT/f"sweep/M{mult}/{d}/{seed}.csv")
                scheduler = FixedBudgetGroupRoundRobinScheduler(truth,size,seed)
                ids = [scheduler.sample_round() for _ in range(200)]
                if mult==1:
                    for method in ("mu_splitfed","csfl_g","msl","msl_fast","msl_robust"):
                        src = OPT if method in ("msl_fast","msl_robust") else BASE
                        events = load(src/f"timing/{d}/{seed}/{method}.csv")
                        if [r["selected"].split() for r in events] != ids:
                            raise ValueError(f"non-oracle schedule {d} {seed} {method}")
                        oracle.append(dict(dataset=d,seed=seed,method=method,clients=len(truth),
                                           budget=size,matched_rounds=len(ids),world_hash=world))
                for policy in POLICIES:
                    if mult==2 and policy=="exhaustive":
                        continue
                    price = policy=="priced"
                    if price:
                        seq = [r for r in sweep if float(r["weight"])==.02]
                    else:
                        seq = [r for r in data if r["policy"]==policy]
                    if [int(r["round"]) for r in seq]!=list(range(1,201)) or [r["selected"].split() for r in seq]!=ids:
                        raise ValueError(f"unmatched rounds {d} {seed} {mult} {policy}")
                    duration = sum(float(r["device_network_s"]) if price else float(r["modeled_s"])-server for r in seq)
                    search = sum(float(r["search_s" if price else "search_cpu_s"]) for r in seq)
                    nbytes = sum(int(float(r["d2d_bytes"])) for r in seq)
                    if policy=="msl":
                        base = [r for r in sweep if float(r["weight"])==0]
                        equal(duration,sum(float(r["device_network_s"]) for r in base))
                        equal(nbytes,sum(float(r["d2d_bytes"]) for r in base))
                    results.append(dict(dataset=d,seed=seed,ratio_pct=10*mult,clients_per_round=size,
                                        policy=policy,device_network_s=duration,d2d_bytes=nbytes,search_s=search,
                                        rounds=len(seq),pairs=sum(int(r["pairs"]) for r in seq)))
    save("oracle",oracle)
    save("participation",results)
    body = []
    for d,title in SENSORS.items():
        for mult in (1,2):
            block = [r for r in results if r["dataset"]==d and r["ratio_pct"]==10*mult]
            def avg(m,k="device_network_s"):
                return mean(r[k] for r in block if r["policy"]==m)
            line = [title, str(block[0]["clients_per_round"])]
            line += [fmt(avg(m)) if mult==1 or m!="exhaustive" else "--" for m in POLICIES]
            line += [fmt(avg(m,"d2d_bytes")/1e9) for m in ("msl","priced")]
            body.append(line)
    tex("new_participation",body)


def cost_figure(points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    styles = [("#777279","--","v"),("#2b66af","-","s"),("#bf5313","-.","^"),
              ("#82559a",":","D"),("#73522f","--","x"),("#007a69","-","o")]
    fig,axes = plt.subplots(2,3,figsize=(10.6,5.95),sharey=True)
    fig.subplots_adjust(left=.069,right=.988,bottom=.096,top=.835,wspace=.14,hspace=.36)
    for i,(ds,title) in enumerate(SENSORS.items()):
        ax, bx = axes[:,i]
        ax.set_title("("+chr(97+i)+")  "+title,loc="left",fontsize=11,fontweight="bold",color="#193245")
        for j,m in enumerate((*list(TIMED)[:5],"msl_robust")):
            vals = [r for r in points if r["dataset"]==ds and r["method"]==m]
            def avg(k):
                return [mean(float(v[k]) for v in vals if int(v["round"])==index) for index in ROUND]
            acc = [100*x for x in avg("accuracy")]
            c,ls,mk = styles[j]
            for a,field,div in ((ax,"cumulative_s",60.),(bx,"payload_MB",1000.)):
                # Initialization uploads can be orders of magnitude smaller than the first exchange.
                start = 1 if a is bx else 0
                a.plot([x/div for x in avg(field)[start:]],acc[start:],color=c,ls=ls,marker=mk,
                       markevery=[i-start for i in (1,5,10,15,20)],
                       linewidth=1.85 if j==5 else 1.28,ms=3.9,label=TIMED[m])
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel("Elapsed time (min)")
        bx.set_xscale("log")
        bx.set_xlabel("Cumulative traffic (GB, log scale)")
        bx.set_xticks([.001,.01,.1,1,10],labels=["0.001","0.01","0.1","1","10"])
        bx.set_xlim(.0008,20)
        for a in (ax,bx):
            a.set_ylim(0,103)
            a.set_yticks(range(0,101,20))
            a.tick_params(axis="both",labelsize=9,colors="#30485b",length=2)
            a.tick_params(axis="x",which="minor",length=0)
            a.spines[["top","right"]].set_visible(False)
            a.spines[["bottom","left"]].set_color("#a1b3bf")
            a.grid(axis="both",color="#e4ebee",lw=.65)
            a.set_axisbelow(True)
            if i==0:
                a.set_ylabel("Accuracy (%)")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,1),
               frameon=False,ncol=3,handlelength=3.2,columnspacing=3.4)
    fig.savefig(GEN/"cost_curves.pdf",metadata={"CreationDate":None})
    plt.close(fig)


def main():
    cost = {(v["dataset"],int(v["seed"]),v["method"]):v for v in load(OPT/"paired.csv")}
    pts = curves(cost)
    participation(cost)
    cost_figure(pts)
    save("inputs",[dict(source=k,sha256=v) for k,v in sorted(INPUTS.items())])
    print(f"Verified {len(pts)} sensor cost observations.")


if __name__ == "__main__":
    main()
