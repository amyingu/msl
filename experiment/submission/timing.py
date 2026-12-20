"""Common physical-world replay for all methods with explicit payload and barrier assumptions."""
import json
import math
import time
from collections import Counter
from statistics import mean

import numpy as np

from msl.d2d.clock import neural_trace
from msl.d2d.wireless import LinkFlow, simulate_client_server_flows
from msl.datasets.pipeline import read_true_modality
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import DATASETS, SEEDS
from msl.split_learning.scheduling import RandomScheduler, FixedBudgetGroupRoundRobinScheduler
from .common import DATA, ROOT, SOURCE, PROFILES, METHODS, write_csv, read_csv, curve, digest
from .sensitivity import FOLDER, setup

FED = ("fedavg_lf", "cool_inspired")
TIMED = (*METHODS, "isodata")
GROUPED = ("msl", "csfl_g", "isodata", "mu_splitfed")


def flow(world, r, sizes, direction, ready=None):
    """FDMA unicast, optional heterogeneous release times."""
    jobs = [LinkFlow(cid, cid if direction=="uplink" else "server",
                     "server" if direction=="uplink" else cid,
                     0 if ready is None else ready[cid], size)
            for cid,size in sizes.items()]
    return simulate_client_server_flows(world, jobs, r, direction)


def startup(method, world, stages, clients, profile, members, counts):
    classes = DATASETS[world.dataset]["num_classes"]
    refs = [min(ids) for ids in members.values()]
    grouped = method in GROUPED
    pre = max(5*counts[cid]/64*row["pretrain"]["cycles"]/world.frequency_hz[cid]
              for cid,row in clients.items())
    # All methods reuse the same local pretrained checkpoint set.
    ft = 0.
    if grouped:
        ft = max((sum(s.forward_cycles for s in stages[cid])*counts[cid] +
                  row["centroids"]["cycles"])/world.frequency_hz[cid] for cid,row in clients.items())
    masks = {} if method in FED else dict.fromkeys(clients, math.ceil(classes/8))
    if grouped:
        masks = {cid: size+4*classes*(classes-1)//2 for cid,size in masks.items()}
    upload = {cid:clients[cid]["encoder_bytes"] for cid in refs} if grouped or method in FED else {}
    downloads = {cid:row["encoder_bytes"] for cid,row in clients.items() if grouped and cid not in refs}
    if grouped and "group_payloads" in profile:
        # An incompatible input projection prevents copying the whole reference.
        downloads = profile["group_payloads"]["downloads"]
    network = sum(max(flow(world,1,sizes,direction).values(),default=0)
                  for sizes,direction in ((masks,"uplink"),(upload,"uplink"),(downloads,"downlink")))
    discovery = profile["discovery"]["seconds"] if grouped else 0.
    return dict(init_s=pre+ft+discovery+network,pretrain_s=pre,fingerprint_s=ft,
                discovery_s=discovery, init_network_s=network, init_up=sum(masks.values())+sum(upload.values()),
                init_down=sum(downloads.values()))


def run(ds, seed):
    g, world, stages = setup(ds,seed)
    profile = json.loads((ROOT/"calibration"/f"{ds}.json").read_text())
    truth = {cid: name for cid, (_,name) in read_true_modality(SOURCE/ds/"formal_modality.csv").items()}
    members = {m: sorted(cid for cid in g if truth[cid]==m) for m in set(truth.values())}
    clients = {cid:profile["clients"][m] for cid,m in truth.items()}
    counts = {v["client_id"]:len(v["sample_indices"])
              for v in json.loads((SOURCE/ds/"partition.json").read_text())["clients"]}
    b = len(set(g.values()))
    batch, classes = DATASETS[ds]["batch_size"], DATASETS[ds]["num_classes"]
    assert batch == 64
    # The number and membership of discovered groups can differ from the true
    # modalities. Grouped SL broadcasts one reference per predicted group.
    discovered = {k: sorted(cid for cid in g if g[cid] == k) for k in set(g.values())}
    sync_payload = (profile["group_payloads"]["sync"] if "group_payloads" in profile
                    else {cid:clients[cid]["sync_bytes"] for cid in g})
    # Independent implementation of the decision replay must match the calibrated core clock.
    base = ROOT/"d2d_csfl_g/M1"/ds/f"seed_{seed}"
    meta = json.loads((base/"comparison.json").read_text())
    assert meta["world_sha256"]==world.digest() and meta["profile_sha256"]==digest(PROFILES/"manifest.json")
    assert meta["performance_sha256"]==digest(curve(ds,"isodata",seed))
    expected = [(m, cut) for m, ids in members.items() for cut in range(len(stages[ids[0]])-1)]
    assert sorted((r["modality"], r["cut"]) for r in meta["cpu_checked_cuts"]) == sorted(expected)
    core = {(r["policy"],int(r["round"])):r for r in read_csv(base/"rounds.csv")}
    search = {(r["policy"],int(r["round"])):r for r in
              read_csv(FOLDER/"M1"/ds/str(seed)/"default.csv")}
    params = dict.fromkeys(g,batch)
    result = []
    for method in TIMED:
        path = curve(ds, method, seed)
        metrics = validate_formal_csv(path)
        fed = method in FED
        cool = method == "cool_inspired"
        logs = None
        if fed or method == "mu_splitfed":
            audit = json.loads(path.with_suffix(".json").read_text())
            assert (audit["budget"], audit["seed"], audit["batch_size"]) == (b,seed,batch)
            if cool:
                assert audit["world_sha256"] == meta["world_sha256"]
            logs = audit["rounds"]
            assert len(logs)==200
        references = discovered if method in GROUPED else members
        initial = startup(method,world,stages,clients,profile,references,counts)
        sched = (RandomScheduler(sorted(g), b, seed) if method in ("random","fedavg_lf")
                 else FixedBudgetGroupRoundRobinScheduler(g,b,seed))
        times = [initial["init_s"]]
        payloads = [initial["init_up"] + initial["init_down"]]
        records = []
        for i in range(1,201):
            log = logs[i-1] if logs else None
            t = time.process_time()
            selected = log["selected"] if cool else sched.sample_round()
            select_s = profile["selection"]["seconds"] if cool else time.process_time()-t
            if log is not None:
                assert i==log["round"] and selected == log["selected"]
            assert len(selected)==len(set(selected))==b
            search_s = d2d = sync = coord = 0.
            synthetic = pairs = 0
            if fed:
                sizes = {cid:clients[cid]["encoder_bytes"]+clients[cid]["head_bytes"] for cid in selected}
                assert sum(sizes.values())==log["model_bytes_each_direction"]
                cpu = {cid:(clients[cid]["local"]["cycles"] + (clients[cid]["observe"]["cycles"] if cool else 0.))
                       /world.frequency_hz[cid] for cid in selected}
                downloads = flow(world,i,sizes,"downlink")
                ready = {cid:downloads[cid]+cpu[cid] for cid in selected}
                extra = batch*(128*4+8) if cool else 0
                assert extra*b==log["feature_label_bytes"]
                uploads = {cid:size+extra+(4*(classes+1) if cool else 0) for cid,size in sizes.items()}
                work = max(flow(world,i,uploads,"uplink",ready).values())
                up, down = sum(uploads.values()),sum(sizes.values())
                quotas = Counter(truth[cid] for cid in selected)
                server = sum(profile["clients"][m]["average"][str(n)]["seconds"] for m,n in quotas.items())
                synthetic = log["synthetic_samples"]
                if log["fusion_updates"]:
                    server += profile["fusion"]["seconds"]
            else:
                mu = method=="mu_splitfed"
                if mu:
                    assert log["server_updates"]==5 and log["client_updates"]==selected
                if method=="random":
                    trace = neural_trace("ours_no_d2d",selected,stages,params,world,i,0.)
                    work = trace["round_s"]
                else:
                    key = "isodata" if mu else method
                    e = core[{"msl":"ours_d2d","isodata":"ours_no_d2d","csfl_g":"csfl_g"}[key],i]
                    check = search[key,i]
                    assert json.loads(e["selected"]) == selected == check["selected"].split()
                    assert math.isclose(float(check["modeled_s"]), float(e["round_s"]),abs_tol=1e-10)
                    assert int(e["accepted_pairs"]) == int(check["pairs"])
                    work = float(e["forward_sync_s"])+float(e["backward_sync_s"])
                    d2d = float(e["d2d_bytes"])
                    pairs = int(e["accepted_pairs"])
                    search_s = float(check["search_cpu_s"])
                server = profile["server"][method if method in ("random","mu_splitfed") else "isodata"]["seconds"]
                label = dict.fromkeys(selected,8*batch)
                coord = max(flow(world,i,label,"downlink").values())
                up = sum(stages[cid][-1].activation_bytes*batch for cid in selected)
                down = sum(stages[cid][-1].gradient_bytes*batch for cid in selected)+sum(label.values())
                if method in GROUPED and i%10==0:
                    sync = profile["aggregation"]["seconds"]+sum(
                        max(flow(world,i,sync_payload,d).values(),default=0) for d in ("uplink","downlink"))
                    up += sum(sync_payload.values())
                    down += sum(sync_payload.values())
            elapsed = select_s+search_s+coord+server+work+sync
            times.append(times[-1]+elapsed)
            payloads.append(payloads[-1]+up+down+d2d)
            records.append(dict(round=i,selected=" ".join(selected),coverage=int(len({truth[c] for c in selected})==len(members)),
                                select_s=select_s,search_s=search_s,coordinate_s=coord,device_network_s=work,
                                server_s=server,sync_s=sync,round_s=elapsed,cumulative_s=times[-1],
                                up_bytes=up,down_bytes=down,d2d_bytes=d2d,cumulative_bytes=payloads[-1],
                                pairs=pairs,synthetic=synthetic))
        folder = ROOT/"timing"/ds/str(seed)
        write_csv(folder/f"{method}.csv", records)
        history = [dict(**v, cumulative_s=times[int(v["round"])], payload_MB=payloads[int(v["round"])]/1e6)
                   for v in metrics]
        write_csv(folder/f"{method}_curve.csv",history)
        stats = dict(dataset=ds,seed=seed,method=method,**initial,coverage_pct=100*mean(r["coverage"] for r in records),
                     cold_s=times[-1], warm_s=times[-1]-times[0],mean_s=(times[-1]-times[0])/200,
                     p95_s=np.percentile(np.diff(times),95),payload_MB=payloads[-1]/1e6,
                     up_MB=(initial["init_up"]+sum(r["up_bytes"] for r in records))/1e6,
                     down_MB=(initial["init_down"]+sum(r["down_bytes"] for r in records))/1e6,
                     d2d_MB=sum(r["d2d_bytes"] for r in records)/1e6,world_hash=meta["world_sha256"])
        for key in ("accuracy","macro_f1","weighted_f1"):
            stats[key]=100*float(metrics[-1][key])
            stats[key+"_last5"]=100*mean(float(v[key]) for v in metrics[-5:])
        for threshold in (75,80,85):
            hit = next((v for v in history if float(v["accuracy"]) >= threshold/100),None)
            for col,key in [("round","round"),("s","cumulative_s"),("MB","payload_MB")]:
                stats[f"hit{threshold}_{col}"]=hit[key] if hit else None
        result.append((stats,history))
    deadline = result[-1][0]["cold_s"]
    for stats,history in result:
        stats["speedup"]=deadline/stats["cold_s"]
        for budget in (50,100):
            point = next((v for v in reversed(history) if v["cumulative_s"]<=deadline*(budget/100)),None)
            for key in ("accuracy","macro_f1"):
                stats[f"budget{budget}_{key}"]=100*float(point[key]) if point else None
            stats[f"budget{budget}_round"]=point["round"] if point else None
    return [r[0] for r in result]


if __name__=="__main__":
    rows = []
    for dataset in DATA:
        for seed in SEEDS:
            rows.extend(run(dataset,seed))
            print(dataset,seed,flush=True)
    write_csv(ROOT/"tables/paired_results.csv",rows)
