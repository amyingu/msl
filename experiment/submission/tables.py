"""Validate, pair and summarize all first-batch runs without selecting test checkpoints."""
import json
import statistics as st
from collections import defaultdict

from msl.protocol import SEEDS
from msl.evaluation.csv import validate_formal_csv
from msl.evaluation.encoder_ablation import summarize
from .common import DATA, METHODS, ROOT, PILOT, PROFILES, write_csv, read_csv, curve
from .timing import TIMED

TABLES = ROOT/"tables"
METRICS = ("accuracy","macro_f1","weighted_f1")


def stats(rows,keys):
    out = {}
    for name in keys:
        values = [float(r[name]) for r in rows if r[name] not in (None,"")]
        out[name+"_mean"] = st.mean(values) if values else None
        out[name+"_sd"] = st.stdev(values) if len(values)>1 else None
    return out


def classification():
    summarize(PILOT/"ablations/encoder/M1",DATA,SEEDS,TABLES/"encoder")
    summaries, unimodal, contrasts, single, per_seed = [],[],[],[],[]
    for ds in DATA:
        trajectories = {}
        for method in (*METHODS,"isodata_mean"):
            rows = []
            for seed in SEEDS:
                path = curve(ds, method, seed)
                history = validate_formal_csv(path)
                assert len(history)==21
                row = dict(dataset=ds, method=method, seed=seed, trajectory=str(path))
                for key in METRICS:
                    row[key] = 100*float(history[-1][key])
                    row[key+"_last5"] = 100*st.mean(float(r[key]) for r in history[-5:])
                rows.append(row)
                per_seed.append(row)
                trajectories[method,seed] = row
                if method in ("fedavg_lf","cool_inspired"):
                    meta = json.loads(path.with_suffix(".json").read_text())
                    assert [rec["round"] for rec in meta["unimodal"]] == list(range(0,201,10))
                    for name,vals in meta["unimodal"][-1]["metrics"].items():
                        single.append(dict(dataset=ds, method=method, seed=seed, modality=name,
                                           **{k:100*vals[k] for k in METRICS}))
            summaries.append(dict(dataset=ds,method=method,seeds=len(rows),
                                  **stats(rows,[*METRICS,*[k+"_last5" for k in METRICS]])))
        for method in (*METHODS[:-1],"isodata_mean"):
            for key in METRICS:
                delta = {f"seed_{s}_pp":trajectories["msl",s][key]-trajectories[method,s][key] for s in SEEDS}
                contrasts.append(dict(dataset=ds, reference=method, metric=key, **delta,
                                      mean_pp=st.mean(delta.values()),sd_pp=st.stdev(delta.values())))
        for method in ("fedavg_lf","cool_inspired"):
            subset = [r for r in single if r["dataset"]==ds and r["method"]==method]
            for name in sorted(set(r["modality"] for r in subset)):
                unimodal.append(dict(dataset=ds, method=method, modality=name,
                                     **stats([r for r in subset if r["modality"]==name],METRICS)))
    assert len({r["trajectory"] for r in per_seed})==54
    write_csv(TABLES/"classification.csv",summaries)
    write_csv(TABLES/"classification_seeds.csv",per_seed)
    write_csv(TABLES/"unimodal.csv",unimodal)
    write_csv(TABLES/"unimodal_seeds.csv",single)
    write_csv(TABLES/"paired_msl_minus_reference.csv",contrasts)


def system():
    pairs = read_csv(TABLES/"paired_results.csv")
    summaries, main, hits, errors = [],[],[],[]
    fields = ("coverage_pct","cold_s","warm_s","init_s","mean_s","p95_s","payload_MB","up_MB","down_MB",
              "d2d_MB","speedup","budget50_accuracy","budget100_accuracy","budget50_macro_f1","budget100_macro_f1")
    profiles = json.loads((PROFILES/"measurements/client_stages.json").read_text())["rows"]
    for ds in DATA:
        profile = json.loads((ROOT/"calibration"/f"{ds}.json").read_text())
        for name,row in profile["clients"].items():
            stages = [p for p in profiles if p["dataset"]==ds and p["modality"]==name]
            modeled = sum(s[f"{k}_cycles_per_sample"]*s["batch_size"] for s in stages
                          for k in ("forward","backward","optimizer"))
            local = row["local"]["cycles"]
            errors.append(dict(dataset=ds,modality=name,stages_cycles=modeled,
                               measured_local_with_head_cycles=local,relative_difference_pct=100*(local/modeled-1)))
        for method in TIMED:
            rows = [r for r in pairs if r["method"]==method and r["dataset"]==ds]
            assert {int(r["seed"]) for r in rows} == set(SEEDS) and len(rows)==3
            vals = stats(rows,fields)
            for threshold in (75,80,85):
                col = f"hit{threshold}_s"
                count = sum(bool(r[col]) for r in rows)
                vals[col+"_successes"]=count
                vals[col+"_all_mean"]=st.mean(float(r[col]) for r in rows) if count==3 else None
                hits.append(dict(dataset=ds,method=method,threshold=threshold,successes=count,
                                 **{f"seed_{r['seed']}_s":r[col] or "NR" for r in rows}))
            summaries.append(dict(dataset=ds,method=method,**vals))
            for row in rows:
                if method in METHODS:
                    main.append(row)
                assert abs(sum(float(row[k+"_MB"]) for k in ("up","down","d2d"))-float(row["payload_MB"]))<1e-6
                log=read_csv(ROOT/"timing"/ds/row["seed"]/f"{method}.csv")
                assert len(log)==200
                assert abs(float(row["warm_s"])-sum(float(v["round_s"]) for v in log))<1e-7
    assert len(main)==54 and len(pairs)==63
    write_csv(TABLES/"main_54.csv",main)
    write_csv(TABLES/"system.csv",summaries)
    write_csv(TABLES/"thresholds.csv",hits)
    write_csv(TABLES/"calibration_comparison.csv",errors)


def auxiliary():
    rows = read_csv(ROOT/"discovery_stress/trials.csv")
    assert len(rows)==450
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in ("dataset","scenario","representation","algorithm"))].append(row)
    disc=[]
    for (ds,case,rep,algo),items in grouped.items():
        assert len(items)==3
        valid = [r for r in items if r["status"]=="ok"]
        disc.append(dict(dataset=ds,scenario=case,representation=rep,algorithm=algo,
                         valid_clients=sum(int(r["valid_clients"]) for r in items),
                         total_clients=sum(int(r["clients"]) for r in items),
                         complete_trials=sum(r["valid_clients"]==r["clients"] for r in items),
                         successful_trials=len(valid), correct_k=sum(r["predicted_k"]==r["true_k"] for r in valid),
                         **stats(valid,["ari","nmi","cluster_s"])))
    write_csv(TABLES/"discovery.csv",disc)
    grouped.clear()
    rows = read_csv(ROOT/"sensitivity/summary.csv")
    assert len(rows)==378
    for row in rows:
        grouped[tuple(row[k] for k in ("dataset","multiplier","scene","policy"))].append(row)
    records = []
    for (ds,m,scene,p),items in grouped.items():
        assert len(items)==3
        vals = stats(items, ["total_s","p95_s","search_cpu_s","speedup","speedup_with_search",
                             "no_edges","helped_rounds","pairs","d2d_MB"])
        records.append(dict(dataset=ds, multiplier=m, scene=scene, policy=p, **vals))
    write_csv(TABLES/"device_sensitivity.csv",records)


if __name__=="__main__":
    classification()
    system()
    auxiliary()
