"""Count all modality partitions consistent with training IDs, without exporting IDs."""
from collections import Counter, defaultdict
from itertools import product
from math import factorial
from pathlib import Path
import random

from sklearn.metrics import adjusted_rand_score

from experiment.alignment.prepare import ROOT
from experiment.order.plan import paths
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest, read_csv, write_csv
from msl.discovery.artifacts import _params, _read_fp
from msl.discovery.isodata import run_isodata
from msl.discovery.isodata_selection import search_isodata_thresholds

OUT = Path("experiment/alignment/results/id_audit")


def colorings(graph, vertices, q):
    """Count labelled proper colorings by group sizes, component by component."""
    sizes = Counter({(0,)*q:1})
    unseen = set(vertices)
    components = 0
    while unseen:
        stack = [min(unseen)]
        nodes = set()
        while stack:
            v = stack.pop()
            if v in nodes:
                continue
            nodes.add(v)
            stack.extend(graph[v]-nodes)
        unseen -= nodes
        components += 1
        counts = Counter()
        colors = {}

        def visit():
            if len(colors)==len(nodes):
                counts[tuple(list(colors.values()).count(i) for i in range(q))] += 1
                return
            remaining = nodes-colors.keys()
            v = max(remaining,key=lambda x:(len(graph[x] & colors.keys()),len(graph[x]),x))
            forbidden = {colors[w] for w in graph[v] if w in colors}
            for i in range(q):
                if i not in forbidden:
                    colors[v] = i
                    visit()
                    del colors[v]
        visit()
        merged = Counter()
        for a,b in product(sizes,counts):
            merged[tuple(x+y for x,y in zip(a,b))] += sizes[a]*counts[b]
        sizes = merged
    return components,sizes[(len(vertices)//q,)*q]//factorial(q)


def infer(catalog):
    owners = defaultdict(set)
    for c,ids in catalog.items():
        for uid in ids:
            owners[uid].add(c)
    edges = Counter(frozenset(v) for v in owners.values())
    q, = {len(v) for v in edges}
    graph = {c:set() for c in catalog}
    for edge in edges:
        for c in edge:
            graph[c].update(edge-{c})
    components,n = colorings(graph,catalog,q)
    return edges,dict(q=q,components=components,partitions=n,tuples=len(edges),
                      eligible=sum(k>=64 for k in edges.values()),max_pool=max(edges.values()))


def audit(ds,f):
    base = ROOT/ds/f"fold_{f}"
    panel = base/"preparation"/ds
    orig = paths(ds,f)[1]/ds
    manifest = read(base/"discovery.json")
    tokens = read(panel/"tokens.json")
    require(not set(tokens["train"]).intersection(tokens["test"]),ds)
    for name in ("tokens.json","partition.json","formal_modality.csv"):
        require(digest(panel/name)==manifest["artifacts"][name],name)
    require(digest(orig/"partition.json")==manifest["original_partition_sha256"],orig)
    truth = {r["client_id"]:int(r["true_modality_id"]) for r in read_csv(panel/"formal_modality.csv")}
    for kind,root in (("original",orig),("aligned",panel)):
        part = read(root/"partition.json")
        shuffled = sorted(truth)
        random.Random(19).shuffle(shuffled)
        anon = {c:i for i,c in enumerate(shuffled)}
        catalog = {anon[r["client_id"]]:[tokens["train"][i] for i in r["sample_indices"]]
                   for r in part["clients"]}
        edges,stats = infer(catalog)
        q = stats["q"]
        stats["full_coverage"] = all(len({truth[shuffled[c]] for c in edge})==q for edge in edges)
        stats["numbering_exact"] = adjusted_rand_score(list(truth.values()),
            [int(c.split("_")[-1])//10 for c in truth])==1
        stats["eligible_clients"] = len({c for edge,k in edges.items() if k>=64 for c in edge})
        yield dict(dataset=ds,fold=f,partition=kind,**stats)


def main():
    rows,results = [],[]
    for ds,n in PANELS.items():
        for f in range(n):
            rows.extend(audit(ds,f))
            print(ds,f,rows[-2:],flush=True)
    write_csv(OUT/"overlap.csv",rows)
    for ds,n in PANELS.items():
        for f in range(n):
            base = ROOT/ds/f"fold_{f}"/"preparation"/ds
            truth = {r["client_id"]:int(r["true_modality_id"]) for r in read_csv(base/"formal_modality.csv")}
            prior = ROOT.parent/"budget-v1"/ds/f"fold_{f}"
            fp = (prior/"audit" if (prior/"audit").exists() else prior)/"local_1"/ds/"fingerprint.csv"
            require(digest(fp)==read(fp.parents[2]/"ready.json")["results"]["1"]["fingerprint_sha256"],fp)
            ids,x = _read_fp(fp)
            for seed in (101,202,303):
                order = random.Random(seed).sample(range(len(ids)),len(ids))
                matrix = x[order]
                params = search_isodata_thresholds(ds,matrix,[str(i) for i in range(len(ids))],"client")
                labels,_ = run_isodata(matrix,_params(params))
                ari = adjusted_rand_score([truth[ids[i]] for i in order],labels)
                results.append(dict(dataset=ds,fold=f,seed=seed,q=len(set(labels)),ari=ari))
            print("Shuffled",ds,f,flush=True)
    write_csv(OUT/"shuffled.csv",results)


if __name__=="__main__":
    main()
