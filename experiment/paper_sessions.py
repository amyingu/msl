"""Session-level paired contrasts, using only the aggregates shipped with the paper."""
from pathlib import Path
from statistics import mean
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def points(evidence):
    results = []
    for file, rule in (("loso_runs", "native"), ("cal_runs", "temperature"),
                       ("cal_context_runs", "same_speaker")):
        with (evidence / (file+".csv")).open() as f:
            sample = [r for r in csv.DictReader(f) if r.get("rule", "native") == rule
                      and r["method"] in {"msl_cycle","fedavg_lf"}]
        keyed = {(int(r["fold"]), int(r["seed"]), r["method"]): float(r["accuracy"]) for r in sample}
        if len(keyed) != 30 or len(sample) != 30:
            raise ValueError(f"missing or duplicated record for {rule}")
        for fold in range(1,6):
            gap = [100*(keyed[fold,s,"msl_cycle"] - keyed[fold,s,"fedavg_lf"]) for s in (101,202,303)]
            results.append(dict(fold=fold,rule=rule,delta_pp=mean(gap)))
    return results


def main():
    paper = Path(__file__).resolve().parents[1]/"paper"
    ev = paper/"evidence"
    data = points(ev)
    with (ev/"session_contrasts.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    plt.rcParams.update({"pdf.fonttype":42,"font.size":10.5,"text.color":"#193245",
                         "axes.labelcolor":"#193245","xtick.color":"#193245","ytick.color":"#193245"})
    fig, ax = plt.subplots(figsize=(5,2.64))
    fig.subplots_adjust(left=.088,right=.97,bottom=.224,top=.797)
    ax.axvline(0, color="#68818d",lw=1.0)
    ax.grid(axis="x",color="#dae3e7",lw=.6)
    ax.set_axisbelow(True)
    for i,(name,marker,color) in enumerate([("Native","o","#2b66af"),("Temperature","s","#007a69"),
                                           ("History","^","#bf5313")]):
        block = data[5*i:5*i+5]
        ax.scatter([r["delta_pp"] for r in block],[r["fold"]+(i-1)*.22 for r in block],
                   color=color,label=name,s=31,marker=marker,linewidths=.4,edgecolor="white",zorder=4)
    ax.set(yticks=range(1,6),yticklabels=[f"S{i}" for i in range(1,6)],ylim=(5.55,.45),
           xlabel="Accuracy difference (percentage points)")
    ax.tick_params(length=0)
    for k in ax.spines:
        ax.spines[k].set_visible(False)
    ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1),ncol=3,
              handletextpad=.2,handlelength=1.0,columnspacing=1.4)
    fig.savefig(paper/"generated/sessions.pdf", metadata={"CreationDate":None})
    plt.close(fig)


if __name__ == "__main__":
    main()
