"""Plot the sampling interventions on common training plans and initial weights."""
from __future__ import annotations

from statistics import mean
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from experiment.alignment.sampling_train import ROOT
from experiment.order.train import PANELS, require
from experiment.submission.common import read_csv
from msl.protocol import SEEDS


DATASETS = {"pamap2":"PAMAP2", "dsads":"DSADS", "cremad":"CREMA-D"}
MODES = [("random","Random draw","#47586d","--","s"),
         ("least","Least used within class","#007563","-","o"),
         ("strict","Least used across classes","#ac530e",":","^")]


def plot():
    runs = read_csv(ROOT/"tables/runs.csv")
    curves = read_csv(ROOT/"tables/curves.csv")
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":"#bcc9d4",
                         "axes.labelcolor":"#213c56", "text.color":"#19334c", "xtick.color":"#425267",
                         "ytick.color":"#425267", "pdf.fonttype":42, "font.size":10})
    fig, axes = plt.subplots(2,3, figsize=(12.5,7.7))
    fig.subplots_adjust(top=.81, bottom=.16, left=.081, right=.97, wspace=.26, hspace=.42)
    fig.text(.035,.94, "Common-ID sampling and pretrained encoder initialization",size=16,weight="bold")
    for col,(ds,label) in enumerate(DATASETS.items()):
        top,bottom = axes[:,col]
        n = PANELS[ds] * len(SEEDS)
        top.set_title(f"{label}    (n = {n})",weight="bold",pad=9)
        for ax in (top,bottom):
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#dce4e9",lw=.7)
        top.set_xticks([0,50,100,150,200])
        top.set_ylim(0,104)
        top.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
        top.set_xlabel("Training round")
        if not col:
            top.set_ylabel("Distinct training IDs seen")
            bottom.set_ylabel("Accuracy change (pp)")
        series = [r for r in curves if r["dataset"]==ds and r["weights"]=="new"]
        for mode, name, color, style, marker in MODES:
            data = [r for r in series if r["sampler"]==mode]
            steps = list(range(10,201,10))
            require(len(data)==n*len(steps), ds)
            y = [mean(float(r["seen_pct"]) for r in data if int(r["round"])==t) for t in steps]
            top.plot([0,*steps],[0,*y],color=color,lw=2,ls=style,marker=marker,ms=7 if mode=="least" else 4,
                     markevery=[4,8,12,16,20],label=name)
        acc = {(r["weights"],r["sampler"],r["fold"],r["seed"]):float(r["accuracy_pct"])
               for r in runs if r["dataset"]==ds}
        bottom.axhline(0,color="#8493a5",lw=1)
        bottom.set_xticks(range(3), ["Within\nclass","Across\nclasses","Old\nencoders"])
        bottom.set_xlim(-.5,2.5)
        for j,(v,s,color) in enumerate([("new","least",MODES[1][2]),("new","strict",MODES[2][2]),
                                         ("old","random","#77559b")]):
            delta = [acc[v,s,str(f),str(k)] - acc["new","random",str(f),str(k)]
                     for f in range(PANELS[ds]) for k in SEEDS]
            bottom.scatter([j+.42*(i/(n-1)-.5) for i in range(n)],delta,color=color,alpha=.66,edgecolor="white",lw=.4,s=33)
            bottom.plot([j-.29,j+.29],[mean(delta)]*2,color=color,lw=3)
            bottom.text((j+.5)/3,1.025,f"{mean(delta):+.2f}",ha="center",color=color,weight="bold",
                        transform=bottom.transAxes)
        bottom.margins(y=.10)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.027,.915),frameon=False,ncol=3)
    fig.text(.035,.063,"Upper panels show mean coverage. The two least-used policies can overlap. "
             "Lower panels show round 200 test accuracy changes in percentage points.",fontsize=9)
    fig.text(.035,.034,"Each dot is a fold and seed. Bars show paired means. The reference uses the new encoders and random draws. "
             "Each comparison changes one setting.",fontsize=9)
    for ext in ("png","pdf"):
        fig.savefig(ROOT/f"sampling.{ext}",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
