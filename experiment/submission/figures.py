"""Publication-size vector figures plus PNG previews. All panels use three seed means."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from msl.protocol import SEEDS
from .common import ROOT, DATA, METHODS, TITLES, NAMES, read_csv, curve

FIG = ROOT / "figures"
COLORS = dict(zip(METHODS, ["#1763a5","#929ba5","#6f43ac","#bd6820","#278899","#00765a"]))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,"axes.titleweight":"bold",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#a9b6c1",
                     "axes.labelcolor":"#344c5f","xtick.color":"#344c5f","ytick.color":"#344c5f",
                     "pdf.fonttype":42,"axes.axisbelow":True,"figure.facecolor":"white"})


def panels(title):
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.45))
    fig.subplots_adjust(left=.06,right=.987,top=.73,bottom=.19,wspace=.23)
    fig.text(.06,.90,title,weight="bold",size=16,color="#102b43")
    for ds,ax in zip(DATA,axes):
        ax.set_title(TITLES[ds],loc="left",pad=9)
        ax.grid(axis="y",color="#e4e9ee",lw=.8)
    return fig,axes


def save(fig, pdf, name, note):
    fig.text(.06,.031,note,size=9,color="#50677e")
    fig.savefig(FIG/(name+".png"),dpi=175)
    fig.savefig(FIG/(name+".pdf"))
    pdf.savefig(fig)
    plt.close(fig)


def convergence(pdf, by_time):
    fig,axes=panels("Accuracy by simulated elapsed time" if by_time else "Accuracy by communication round")
    for ds,ax in zip(DATA,axes):
        for method in METHODS:
            if not by_time and method=="csfl_g":
                continue
            runs=[read_csv(ROOT/"timing"/ds/str(s)/f"{method}_curve.csv") for s in SEEDS]
            x=np.array([[float(r["cumulative_s" if by_time else "round"]) for r in rows] for rows in runs])
            y=np.array([[100*float(r["accuracy"]) for r in rows] for rows in runs])
            if by_time:
                # Only compare the interval with an observation from all three seed trajectories.
                grid=np.unique(x)
                grid=grid[(grid>=max(x[:,0])) & (grid<=min(x[:,-1]))]
                y=np.stack([ys[np.searchsorted(xs,grid,side="right")-1] for xs,ys in zip(x,y)])
            else:
                grid=x[0]
            label="MSL / CSFL-G" if method=="msl" and not by_time else NAMES[method]
            ybar=y.mean(axis=0)
            ax.plot(grid,ybar,label=label,color=COLORS[method],lw=2.1 if method=="msl" else 1.4,
                    linestyle="--" if method in ("random","csfl_g") else "-",
                    drawstyle="steps-post" if by_time else "default")
        ax.set_ylim(0,103)
        ax.set_xlabel("Time (s)" if by_time else "Round")
        if not by_time:
            ax.set_xlim(0,200)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.56,.893),
               ncol=6,frameon=False,fontsize=9)
    save(fig,pdf,"time" if by_time else "rounds",
         "Cold start included. Last evaluated checkpoint per seed, within the three seeds’ common observed time range."
         if by_time else "Means over three training seeds. CSFL-G and MSL share the same ISODATA training trajectory.")


def device(pdf):
    rows=read_csv(ROOT/"tables/device_sensitivity.csv")
    fig,axes=panels("Sensitivity of device collaboration at twice the client budget")
    policies=["csfl_r","csfl_g","fixed_cut","msl"]
    scenes=["cpu_2","cpu_1","default","radius_0","radius_8","bw_0.54","bw_1.08"]
    for ds,ax in zip(DATA,axes):
        for i,(p,label,color) in enumerate(zip(policies,["CSFL-R","CSFL-G","Fixed cut","MSL"],
                                                ["#95a3b4","#278899","#c97e35","#00765a"])):
            lookup={r["scene"]:float(r["speedup_mean"]) for r in rows if
                    r["dataset"]==ds and r["multiplier"]=="2" and r["policy"]==p}
            ax.bar(np.arange(len(scenes))+(i-1.5)*.21,[lookup[k]-1 for k in scenes],bottom=1,
                   width=.20,color=color,label=label)
        ax.axhline(1,color="#465968",lw=.9)
        ax.set_xticks(range(7),["2.0","1.0","Base","0 m","8 m","0.54","1.08"],fontsize=8)
        ax.set_xlabel("CPU min.          Range          Bandwidth",fontsize=9)
    axes[0].set_ylabel("Speedup vs. no offload (×)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.56,.893),
               ncol=4,frameon=False,fontsize=9)
    save(fig,pdf,"sensitivity","One change per scenario. Base CPU 0.3–2.0 GHz, range 4 m, D2D bandwidth 2.16 GHz. Core event times exclude startup, search and periodic aggregation.")


def ablate(pdf):
    other=read_csv(ROOT/"tables/encoder/paired_effects.csv")
    fusion=read_csv(ROOT/"tables/paired_msl_minus_reference.csv")
    fig,axes=panels("Isolating scheduling, fine-tuning and fusion")
    for ds,ax in zip(DATA,axes):
        data=[next(r for r in other if r["metric"]=="accuracy" and r["dataset"]==ds and r["contrast"]==key)
              for key in ["grouped_sampling_trainable","fine_tuning_grouped"]]
        data.append(next(r for r in fusion if r["dataset"]==ds and r["metric"]=="accuracy" and r["reference"]=="isodata_mean"))
        ax.axhline(0,color="#526777",lw=.9)
        for i,row in enumerate(data):
            vals=[float(row[f"seed_{s}_pp"]) for s in SEEDS]
            ax.scatter(np.array([-.07,0,.07])+i,vals,s=34,color="#5182b2",zorder=3)
            ax.hlines(np.mean(vals),i-.25,i+.25,color="#102b43",lw=2.2)
            ax.text(i,max(vals)+.27,f"{np.mean(vals):+.2f}",ha="center",weight="bold",color="#102b43")
        ax.set_ylim(-3,5)
        ax.set_xticks(range(3),["Scheduling","Fine-tuning","Fusion"],fontsize=9)
    axes[0].set_ylabel("Accuracy difference (pp)")
    save(fig,pdf,"components","Dots show seed-level differences. Bars show means. Contrasts use grouped minus uniform, trainable minus frozen, and slot-based minus mean fusion.")


def discovery(pdf):
    rows=read_csv(ROOT/"tables/discovery.csv")
    fig,axes=panels("Modality recovery from class-centroid distances")
    keys=["isodata","kmeans_sil","ward_sil","gmm_bic"]
    for ds,ax in zip(DATA,axes):
        for i,(scenario,rep,label,color) in enumerate([
            ("baseline","pretrained","Baseline","#00765a"),("quarter","pretrained","25% data","#1763a5"),
            ("imbalance","pretrained","Unequal clients","#6f43ac"),("baseline","statistics","Statistics","#c97e35")]):
            selected={r["algorithm"]:r for r in rows if r["dataset"]==ds and r["scenario"]==scenario and r["representation"]==rep}
            x=np.arange(4)+(i-1.5)*.203
            ax.bar(x,[float(selected[key]["ari_mean"] or "nan") for key in keys],width=.195,color=color,label=label)
            for j,key in enumerate(keys):
                if selected[key]["successful_trials"]!="3":
                    ax.text(x[j],.03,"*",ha="center")
        ax.set_xticks(range(4),["ISODATA","K-means","Ward","GMM"],fontsize=9)
        ax.set_ylim(-.05,1.05)
    axes[0].set_ylabel("Adjusted Rand index")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.56,.893),
               ncol=4,frameon=False,fontsize=9)
    save(fig,pdf,"discovery","Means over successful runs only. * Fewer than three successful runs. All label-skew trials failed the complete-class prerequisite and are reported separately.")


if __name__=="__main__":
    FIG.mkdir(exist_ok=True,parents=True)
    with PdfPages(FIG/"experiment_figures.pdf") as book:
        convergence(book,False)
        convergence(book,True)
        ablate(book)
        discovery(book)
        device(book)
