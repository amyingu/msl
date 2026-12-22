"""Generate vector figures and the six-method LaTeX table directly from verified rows."""
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiment.weak_formal.compare import OUT,METHODS
from experiment.submission.common import read_csv

NAMES = ("RandomSL","FedAvg-LF","COOL-inspired","MU-SplitFed","CSFL-G","MSL (cycle)")
STYLE = ("#747e8a","#087f78","#b35805","#8055ad","#2586bd","#b82143")
DATA = {"pamap2":"PAMAP2","dsads":"DSADS","cremad":"CREMA-D"}


def main():
    rows = read_csv(OUT/"curves.csv")
    stats = {(r["dataset"],r["method"]):r for r in read_csv(OUT/"summary.csv")}
    lines = [r"\begin{tabular}{llrrrr}",r"\hline",
             r"Dataset & Method & Accuracy (\%) & Macro-F1 (\%) & Time (s) & Traffic (GB) \\",r"\hline"]
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42})
    fig,axes = plt.subplots(2,3,figsize=(11,5.9))
    handles = []
    for j,(ds,title) in enumerate(DATA.items()):
        axes[0,j].set_title(title,fontweight="bold")
        for i,(m,label,color) in enumerate(zip(METHODS,NAMES,STYLE)):
            s = stats[ds,m]
            fmt = lambda k: f'{float(s[k]):.2f} $\\pm$ {float(s[k+"_sd"]):.2f}'
            lines.append(" & ".join([title if not i else "",label,fmt("accuracy"),fmt("f1"),
                                     f'{float(s["seconds"]):.1f}',f'{float(s["mb"])/1000:.3f}'])+r" \\")
            part = [r for r in rows if r["dataset"]==ds and r["method"]==m]
            points = [[r for r in part if int(r["round"])==t] for t in range(0,201,10)]
            values = lambda k:[mean(float(r[k]) for r in group) for group in points]
            for ax,key in zip(axes[:,j],("round","seconds")):
                line, = ax.plot(values(key),values("accuracy"),color=color,marker="os^DvP"[i],
                    markevery=4,ms=3.6,lw=2 if m=="cycle" else 1.25,
                    ls=["--","-","-","-.",":","-"][i],label=label)
                if not j and key=="round":
                    handles.append(line)
                ax.grid(axis="y",color="#dce1e5",linewidth=.6)
                ax.spines[["top","right"]].set_visible(False)
                ax.set_xlabel("Training round" if key=="round" else "Simulated time incl. startup (s)")
                ax.set_ylim(0,100)
                if not j:
                    ax.set_ylabel("Test accuracy (%)")
        lines.append(r"\hline")
    fig.legend(handles=handles,loc="lower center",ncol=6,frameon=False)
    fig.tight_layout(rect=(0,.07,1,1))
    for ext in ("pdf","png"):
        fig.savefig(OUT/("comparison."+ext),dpi=180)
    (OUT/"main.tex").write_text("\n".join(lines+[r"\end{tabular}",""]))


if __name__=="__main__":
    main()
