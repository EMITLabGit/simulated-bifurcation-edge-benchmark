import csv, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BEFORE, AFTER, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
COL={"fp16":"#08519c","fp32":"#e6550d","fp64":"#31a354","int8":"#756bb1"}
MRK={"fp16":"o","fp32":"s","fp64":"^","int8":"D"}
def load(p):
    d={}
    for r in csv.DictReader(open(p)): d.setdefault(r["dtype"],[]).append((int(r["N"]),float(r["ms_per_iter"])))
    return {k:sorted(v) for k,v in d.items()}
before,after=load(BEFORE),load(AFTER)
fig,axes=plt.subplots(1,2,figsize=(12.5,5),sharey=True)
for ax,data,title in [(axes[0],before,"Before"),(axes[1],after,"After (this branch)")]:
    for dt in ["fp16","fp32","fp64","int8"]:
        xs=[p[0] for p in data[dt]]; ys=[p[1] for p in data[dt]]
        ax.plot(xs,ys,color=COL[dt],marker=MRK[dt],ms=5,lw=2.0,label=dt.upper())
    ax.set_title(title,fontsize=13); ax.set_xlabel("Number of Nodes",fontsize=12); ax.grid(alpha=0.3,ls="--")
axes[0].set_ylabel("Per-Iteration Compute Time (ms)",fontsize=12)
axes[0].legend(fontsize=10); axes[0].set_ylim(bottom=0)
fig.suptitle("Per-Iteration Time — CPU locked at 1.73 GHz, MaxCut, agents=1",fontsize=14)
fig.tight_layout(); fig.savefig(OUT,dpi=150); print("wrote",OUT)
