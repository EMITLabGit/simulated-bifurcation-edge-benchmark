"""Per-Iteration Compute Time vs Number of Nodes.
Reads benchmark_results/fixed_iterations/course_iter_<dev>_<dtype>_<dom>.csv,
whose col3 = internal compute time (seconds) for a FIXED 1000-step run
(agents=1) -- the same measurement used for every datatype. Per-iteration
time (ms) = col3_seconds / 1000 steps * 1000 ms = col3 (numerically, in ms).
Style matches plot_total_series.py (same per-dtype colours/markers).
CPU panels: per-dtype best-fit (linear/quad by R^2). GPU panels: mean line.
"""
import re, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

FIX="benchmark_results/fixed_iterations"; OUT="phase_all/per_iteration"; os.makedirs(OUT,exist_ok=True)
STEPS=1000
DTYPES=["fp16","fp32","fp64","int8"]
COL={"fp16":"#08519c","fp32":"#e6550d","fp64":"#31a354","int8":"#756bb1"}
MRK={"fp16":"o","fp32":"s","fp64":"^","int8":"D"}

def r2(y,yp):
    ss=np.sum((y-np.mean(y))**2); return 1-np.sum((y-yp)**2)/ss if ss>0 else 0
def best_fit(xs,ys):
    """pick linear vs quadratic polyfit by R^2; return callable evaluator."""
    best={'r2':-1e9,'fn':None,'name':''}
    for deg,nm in [(1,'lin'),(2,'quad')]:
        try:
            c=np.polyfit(xs,ys,deg); fn=np.poly1d(c); rv=r2(ys,fn(xs))
            if rv>best['r2']: best={'r2':rv,'fn':fn,'name':nm}
        except Exception: pass
    return best

def samples(dev,dtype,dom):
    """return (N array, per-iteration-ms array)."""
    p=os.path.join(FIX,"course_iter_%s_%s_%s.csv"%(dev,dtype,dom)); xs,ys=[],[]
    if not os.path.exists(p): return np.array(xs),np.array(ys)
    for line in open(p):
        pr=line.strip().split(",")
        if len(pr)<3: continue
        m=re.match(r"g(\d+)_",pr[0])
        if not m: continue                       # skips header
        N=int(m.group(1))
        try: t=float(pr[2])
        except: continue
        if t<=0 or np.isinf(t) or np.isnan(t): continue
        xs.append(N); ys.append(t/STEPS*1000.0)  # sec(1000 steps) -> ms/iteration
    return np.array(xs,float),np.array(ys,float)

def meanline(xs,ys):
    us=sorted(set(xs.astype(int))); return np.array(us,float), np.array([ys[xs==u].mean() for u in us])

def draw(ax,dev,dom,fit_cpu):
    for dt in DTYPES:
        xs,ys=samples(dev,dt,dom)
        if len(xs)==0: continue
        ax.scatter(xs,ys,color=COL[dt],marker=MRK[dt],s=16,alpha=0.30,edgecolors='none',zorder=3)
        if fit_cpu:
            f=best_fit(xs,ys); xf=np.linspace(xs.min(),xs.max(),400)
            ax.plot(xf,f['fn'](xf),color=COL[dt],lw=2.0,zorder=4,label=dt.upper())
        else:
            mx,my=meanline(xs,ys); ax.plot(mx,my,color=COL[dt],lw=2.0,marker=MRK[dt],ms=5,zorder=4,label=dt.upper())
    ax.set_xlabel("Number of Nodes",fontsize=12)
    ax.set_ylabel("Per-Iteration Compute Time (ms)",fontsize=12)
    ax.set_xlim(0); ax.set_ylim(0); ax.grid(True,ls='--',alpha=0.35); ax.tick_params(labelsize=10)
    ax.legend(fontsize=9,loc='upper left',framealpha=0.9)

def panel(dev,dom,fname,fit_cpu,title):
    fig,ax=plt.subplots(figsize=(7.0,4.6)); draw(ax,dev,dom,fit_cpu); ax.set_title(title,fontsize=12)
    plt.tight_layout(); plt.savefig(os.path.join(OUT,fname),dpi=200,bbox_inches='tight'); plt.close(); print("saved",fname)

panel("cpu","maxcut","per_iter_cpu_maxcut.png",True ,"Per-Iteration Time — CPU, MaxCut")
panel("cuda","maxcut","per_iter_gpu_maxcut.png",False,"Per-Iteration Time — GPU, MaxCut")
panel("cpu","qubo","per_iter_cpu_qubo.png",True ,"Per-Iteration Time — CPU, QUBO")
panel("cuda","qubo","per_iter_gpu_qubo.png",False,"Per-Iteration Time — GPU, QUBO")

# combined 2x2 overview
fig,axs=plt.subplots(2,2,figsize=(13,9))
draw(axs[0,0],"cpu","maxcut",True ); axs[0,0].set_title("CPU · MaxCut",fontsize=12)
draw(axs[0,1],"cuda","maxcut",False); axs[0,1].set_title("GPU · MaxCut",fontsize=12)
draw(axs[1,0],"cpu","qubo",True ); axs[1,0].set_title("CPU · QUBO",fontsize=12)
draw(axs[1,1],"cuda","qubo",False); axs[1,1].set_title("GPU · QUBO",fontsize=12)
fig.suptitle("Per-Iteration Compute Time vs Number of Nodes (1000-step fixed run, agents=1)",fontsize=14)
plt.tight_layout(rect=[0,0,1,0.98]); plt.savefig(os.path.join(OUT,"per_iter_overview.png"),dpi=200,bbox_inches='tight'); plt.close(); print("saved per_iter_overview.png")

# summary table to stdout
print("\nPer-iteration time (ms) mean by size:")
for dev in ["cpu","cuda"]:
    for dom in ["maxcut","qubo"]:
        print(f"-- {dev} {dom} --")
        for dt in DTYPES:
            xs,ys=samples(dev,dt,dom)
            if len(xs)==0: print(f"   {dt}: (missing)"); continue
            mx,my=meanline(xs,ys)
            print(f"   {dt}: "+" ".join(f"{int(a)}:{b:.3f}" for a,b in zip(mx,my)))
