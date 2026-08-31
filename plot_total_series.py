"""
Total Compute Time Until Convergence vs. Number of Nodes  (RECONSTRUCTION).
total_ms(seed) = per_iteration_time(seed)  x  ITERS[size]
  per-iteration time : benchmark_results/fixed_iterations/course_iter_<dev>_<dtype>_<dom>.csv
                       (col2 = seconds/iteration; PARAMETER-INDEPENDENT timing, valid pre/post alpha-fix)
  ITERS[size]        : iteration-to-converge counts from the CORRECTED convergence study
                       (individual-agent metric, alpha=0.3 beta=1.0 dt=0.4)
NOTE: benchmark_results/to_convergence/* is NOT used -- that data was measured
      2026-05-05, before the alpha coupling fix (2026-06-30), so its end-to-end
      convergence times are invalid.
Rule: CPU panels -> per-dtype best-fit (linear/quad by R^2); GPU panels -> mean line.
"""
import re, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

FIX="benchmark_results/fixed_iterations"; OUT="phase_all/total_time"; os.makedirs(OUT,exist_ok=True)
ITERS={100:82,500:22,1000:16,1500:12,2000:10,2500:8,3000:7,3500:6,4000:5,4500:5}
DTYPES=["fp16","fp32","fp64","int8"]
COL={"fp16":"#08519c","fp32":"#e6550d","fp64":"#31a354","int8":"#756bb1"}
MRK={"fp16":"o","fp32":"s","fp64":"^","int8":"D"}

def linear(x,a,b): return a*x+b
def poly2(x,a,b,c): return a*x**2+b*x+c
def r2(y,yp):
    ss=np.sum((y-np.mean(y))**2); return 1-np.sum((y-yp)**2)/ss if ss>0 else 0
def best_fit(xs,ys):
    best={'r2':-1e9,'fn':None,'p':None,'name':''}
    for fn,nm in [(linear,'lin'),(poly2,'quad')]:
        try:
            p,_=curve_fit(fn,xs,ys); rv=r2(ys,fn(xs,*p))
            if rv>best['r2']: best={'r2':rv,'fn':fn,'p':p,'name':nm}
        except Exception: pass
    return best
def fmt(nm,p,rv):
    if nm=='lin':
        a,b=p; s='+' if b>=0 else '-'; return "$y=%.2ex %s %.2e$  $R^2$=%.3f"%(a,s,abs(b),rv)
    a,b,c=p; sb='+' if b>=0 else '-'; sc='+' if c>=0 else '-'
    return "$y=%.2ex^2 %s %.2ex %s %.2e$  $R^2$=%.3f"%(a,sb,abs(b),sc,abs(c),rv)

def samples(dev,dtype,dom):
    p=os.path.join(FIX,"course_iter_%s_%s_%s.csv"%(dev,dtype,dom)); xs,ys=[],[]
    if not os.path.exists(p): return np.array(xs),np.array(ys)
    for line in open(p):
        pr=line.strip().split(",")
        if len(pr)<3: continue
        m=re.match(r"g(\d+)_",pr[0])
        if not m: continue
        N=int(m.group(1))
        if N not in ITERS: continue
        try: t=float(pr[2])
        except: continue
        if t<=0 or np.isinf(t) or np.isnan(t): continue
        xs.append(N); ys.append(t*1000.0*ITERS[N])     # sec/iter -> ms/iter * iters = total ms
    return np.array(xs,float),np.array(ys,float)

def meanline(xs,ys):
    us=sorted(set(xs.astype(int))); return np.array(us,float), np.array([ys[xs==u].mean() for u in us])

def panel(dev,dom,fname,fit_cpu):
    fig,ax=plt.subplots(figsize=(7.0,4.6))
    for dt in DTYPES:
        xs,ys=samples(dev,dt,dom)
        if len(xs)==0: continue
        ax.scatter(xs,ys,color=COL[dt],marker=MRK[dt],s=18,alpha=0.35,edgecolors='none',zorder=3)
        if fit_cpu:
            f=best_fit(xs,ys); xf=np.linspace(xs.min(),xs.max(),400)
            ax.plot(xf,f['fn'](xf,*f['p']),color=COL[dt],lw=2.0,zorder=4,label=dt.upper())
        else:
            mx,my=meanline(xs,ys); ax.plot(mx,my,color=COL[dt],lw=2.0,marker=MRK[dt],ms=5,zorder=4,label=dt.upper())
    ax.set_xlabel("Number of Nodes",fontsize=13); ax.set_ylabel("Compute Time Until Convergence (ms)",fontsize=13)
    ax.set_xlim(0); ax.set_ylim(0); ax.grid(True,ls='--',alpha=0.35); ax.tick_params(labelsize=11)
    ax.legend(fontsize=10,loc='upper left' if fit_cpu else 'upper right',framealpha=0.9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT,fname),dpi=200,bbox_inches='tight'); plt.close(); print("saved",fname)

panel("cpu","maxcut","course_converge_cpu_maxcut.png",True)
panel("cuda","maxcut","course_converge_gpu_maxcut_meanline.png",False)
panel("cpu","qubo","course_converge_cpu_qubo.png",True)
panel("cuda","qubo","course_converge_gpu_qubo_meanline.png",False)

# comparison: CPU FP32 best-fit(+eq) vs GPU FP16 mean line
fig,ax=plt.subplots(figsize=(9,6))
xs,ys=samples("cpu","fp32","maxcut")
ax.scatter(xs,ys,color="#e6550d",marker='s',s=20,alpha=0.4,edgecolors='none',zorder=3)
f=best_fit(xs,ys); xf=np.linspace(xs.min(),xs.max(),400)
ax.plot(xf,f['fn'](xf,*f['p']),color="#e6550d",ls='--',lw=2.2,zorder=4,marker='s',markevery=80,ms=7,
        label="CPU FP32: "+fmt(f['name'],f['p'],f['r2']))
xs,ys=samples("cuda","fp16","maxcut")
ax.scatter(xs,ys,color="#08519c",marker='o',s=20,alpha=0.4,edgecolors='none',zorder=3)
mx,my=meanline(xs,ys)
ax.plot(mx,my,color="#08519c",ls='-',lw=2.2,marker='o',ms=7,zorder=4,label="GPU FP16 (mean)")
ax.set_xlabel("Number of Nodes",fontsize=13); ax.set_ylabel("Compute Time Until Convergence (ms)",fontsize=13)
ax.set_xlim(0); ax.set_ylim(0,150); ax.grid(True,ls='--',alpha=0.35); ax.tick_params(labelsize=11)
ax.legend(fontsize=9.5,loc='upper left',framealpha=0.9)
plt.tight_layout(); plt.savefig(os.path.join(OUT,"maxcut_gpu_fp16_vs_cpu_fp32_meanline.png"),dpi=200,bbox_inches='tight'); plt.close()
print("saved comparison")
