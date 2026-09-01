import sys, os, csv, torch
WT=os.environ.get("SB_REPO", os.getcwd())  # run from the repository root, or set SB_REPO
os.chdir(WT); sys.path.insert(0, WT)
import maxcut
import src.simulated_bifurcation as sb

outp=sys.argv[1]
sb.set_env(time_step=0.4, self_coupling_coefficient=0.3, adjacency_coupling_coefficient=1.0, noise=False, zeta0=0.0)
def _find_oc():
    import glob
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(h+"/name").read().strip() == "soctherm_oc": return h+"/oc3_event_cnt"
        except OSError: pass
    return None
_OC=_find_oc()
def oc(): return int(open(_OC).read()) if _OC else -1
STEPS=300
COARSE_STEPS=100   # cheap probes: detecting the knee needs less fidelity
FREE_FACTOR=1.15   # "free" = per-iter wall time <= 1.15x the agents=1 floor

def measure(A, a, steps=STEPS, reps=2):
    sb.minimize(A, domain="spin", device="cuda", dtype=torch.float16, agents=a, max_steps=30, verbose=False, early_stopping=False)
    t=min(sb.minimize(A, domain="spin", device="cuda", dtype=torch.float16, agents=a,
                      max_steps=steps, verbose=False, early_stopping=False)[2] for _ in range(reps))
    return t/steps*1000

w=csv.writer(open(outp,"w",newline=""))
w.writerow(["N","agents","steps","ms_per_iter","phase","oc3"])
for n in [100,1000]:
    _n,_e,A = maxcut.import_maxcut(f"MAXCUT_datasets/Course_Grain/g{n}_50_6000.txt")
    floor=None; last_free=None; first_slow=None
    a=1
    while a<=32768:
        try: ms=measure(A,a,COARSE_STEPS,1) if floor is not None else measure(A,a)
        except RuntimeError as e:
            print(f"N={n} a={a}: OOM ({str(e)[:50]})", flush=True); break
        if floor is None: floor=ms
        free = ms <= FREE_FACTOR*floor
        w.writerow([n,a,STEPS,f"{ms:.4f}","coarse",oc()])
        print(f"N={n} a={a}: {ms:.3f} ms/iter ({'free' if free else 'SLOW'})", flush=True)
        if free: last_free=a
        else: first_slow=a; break
        a*=2
    # refinement: bisect between last_free and first_slow to ~6% resolution
    if last_free and first_slow:
        lo, hi = last_free, first_slow
        while hi-lo > max(1, lo//16):
            mid=(lo+hi)//2
            try: ms=measure(A,mid)
            except RuntimeError: hi=mid; continue
            free = ms <= FREE_FACTOR*floor
            w.writerow([n,mid,STEPS,f"{ms:.4f}","refine",oc()])
            print(f"N={n} a={mid}: {ms:.3f} ms/iter ({'free' if free else 'SLOW'})", flush=True)
            if free: lo=mid
            else: hi=mid
        w.writerow([n,lo,STEPS,"","max_free_batch",oc()])
        print(f"N={n}: MAX FREE BATCH = {lo} (first slow: {hi})", flush=True)
    elif last_free:
        print(f"N={n}: free through a={last_free} (never left floor / OOM at {a})", flush=True)
print("COMPLETE", flush=True)
