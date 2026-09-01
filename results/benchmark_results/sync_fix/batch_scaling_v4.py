# batch_scaling_v4.py -- B* (max free batch) for BOTH fp16 and fp32, ALL sizes.
# Refreshes Table 2 (tab:gpu_batch_datatype_comparison) on sync-fixed code +
# locked clocks. Protocol: reboot, jetson_clocks, oc3 must stay 0.
# Usage: python3 batch_scaling_v4.py benchmark_results/sync_fix/batch_scaling_v4.csv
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
COARSE_STEPS=100
FREE_FACTOR=1.15   # same criterion as v3: free = wall per-iter <= 1.15x own a=1 floor
SIZES=[100,500,1000,1500,2000,2500,3000,3500,4000,4500]
DTYPES=[("fp16",torch.float16),("fp32",torch.float32)]

def measure(A, dt, a, steps=STEPS, reps=3):
    sb.minimize(A, domain="spin", device="cuda", dtype=dt, agents=a, max_steps=30, verbose=False, early_stopping=False)
    t=min(sb.minimize(A, domain="spin", device="cuda", dtype=dt, agents=a,
                      max_steps=steps, verbose=False, early_stopping=False)[2] for _ in range(reps))
    return t/steps*1000

done=set()
if os.path.exists(outp):
    for r in csv.DictReader(open(outp)):
        if r["phase"]=="max_free_batch": done.add((r["dtype"],int(r["N"])))
f=open(outp,"a",newline=""); w=csv.writer(f)
if f.tell()==0: w.writerow(["dtype","N","agents","steps","ms_per_iter","phase","oc3"])
results={}
for name,dt in DTYPES:
    prev_B=None
    for n in SIZES:
        if (name,n) in done: continue
        _n,_e,A = maxcut.import_maxcut(f"MAXCUT_datasets/Course_Grain/g{n}_50_6000.txt")
        floor=None; last_free=None; first_slow=None
        # B*(N) is physically non-increasing; cap the climb at 2x the previous
        # size's B* to save time and damp noise-driven inversions
        cap = 32768 if prev_B is None else max(2, 2*prev_B)
        a=1
        while a<=cap:
            try: ms=measure(A,dt,a,COARSE_STEPS,1) if floor is not None else measure(A,dt,a)
            except RuntimeError as e:
                print(f"{name} N={n} a={a}: OOM ({str(e)[:50]})", flush=True); break
            if floor is None:
                floor=ms
                w.writerow([name,n,1,STEPS,f"{ms:.4f}","floor",oc()])
            free = ms <= FREE_FACTOR*floor
            if not free and a>1:
                # a single cheap probe can jitter above the threshold; confirm any
                # SLOW verdict at full fidelity before truncating the scan
                ms=measure(A,dt,a)
                free = ms <= FREE_FACTOR*floor
            w.writerow([name,n,a,STEPS,f"{ms:.4f}","coarse",oc()]); f.flush()
            print(f"{name} N={n} a={a}: {ms:.3f} ms/iter ({'free' if free else 'SLOW'})", flush=True)
            if free: last_free=a
            else: first_slow=a; break
            a*=2
        if last_free and first_slow:
            lo, hi = last_free, first_slow
            while hi-lo > max(1, lo//16):
                mid=(lo+hi)//2
                try: ms=measure(A,dt,mid)
                except RuntimeError: hi=mid; continue
                free = ms <= FREE_FACTOR*floor
                w.writerow([name,n,mid,STEPS,f"{ms:.4f}","refine",oc()]); f.flush()
                print(f"{name} N={n} a={mid}: {ms:.3f} ms/iter ({'free' if free else 'SLOW'})", flush=True)
                if free: lo=mid
                else: hi=mid
            # t_step at B* for the table's t_step column
            ms_at=measure(A,dt,lo)
            w.writerow([name,n,lo,STEPS,f"{ms_at:.4f}","max_free_batch",oc()]); f.flush()
            print(f"{name} N={n}: B* = {lo} ({ms_at:.3f} ms/iter; first slow {hi})", flush=True)
            prev_B=lo; results[(name,n)]=lo
        elif last_free:
            w.writerow([name,n,last_free,STEPS,"","max_free_batch_capped",oc()]); f.flush()
            print(f"{name} N={n}: free through {last_free} (cap/OOM)", flush=True)
            prev_B=last_free; results[(name,n)]=last_free
for name,_ in DTYPES:
    seq=[(n,results[(name,n)]) for n in SIZES if (name,n) in results]
    bad=[(seq[i-1],seq[i]) for i in range(1,len(seq)) if seq[i][1]>seq[i-1][1]]
    print(f"{name} monotonic: {'YES' if not bad else 'INVERSIONS: '+str(bad)}", flush=True)
print("COMPLETE", flush=True)
