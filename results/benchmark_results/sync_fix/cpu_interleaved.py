import sys, os, csv, torch
WT=os.environ.get("SB_REPO", os.getcwd())  # run from the repository root, or set SB_REPO
os.chdir(WT); sys.path.insert(0, WT)
import maxcut
import src.simulated_bifurcation as sb

outp = sys.argv[1]
SIZES=[100,500,1000,1500,2000,2500,3000,3500,4000,4500]
DTYPES=[("fp32",torch.float32),("fp64",torch.float64),("int8",torch.int8),("fp16",torch.float16)]  # fp16 last (slowest builds)
sb.set_env(time_step=0.5, self_coupling_coefficient=0.3, adjacency_coupling_coefficient=0.289, noise=False, zeta0=0.0)

def oc(): return int(open("/sys/class/hwmon/hwmon2/oc3_event_cnt").read())
print(f"oc3 at start: {oc()}", flush=True)

def measure(arr, domain, dt, steps):
    sb.minimize(arr, domain=domain, device="cpu", dtype=dt, agents=1, max_steps=10, verbose=False, early_stopping=False)
    return min(sb.minimize(arr, domain=domain, device="cpu", dtype=dt, agents=1,
                           max_steps=steps, verbose=False, early_stopping=False)[2] for _ in range(2))/steps*1000

done=set()
if os.path.exists(outp):
    for r in csv.DictReader(open(outp)): done.add((r["dtype"],int(r["N"])))
f=open(outp,"a",newline=""); w=csv.writer(f)
if f.tell()==0: w.writerow(["dtype","N","steps","maxcut_ms","qubo_ms","delta_pct","oc3_after"])
for name,dt in DTYPES:
    for n in SIZES:
        if (name,n) in done: continue
        steps = 300 if n<2000 else 100
        _n,_e,A = maxcut.import_maxcut(f"MAXCUT_datasets/Course_Grain/g{n}_50_6000.txt")
        Q = maxcut.adjacency_to_maxcut_qubo(A)
        # interleave within the point: mc, qubo (each internally best-of-2)
        mc = measure(A,"spin",dt,steps)
        qb = measure(Q,"binary",dt,steps)
        w.writerow([name,n,steps,f"{mc:.4f}",f"{qb:.4f}",f"{100*(qb/mc-1):+.1f}",oc()]); f.flush()
        print(f"{name} N={n}: mc={mc:.3f} qubo={qb:.3f} ({100*(qb/mc-1):+.1f}%)", flush=True)
print(f"oc3 at end: {oc()}", flush=True)
print("COMPLETE", flush=True)
