import sys, os, csv, glob, argparse, torch
ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("outcsv")
ap.add_argument("--device", required=True); ap.add_argument("--dom", required=True, choices=["maxcut","qubo"])
ap.add_argument("--mode", required=True, choices=["periter","conv"])
a = ap.parse_args()
os.chdir(a.root); sys.path.insert(0, a.root)
import maxcut
import src.simulated_bifurcation as sb

SIZES=[100,500,1000,1500,2000,2500,3000,3500,4000,4500]
ITERS={100:82,500:22,1000:16,1500:12,2000:10,2500:8,3000:7,3500:6,4000:5,4500:5}
DTYPES=[("fp16",torch.float16),("fp32",torch.float32),("fp64",torch.float64),("int8",torch.int8)]
if a.device=="cpu": DTYPES=[d for d in DTYPES]  # same set; fp16 slow but supported

def problem(path):
    n,e,arr = maxcut.import_maxcut(path)
    if a.dom=="qubo": return n, maxcut.adjacency_to_maxcut_qubo(arr), "binary"
    return n, arr, "spin"

def cut_value(spins, val, A_t, sumA):
    if a.dom=="qubo": return -float(val)
    St = spins.float().t()
    return float((((sumA - ((A_t @ St)*St).sum(dim=0))/4.0).max()))

if a.mode=="periter":
    sb.set_env(time_step=0.5, self_coupling_coefficient=0.3, adjacency_coupling_coefficient=0.289, noise=False, zeta0=0.0)
else:
    sb.set_env(time_step=0.4, self_coupling_coefficient=0.3, adjacency_coupling_coefficient=1.0, noise=False, zeta0=0.0)

done=set()
if os.path.exists(a.outcsv):
    for r in csv.DictReader(open(a.outcsv)): done.add((r["dtype"],int(r["N"]),r.get("file","")))
f=open(a.outcsv,"a",newline=""); w=csv.writer(f)
if f.tell()==0:
    w.writerow(["dtype","N","file","steps","cut","time_s"] if a.mode=="conv" else ["dtype","N","file","steps","ms_per_iter"])
warmed=set()
for name,dt in DTYPES:
    for n in SIZES:
        files = sorted(glob.glob(f"MAXCUT_datasets/Course_Grain/g{n}_50_60*.txt")) if a.mode=="conv" \
                else [f"MAXCUT_datasets/Course_Grain/g{n}_50_6000.txt"]
        for fp in files:
            base=os.path.basename(fp)
            if (name,n,base if a.mode=="conv" else "") in done: continue
            _n, arr, domain = problem(fp)
            if name not in warmed:
                _nw, aw, dw = problem("MAXCUT_datasets/Course_Grain/g100_50_6000.txt")
                sb.minimize(aw, domain=dw, device=a.device, dtype=dt, agents=1, max_steps=5, verbose=False, early_stopping=False)
                warmed.add(name)
            if a.mode=="conv":
                A_t = torch.tensor(maxcut.import_maxcut(fp)[2], dtype=torch.float32); sumA=A_t.sum()
                steps=ITERS[n]
                res,val,t = sb.minimize(arr, domain=domain, device=a.device, dtype=dt, agents=1,
                                        max_steps=steps, verbose=False, early_stopping=False, best_only=True)
                w.writerow([name,n,base,steps,f"{cut_value(res,val,A_t,sumA):.1f}",f"{t:.6f}"])
            else:
                steps = 300 if n<2000 else 100
                sb.minimize(arr, domain=domain, device=a.device, dtype=dt, agents=1, max_steps=30 if a.device=="cuda" else 10, verbose=False, early_stopping=False)
                best=min(sb.minimize(arr, domain=domain, device=a.device, dtype=dt, agents=1,
                                     max_steps=steps, verbose=False, early_stopping=False)[2] for _ in range(2))
                w.writerow([name,n,base,steps,f"{best/steps*1000:.4f}"])
            f.flush()
        print(f"{name} g{n} ok", flush=True)
print("COMPLETE", flush=True)
