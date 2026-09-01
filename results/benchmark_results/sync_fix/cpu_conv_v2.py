import sys, os, csv, glob, torch
WT=os.environ.get("SB_REPO", os.getcwd())  # run from the repository root, or set SB_REPO
os.chdir(WT); sys.path.insert(0, WT)
import maxcut
import src.simulated_bifurcation as sb

outp = sys.argv[1]
ITERS={100:82,500:22,1000:16,1500:12,2000:10,2500:8,3000:7,3500:6,4000:5,4500:5}
DTYPES=[("fp32",torch.float32),("fp64",torch.float64),("int8",torch.int8),("fp16",torch.float16)]
sb.set_env(time_step=0.4, self_coupling_coefficient=0.3, adjacency_coupling_coefficient=1.0, noise=False, zeta0=0.0)
def oc(): return int(open("/sys/class/hwmon/hwmon2/oc3_event_cnt").read())
print(f"oc3 start: {oc()}", flush=True)

def cut_spin(spins, A_t, sumA):
    St = spins.float().t()
    return float((((sumA - ((A_t @ St)*St).sum(dim=0))/4.0).max()))

done=set()
if os.path.exists(outp):
    for r in csv.DictReader(open(outp)): done.add((r["dtype"],int(r["N"]),r["file"]))
f=open(outp,"a",newline=""); w=csv.writer(f)
if f.tell()==0: w.writerow(["dtype","N","file","steps","cut","time_s","oc3"])
for name,dt in DTYPES:
    for n,steps in ITERS.items():
        files=sorted(glob.glob(f"MAXCUT_datasets/Course_Grain/g{n}_50_60*.txt"))
        todo=[fp for fp in files if (name,n,os.path.basename(fp)) not in done]
        probe_needed = (name,n,"__setup_probe__") not in done
        if not todo and not probe_needed: continue
        _n,_e,Aw = maxcut.import_maxcut(files[0])
        sb.minimize(Aw, domain="spin", device="cpu", dtype=dt, agents=1, max_steps=5, verbose=False, early_stopping=False)
        if probe_needed:
            # setup probe: 1-step run isolates integrator/window construction cost
            _s,_v,t1 = sb.minimize(Aw, domain="spin", device="cpu", dtype=dt, agents=1,
                                   max_steps=1, verbose=False, early_stopping=False, best_only=False)
            w.writerow([name,n,"__setup_probe__",1,"",f"{t1:.6f}",oc()]); f.flush()
        for fp in todo:
            base=os.path.basename(fp)
            _n,_e,A = maxcut.import_maxcut(fp)
            A_t=torch.tensor(A,dtype=torch.float32); sumA=A_t.sum()
            spins,_v,t = sb.minimize(A, domain="spin", device="cpu", dtype=dt, agents=1,
                                     max_steps=steps, verbose=False, early_stopping=False, best_only=False)
            w.writerow([name,n,base,steps,f"{cut_spin(spins,A_t,sumA):.1f}",f"{t:.6f}",oc()]); f.flush()
        print(f"{name} g{n} ok", flush=True)
print(f"oc3 end: {oc()}", flush=True)
print("COMPLETE", flush=True)
