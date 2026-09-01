import sys, os, csv, torch
os.chdir(sys.argv[1]); sys.path.insert(0, sys.argv[1])
import maxcut
import src.simulated_bifurcation as sb

label, outp = sys.argv[2], sys.argv[3]
SIZES=[100,500,1000,1500,2000,2500,3000,3500,4000,4500]
DTYPES=[("fp16",torch.float16),("fp32",torch.float32),("fp64",torch.float64),("int8",torch.int8)]
sb.set_env(time_step=0.5, self_coupling_coefficient=0.3, adjacency_coupling_coefficient=0.289, noise=False, zeta0=0.0)
done=set()
if os.path.exists(outp):
    for r in csv.DictReader(open(outp)): done.add((r["dtype"],int(r["N"])))
f=open(outp,"a",newline=""); w=csv.writer(f)
if not done and f.tell()==0: w.writerow(["label","dtype","N","steps","ms_per_iter"])
for name,dt in DTYPES:
    for n in SIZES:
        if (name,n) in done: continue
        steps = 300 if n<2000 else 100
        _n,_e,A=maxcut.import_maxcut(f"MAXCUT_datasets/Course_Grain/g{n}_50_6000.txt")
        sb.minimize(A,domain="spin",device="cpu",dtype=dt,agents=1,max_steps=10,verbose=False,early_stopping=False)
        best=min(sb.minimize(A,domain="spin",device="cpu",dtype=dt,agents=1,max_steps=steps,verbose=False,early_stopping=False)[2] for _ in range(2))
        w.writerow([label,name,n,steps,f"{best/steps*1000:.4f}"]); f.flush()
        print(f"{label} {name} N={n}: {best/steps*1000:.3f} ms", flush=True)
print("COMPLETE", flush=True)
