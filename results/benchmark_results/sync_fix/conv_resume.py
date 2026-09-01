import sys, os, csv, glob, torch
os.chdir(sys.argv[1]); sys.path.insert(0, sys.argv[1])
import maxcut
import src.simulated_bifurcation as sb

label, outp = sys.argv[2], sys.argv[3]
ITERS = {100:82, 500:22, 1000:16, 1500:12, 2000:10, 2500:8, 3000:7, 3500:6, 4000:5, 4500:5}
DTYPES = [("fp16",torch.float16), ("fp32",torch.float32), ("fp64",torch.float64), ("int8",torch.int8)]
sb.set_env(time_step=0.4, self_coupling_coefficient=0.3, adjacency_coupling_coefficient=1.0, noise=False, zeta0=0.0)

done = set()
if os.path.exists(outp):
    with open(outp) as f:
        for r in csv.DictReader(f):
            done.add((r["dtype"], int(r["N"]), r["file"]))

def cut_of(spins, A_t, sumA):
    St = spins.float().t()
    return (((sumA - ((A_t @ St) * St).sum(dim=0)) / 4.0).max()).item()

new = open(outp, "a", newline="")
w = csv.writer(new)
if not done and new.tell() == 0:
    w.writerow(["label","dtype","N","file","steps","cut","time_s"])
warmed = set()
for name, dt in DTYPES:
    for n, steps in ITERS.items():
        for f in sorted(glob.glob(f"MAXCUT_datasets/Course_Grain/g{n}_50_60*.txt")):
            base = os.path.basename(f)
            if (name, n, base) in done: continue
            # warmup per (dtype, size): cuBLAS kernel selection is shape-specific
            if (name, n) not in warmed:
                _n,_e,Aw = maxcut.import_maxcut(f)
                sb.minimize(Aw, domain="spin", device="cuda", dtype=dt, agents=1, max_steps=5, verbose=False, early_stopping=False)
                warmed.add((name, n))
            _n,_e,A = maxcut.import_maxcut(f)
            A_t = torch.tensor(A, dtype=torch.float32); sumA = A_t.sum()
            spins,_v,t = sb.minimize(A, domain="spin", device="cuda", dtype=dt, agents=1,
                                     max_steps=steps, verbose=False, early_stopping=False)
            w.writerow([label, name, n, base, steps, f"{cut_of(spins.cpu(), A_t, sumA):.1f}", f"{t:.6f}"])
            new.flush()
        print(f"{label} {name} g{n} ok", flush=True)
print("COMPLETE", flush=True)
