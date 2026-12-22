"""Per-agent cut vs iteration budget at the paper's operating point (alpha .3, beta 1, dt .4).
One 32-agent run per (graph, budget): mean over agents = single-agent statistic,
max over agents = best-of-32. Output: results/eta_ladder_<dtype>.csv"""
import sys, os, csv, time, torch
from common import *
dtname = sys.argv[1] if len(sys.argv) > 1 else "fp32"
DT = {"fp32": torch.float32, "fp64": torch.float64, "fp16": torch.float16, "int8": torch.int8}[dtname]
sizes = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [100,500,1000,1500,2000,2500,3000,3500,4000,4500]
LADDER = [1,2,3,5,8,12,16,24,32,48,64,96,128,192,256,384,512]
torch.set_num_threads(1)
ref = load_refs()
import pandas as _pd
_p=f'results/eta_ladder_{dtname}.csv'
DONE=set(map(tuple,_pd.read_csv(_p)[['N','seed']].drop_duplicates().values.tolist())) if os.path.exists(_p) else set()
out = open(f"results/eta_ladder_{dtname}.csv", "a", newline=""); w = csv.writer(out)
if out.tell() == 0: w.writerow(["dtype","N","seed","steps","ref","E2","cut_mean","cut_max","eta_mean","eta_max","eta_min","frac_within2"])
for n in sizes:
    for s in range(6000, 6000 + int(os.environ.get('NSEEDS', 10))):
        name = f"g{n}_50_{s}"
        if (n, s) in DONE: continue
        A = rudy_graph(['-rnd_graph', n, 50, s], name); At = torch.tensor(A); r = ref[name]; e2 = A.sum()/4
        for k in LADDER:
            sp, _ = run_sb(A, k, 32, dtype=DT, seed=s*1000+k)
            c = cuts(sp, At)
            et = (c - e2) / (r - e2)
            w.writerow([dtname, n, s, k, r, e2, f"{c.mean():.1f}", f"{c.max():.1f}", f"{et.mean():.4f}", f"{et.max():.4f}", f"{et.min():.4f}", f"{(c >= 0.98*r).double().mean():.4f}"])
            out.flush()
        print(name, "done", time.strftime("%X"), flush=True)
