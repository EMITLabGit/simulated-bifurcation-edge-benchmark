"""Solution quality by data type at the eta-target budget (K=52) and K=128, 32 agents,
CPU emulation of each dtype. int8fix = round-to-nearest shifts + saturating casts."""
import sys, os, csv, torch
os.environ.setdefault("INT8_PATCH", "1")
import int8_patch as P
from common import *
torch.set_num_threads(1)
refs = load_refs()
sizes = [int(x) for x in sys.argv[1].split(",")]
fn = f"results/quality_dtype_{sys.argv[1].replace(',', '_')}.csv"
w = csv.writer(open(fn, "w", newline=""))
w.writerow(["mode", "N", "seed", "steps", "eta_mean", "eta_max", "eta_min", "eta_p05"])
for n in sizes:
    for s in range(6000, 6005):
        name = f"g{n}_50_{s}"; A = rudy_graph(['-rnd_graph', n, 50, s], name); At = torch.tensor(A); r = refs[name]; e2 = A.sum() / 4
        for steps in (52, 128):
            for mode in ("fp64", "fp32", "fp16", "int8", "int8fix", "int8dt"):
                P.MODE = {"int8fix": "fixed", "int8dt": "fixdt"}.get(mode, "orig")
                dt = {"fp64": torch.float64, "fp32": torch.float32, "fp16": torch.float16}.get(mode, torch.int8)
                sp, _ = run_sb(A, steps, 32, dtype=dt, seed=s * 13 + steps)
                et = (cuts(sp, At) - e2) / (r - e2)
                w.writerow([mode, n, s, steps, f"{et.mean():.4f}", f"{et.max():.4f}", f"{et.min():.4f}", f"{torch.quantile(et, 0.05):.4f}"])
        print(name, flush=True)
