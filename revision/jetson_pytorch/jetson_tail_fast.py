"""Tail latency with the Ising problem built once per configuration instead of once per solve.
The skipped work (polynomial -> Ising conversion) lies outside the solver's timer; Ising.minimize,
which holds the timer, is the same call sb.minimize makes. Include N=2000 to cross-check tail.csv.
Usage: python jetson_tail_fast.py out.csv [REPEATS=1000]"""
import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import *
out = sys.argv[1]; REP = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
w = csv.writer(open(out, "w", newline="", buffering=1)); w.writerow(["dtype", "N", "agents", "rep", "time_ms", "oc3"])
for n in SIZES:
    A = graph(n, 6000)
    for name in ("fp16", "fp32"):
        free_gpu()
        model = sb.build_model(A.astype("float64"), dtype=DTYPES[name], device="cuda")
        ising = model.to_ising("spin"); del model; free_gpu()
        for ag in (1, 32):
            run = lambda: ising.minimize(agents=ag, max_steps=52, verbose=False, early_stopping=False)[1]
            wait_quiet()
            for _ in range(3): run()
            for r in range(REP):
                c0 = oc3(); t = run(); w.writerow([name, n, ag, r, f"{t*1e3:.4f}", oc3() - c0])
        del ising, run
        print(f"{name} N={n} done", flush=True)
print("TAIL-FAST-COMPLETE")
