"""SA and tabu on the Jetson's Arm CPU (one core, numba) for the head-to-head with SB. SB numbers come from jetson_tts_eta.py.
Usage: pip install numba; python jetson_baselines.py out.csv    Expected time: 30-60 min."""
import sys, os, time, csv, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from _common import graph, refs, SIZES
from heuristics import sa, tabu
R = refs(); w = csv.writer(open(sys.argv[1], "w", newline="", buffering=1))
w.writerow(["N", "seed", "method", "work", "time_ms", "eta"])
sa(np.ones((50, 50)), 1, 1.0, 0.1, 0); tabu(np.ones((50, 50)), 10, 5, 0, np.array([10]))   # JIT
for n in [x for x in SIZES if x in (100, 500, 1000, 2000, 3000, 4500)]:
    for s in (6000, 6001, 6002):
        A = graph(n, s).astype(np.float64); ref = R[f"g{n}_50_{s}"]; W2 = A.sum() / 4
        e = lambda c: (c - W2) / (ref - W2)
        T0 = 0.25 * np.sqrt(n); T1 = 0.1 * T0
        for sw in (1, 2, 4, 8, 16, 32):
            t = time.perf_counter(); c = sa(A, sw, T0, T1, s); dt = time.perf_counter() - t
            w.writerow([n, s, "SA", sw, f"{dt*1e3:.2f}", f"{e(c):.4f}"])
        cps = np.unique(np.round(np.array([0.1, 0.2, 0.4, 0.8, 1.6, 3.2]) * n).astype(np.int64))
        t = time.perf_counter(); b = tabu(A, int(cps[-1]), max(10, n // 100), s, cps); dt = time.perf_counter() - t
        for cp, c in zip(cps, b):
            w.writerow([n, s, "tabu", int(cp), f"{dt*1e3*cp/cps[-1]:.2f}", f"{e(c):.4f}"])
        print(n, s, flush=True)
print("BASELINES-COMPLETE")
