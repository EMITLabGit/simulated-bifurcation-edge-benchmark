"""Run-to-run latency distribution: REPEATS timed solves per size at K=52,
one pre-warmed graph per size, FP16 and FP32, agents=1 and 32.
Usage: python jetson_tail_latency.py out.csv [REPEATS=1000]   Expected time: 20-40 min."""
import sys, csv
sys.path.insert(0, __import__("os").path.dirname(__file__))
from _common import *
out = sys.argv[1]; REP = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
w = csv.writer(open(out, "w", newline="", buffering=1)); w.writerow(["dtype", "N", "agents", "rep", "time_ms", "oc3"])
for n in SIZES:
    A = graph(n, 6000)
    for name in ("fp16", "fp32"):
        for ag in (1, 32):
            free_gpu()
            for _ in range(3): solve(A, DTYPES[name], 52, ag)
            for r in range(REP):
                c0 = oc3(); _sp, t = solve(A, DTYPES[name], 52, ag)
                w.writerow([name, n, ag, r, f"{t*1e3:.4f}", oc3() - c0])
        print(f"N={n} done", flush=True)
print("TAIL-COMPLETE")
