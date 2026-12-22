"""Direct end-to-end time to the eta target (replaces the derived Eq. (tts) numbers).
Usage: python jetson_tts_eta.py out.csv [--device cuda|cpu]
Runs K=52 and K=128, agents=1 and agents=32, every dtype, 10 seeds per size.
Expected time: about 40-60 min on GPU (dominated by loading the 4500-node text files)."""
import sys, csv, torch
sys.path.insert(0, __import__("os").path.dirname(__file__))
from _common import *
if os.environ.get('SB_DTYPES'): DTYPES = {k: DTYPES[k] for k in os.environ['SB_DTYPES'].split(',')}
out = sys.argv[1]; dev = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cuda"
R = refs(); w = csv.writer(open(out, "w", newline="", buffering=1))
w.writerow(["device", "dtype", "N", "seed", "steps", "agents", "time_ms", "eta_single_mean", "eta_best", "oc3"])
for n in SIZES:
    graphs = {s: graph(n, s) for s in range(6000, 6010)}
    for name, dt in DTYPES.items():
        wait_quiet(); A0 = graphs[6000]
        for _ in range(2):                       # warm up this (dtype, shape) with the real budgets
            for K in (52, 128):
                for ag in (1, 32):
                    solve(A0, dt, K, ag, dev)
        for s, A in graphs.items():
            A_t = torch.tensor(A, dtype=torch.float64); ref = R[f"g{n}_50_{s}"]
            for K in (52, 128):
                for ag in (1, 32):
                    (sp, t), c = guarded(solve, A, dt, K, ag, dev)
                    e, _ = eta_of(sp, A_t, ref)
                    w.writerow([dev, name, n, s, K, ag, f"{t*1e3:.4f}", f"{e.mean():.4f}", f"{e.max():.4f}", c])
        print(f"{dev} {name} N={n} done", flush=True)
print("TTS-ETA-COMPLETE")
