"""bSB (Goto 2021, linear pump ramp) vs the paper's constant-pump loop (cc), CUDA-graph timing + eta
over an iteration ladder. bSB time step from the window rule: dt = 0.9 * 2/sqrt(1 + c0|lam_min|),
with c0|lam_min| = 0.5*sqrt(mean degree) for these dense graphs (paper Eq. 8).
Usage: python jetson_bsb.py OUTDIR    (about 20-30 min)"""
import os, sys, csv, time, glob, math, statistics as st
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from sb_fast import SBProblem, eta
REPO = os.environ.get("SB_REPO", os.getcwd())
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SIZES = [int(x) for x in os.environ.get("SB_SIZES", "500,1000,1500,2000,2500,3000,3500,4000,4500").split(",")]
SEEDS = list(range(6000, 6000 + int(os.environ.get("SB_SEEDS", "10"))))
CACHE = os.path.expanduser("~/sb_graph_cache"); os.makedirs(CACHE, exist_ok=True)
KS = [int(k) for k in os.environ.get("SB_KS", "52,64,80,104,128,160,208").split(",")]
torch.backends.cuda.matmul.allow_tf32 = False

def graph(n, s):
    c = f"{CACHE}/g{n}_50_{s}.npy"
    if os.path.exists(c):
        return np.load(c)
    p = f"{REPO}/MAXCUT_datasets/Course_Grain/g{n}_50_{s}.txt"
    if not os.path.exists(p):
        p = f"{REPO}/MAXCUT_datasets/Course_Grain/g{n}/g{n}_50_{s}.txt"
    with open(p) as f:
        N, m = map(int, f.readline().split())
        d = np.fromstring(f.read(), sep=" ").reshape(-1, 3)
    A = np.zeros((N, N), dtype=np.uint8)
    i = d[:, 0].astype(int) - 1; j = d[:, 1].astype(int) - 1
    A[i, j] = 1; A[j, i] = 1
    np.save(c, A); return A

def refs():
    r = {}
    for f in ("standard_ground_truths.csv", "course_grain_ground_truths.csv"):
        fp = f"{REPO}/{f}"
        if os.path.exists(fp):
            for d in csv.DictReader(open(fp)):
                r[d["Name"]] = max(r.get(d["Name"], 0.0), float(d["MAXCUT"]))
    return r

def _find_oc():
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(h + "/name").read().strip() == "soctherm_oc":
                return h + "/oc3_event_cnt"
        except OSError:
            pass
_OC = _find_oc()
def oc3():
    return int(open(_OC).read()) if _OC else -1

_probe = None
def wait_quiet(max_wait=900):
    """Quiet-GPU gate, graph-mode analogue of the paper's probe: N=2000 FP32 1 agent K=52 graph replay.
    First call records the uncontended level (min of 3 batches); later calls wait until the median of
    a batch is within 8% of it. Logs every probe; continues after max_wait and logs CONTENDED."""
    global _probe
    if _probe is None:
        P = SBProblem(2000, 1, 52, torch.float32, "cuda"); P.load(graph(2000, 6000)); P.capture()
        _probe = [P, None]
    P = _probe[0]
    def batch():
        v = []
        for _ in range(41):
            t = time.perf_counter(); P.solve_graph(); v.append((time.perf_counter() - t) * 1e3)
        return st.median(v)
    if _probe[1] is None:
        _probe[1] = min(batch() for _ in range(3)); print(f"probe baseline {_probe[1]:.3f} ms", flush=True)
    t0 = time.time()
    while True:
        m = batch()
        if m <= 1.08 * _probe[1]:
            print(f"[{time.strftime('%T')}] quiet {m:.3f} ms", flush=True); return "quiet"
        if time.time() - t0 > max_wait:
            print(f"[{time.strftime('%T')}] CONTENDED {m:.3f} ms", flush=True); return "contended"
        print(f"[{time.strftime('%T')}] busy {m:.3f} ms", flush=True); time.sleep(10)

def timed(fn):
    c0 = oc3(); t = time.perf_counter(); out = fn(); dt = (time.perf_counter() - t) * 1e3
    return out, dt, oc3() - c0


def bsb_dt(n):
    dbar = (n - 1) * 0.5
    return 0.9 * 2.0 / math.sqrt(1.0 + 0.5 * math.sqrt(dbar))

R = refs()
w = csv.writer(open(f"{OUT}/bsb_ladder.csv", "w", newline="", buffering=1))
w.writerow(["variant", "dt_step", "dtype", "N", "seed", "agents", "K", "time_ms", "eta_single_mean", "eta_best", "oc3", "gate"])
for n in SIZES:
    G = {s: graph(n, s) for s in SEEDS}
    A64 = {s: torch.tensor(G[s], dtype=torch.float64) for s in SEEDS}
    for name, dt, ag in (("fp16", torch.float16, 1), ("fp16", torch.float16, 32), ("fp32", torch.float32, 1)):
        for var in ("cc", "bsb"):
            step = 0.4 if var == "cc" else bsb_dt(n)
            gate = wait_quiet()
            for K in KS:
                P = SBProblem(n, ag, K, dt, "cuda", variant=var, dt=step)
                P.load(G[SEEDS[0]]); P.capture()
                for _ in range(3): P.solve_graph()
                for s in SEEDS:
                    P.load(G[s])
                    sp, ms, oc = timed(P.solve_graph)
                    e = eta(sp, A64[s], R.get(f"g{n}_50_{s}", float("nan")))
                    w.writerow([var, f"{step:.4f}", name, n, s, ag, K, f"{ms:.4f}", f"{e.mean():.4f}", f"{e.max():.4f}", oc, gate])
                del P; torch.cuda.empty_cache()
    print(f"bsb N={n} done", flush=True)
print("BSB-COMPLETE")
