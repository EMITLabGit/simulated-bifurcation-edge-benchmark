"""Follow-up runs (about 30-40 min):
 1. bSB robustness: time step x ramp length sweep at N=1000 and 4000 (does a tuned bSB match cc at K=52?)
 2. Single-session re-time of the headline configs: cc K=52, graph mode, 3 interleaved passes, oc3 logged
 3. Tabu at high budgets (for the eta 0.95-0.98 comparison with bSB), single core, same session
Usage: python jetson_followup.py OUTDIR"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, csv, time, glob, math, statistics as st
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from sb_fast import SBProblem, eta
REPO = os.environ.get("SB_REPO", os.getcwd())
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SEEDS = list(range(6000, 6010))
CACHE = os.path.expanduser("~/sb_graph_cache"); os.makedirs(CACHE, exist_ok=True)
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


R = refs()
def lim(n):
    return 2.0 / math.sqrt(1.0 + 0.5 * math.sqrt((n - 1) * 0.5))

# 1. bSB time step x ramp sweep
w = csv.writer(open(f"{OUT}/bsb_sweep.csv", "w", newline="", buffering=1))
w.writerow(["N", "seed", "dt_frac", "dt_step", "ramp_frac", "K", "time_ms", "eta_single_mean", "eta_best", "oc3"])
for n in (1000, 4000):
    G = {s: graph(n, s) for s in SEEDS[:5]}; A64 = {s: torch.tensor(G[s], dtype=torch.float64) for s in G}
    wait_quiet()
    for frac in (0.6, 0.75, 0.9, 0.97):
        for ramp in (0.25, 0.5, 0.75, 1.0):
            for K in (52, 80):
                step = frac * lim(n)
                P = SBProblem(n, 32, K, torch.float16, "cuda", variant="bsb", dt=step)
                P.self_terms = [-step * (1.0 - min(1.0, k / (ramp * K))) for k in range(K)]
                P.load(G[SEEDS[0]]); P.capture()
                for s in G:
                    P.load(G[s]); sp, ms, oc = timed(P.solve_graph)
                    e = eta(sp, A64[s], R[f"g{n}_50_{s}"])
                    w.writerow([n, s, frac, f"{step:.4f}", ramp, K, f"{ms:.4f}", f"{e.mean():.4f}", f"{e.max():.4f}", oc])
                del P; torch.cuda.empty_cache()
    print(f"sweep N={n} done", flush=True)

# 2. single-session re-time, 3 interleaved passes
w = csv.writer(open(f"{OUT}/retime.csv", "w", newline="", buffering=1))
w.writerow(["pass", "dtype", "agents", "N", "seed", "rep", "time_ms", "eta_single_mean", "eta_best", "oc3", "gate"])
SIZES = [100, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500]
for p in range(3):
    for n in SIZES:
        G = {s: graph(n, s) for s in SEEDS}; A64 = {s: torch.tensor(G[s], dtype=torch.float64) for s in SEEDS}
        for name, dt, ag in (("fp16", torch.float16, 1), ("fp16", torch.float16, 32), ("fp32", torch.float32, 1)):
            gate = wait_quiet()
            P = SBProblem(n, ag, 52, dt, "cuda"); P.load(G[SEEDS[0]]); P.capture()
            for _ in range(3): P.solve_graph()
            for s in SEEDS:
                P.load(G[s])
                for rep in range(3):
                    sp, ms, oc = timed(P.solve_graph)
                    e = eta(sp, A64[s], R[f"g{n}_50_{s}"]) if rep == 0 else None
                    w.writerow([p, name, ag, n, s, rep, f"{ms:.4f}", "" if e is None else f"{e.mean():.4f}",
                                "" if e is None else f"{e.max():.4f}", oc, gate])
            del P; torch.cuda.empty_cache()
        print(f"retime pass {p} N={n} done", flush=True)

# 3. tabu at high budgets, one pinned core
from heuristics import tabu
tabu(np.ones((50, 50)), 10, 5, 0, np.array([10]))
os.sched_setaffinity(0, {2})
w = csv.writer(open(f"{OUT}/tabu_high.csv", "w", newline="", buffering=1))
w.writerow(["N", "seed", "work", "time_ms", "eta"])
for n in (1000, 2000, 3000, 4500):
    for s in SEEDS[:5]:
        A = graph(n, s).astype(np.float64); W2 = A.sum() / 4.0; ref = R[f"g{n}_50_{s}"]
        for f in (0.5, 1.0, 1.6, 2.4, 3.2, 4.8, 6.4):
            cp = int(round(f * n)); t = time.perf_counter()
            c = tabu(A, cp, max(10, n // 100), s, np.array([cp], dtype=np.int64))[0]
            ms = (time.perf_counter() - t) * 1e3
            w.writerow([n, s, f, f"{ms:.2f}", f"{(c - W2) / (ref - W2):.4f}"])
    print(f"tabu_high N={n} done", flush=True)
print("FOLLOWUP-COMPLETE")
