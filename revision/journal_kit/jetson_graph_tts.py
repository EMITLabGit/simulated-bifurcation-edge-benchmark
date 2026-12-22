"""GPU time to eta=0.90 (K=52) with the launch overhead removed: the whole solve is one CUDA graph.
Also: eager control with the same code (should reproduce Table III), 1000-solve tail, dSB timing,
and multi-problem batching (P problems per launch) for throughput.

Usage (from the artifact repo root, or set SB_REPO):
    python jetson_graph_tts.py OUTDIR
Env: SB_SIZES (default 100..4500), SB_SEEDS (default 10), SB_TAIL (default 1000).
Expected time: about 20-30 min, most of it loading graphs the first time (cached as .npy after)."""
import os, sys, csv, time, glob, statistics as st
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from sb_fast import SBProblem, eta

REPO = os.environ.get("SB_REPO", os.getcwd())
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SIZES = [int(x) for x in os.environ.get("SB_SIZES", "100,500,1000,1500,2000,2500,3000,3500,4000,4500").split(",")]
SEEDS = list(range(6000, 6000 + int(os.environ.get("SB_SEEDS", "10"))))
TAIL = int(os.environ.get("SB_TAIL", "1000"))
CACHE = os.path.expanduser("~/sb_graph_cache"); os.makedirs(CACHE, exist_ok=True)
DT = {"fp16": torch.float16, "fp32": torch.float32}
torch.backends.cuda.matmul.allow_tf32 = False

# ---------- helpers ----------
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

# ---------- 1. time to eta, graph vs eager ----------
R = refs()
w = csv.writer(open(f"{OUT}/graph_tts.csv", "w", newline="", buffering=1))
w.writerow(["mode", "variant", "dtype", "N", "seed", "agents", "K", "rep", "time_ms", "capture_ms",
            "eta_single_mean", "eta_best", "oc3", "gate"])
for n in SIZES:
    G = {s: graph(n, s) for s in SEEDS}
    A64 = {s: torch.tensor(G[s], dtype=torch.float64) for s in SEEDS}
    for name, dt in DT.items():
        for ag in (1, 32):
            for var in (("cc", "dsb") if (name == "fp16" and ag == 1) else ("cc",)):
                gate = wait_quiet()
                P = SBProblem(n, ag, 52, dt, "cuda", variant=var, dt=0.4 if var == "cc" else 0.25)
                P.load(G[SEEDS[0]])
                t = time.perf_counter(); P.capture(); cap = (time.perf_counter() - t) * 1e3
                for _ in range(3): P.solve_graph()
                for s in SEEDS:
                    P.load(G[s])                       # host->device copy: outside the timed region
                    for rep in range(3):
                        sp, ms, oc = timed(P.solve_graph)
                        e = eta(sp, A64[s], R.get(f"g{n}_50_{s}", float("nan")))
                        w.writerow(["graph", var, name, n, s, ag, 52, rep, f"{ms:.4f}", f"{cap:.1f}",
                                    f"{e.mean():.4f}", f"{e.max():.4f}", oc, gate])
                if var == "cc":                         # eager control, same code and buffers
                    for _ in range(2): P.solve_eager()
                    for s in SEEDS:
                        P.load(G[s])
                        sp, ms, oc = timed(P.solve_eager)
                        e = eta(sp, A64[s], R.get(f"g{n}_50_{s}", float("nan")))
                        w.writerow(["eager", var, name, n, s, ag, 52, 0, f"{ms:.4f}", "",
                                    f"{e.mean():.4f}", f"{e.max():.4f}", oc, gate])
                del P; torch.cuda.empty_cache()
    print(f"tts N={n} done", flush=True)

# ---------- 2. tail: TAIL consecutive replays, one graph, 1 agent ----------
w2 = csv.writer(open(f"{OUT}/graph_tail.csv", "w", newline="", buffering=1))
w2.writerow(["dtype", "N", "agents", "rep", "time_ms", "oc3"])
for n in SIZES:
    A = graph(n, 6000)
    for name, dt in DT.items():
        for ag in (1, 32):
            wait_quiet()
            P = SBProblem(n, ag, 52, dt, "cuda"); P.load(A); P.capture()
            for _ in range(5): P.solve_graph()
            for r in range(TAIL):
                _, ms, oc = timed(P.solve_graph); w2.writerow([name, n, ag, r, f"{ms:.4f}", oc])
            del P; torch.cuda.empty_cache()
    print(f"tail N={n} done", flush=True)

# ---------- 3. throughput: P different problems per launch (FP16, 1 agent each) ----------
w3 = csv.writer(open(f"{OUT}/graph_batch.csv", "w", newline="", buffering=1))
w3.writerow(["dtype", "N", "P", "rep", "time_ms", "ms_per_problem", "eta_single_mean", "oc3"])
for n in [x for x in SIZES if x in (100, 500, 1000, 2000, 3000, 4500)]:
    Gs = [graph(n, s) for s in SEEDS[:8]]
    for Pn in (1, 2, 4, 8):
        wait_quiet()
        try:
            P = SBProblem(n, 1, 52, torch.float16, "cuda", P=Pn) if Pn > 1 else SBProblem(n, 1, 52, torch.float16, "cuda")
            P.load(Gs[:Pn] if Pn > 1 else Gs[0]); P.capture()
        except RuntimeError as ex:                      # out of memory at the largest sizes
            print(f"batch N={n} P={Pn} skipped: {ex}", flush=True); torch.cuda.empty_cache(); continue
        for _ in range(3): P.solve_graph()
        for r in range(20):
            sp, ms, oc = timed(P.solve_graph)
            if r == 0:
                es = []
                for p in range(Pn):
                    spp = sp[p] if Pn > 1 else sp
                    es.append(float(eta(spp, torch.tensor(Gs[p], dtype=torch.float64),
                                        R.get(f"g{n}_50_{SEEDS[p]}", float('nan'))).mean()))
                em = sum(es) / len(es)
            w3.writerow(["fp16", n, Pn, r, f"{ms:.4f}", f"{ms / Pn:.4f}", f"{em:.4f}", oc])
        del P; torch.cuda.empty_cache()
    print(f"batch N={n} done", flush=True)
print("GRAPH-TTS-COMPLETE")
