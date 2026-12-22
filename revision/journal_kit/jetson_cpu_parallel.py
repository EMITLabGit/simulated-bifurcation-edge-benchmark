"""Tabu and SA on the Jetson's Arm CPU: (a) single-core latency with finer budgets and 10 graphs,
(b) six-core throughput: six pinned worker processes, each solving its own problems concurrently.
Usage: python jetson_cpu_parallel.py OUTDIR      (needs numba; run from the repo root or set SB_REPO)
Env: SB_SIZES (default 1000,2000,3000,4500), SB_SEEDS (10), SB_CORES (6).
Expected time: about 20-30 min."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, csv, time, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from heuristics import sa, tabu

REPO = os.environ.get("SB_REPO", os.getcwd())
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SIZES = [int(x) for x in os.environ.get("SB_SIZES", "1000,2000,3000,4500").split(",")]
SEEDS = list(range(6000, 6000 + int(os.environ.get("SB_SEEDS", "10"))))
CORES = int(os.environ.get("SB_CORES", "6"))
CACHE = os.path.expanduser("~/sb_graph_cache"); os.makedirs(CACHE, exist_ok=True)
TABU_F = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.3, 1.6]     # moves / N
SA_SW = [4, 6, 8, 12, 16, 24, 32]                         # sweeps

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

def run_one(A, n, s, method, work):
    if method == "tabu":
        cp = int(round(work * n)); t = time.perf_counter()
        c = tabu(A, cp, max(10, n // 100), s, np.array([cp], dtype=np.int64))[0]
    else:
        T0 = 0.25 * np.sqrt(n); t = time.perf_counter(); c = sa(A, int(work), T0, 0.1 * T0, s)
    return c, (time.perf_counter() - t) * 1e3

R = refs()
def eta_of(A, n, s, c):
    W2 = A.sum() / 4.0; return (c - W2) / (R[f"g{n}_50_{s}"] - W2)

_G = {}
def worker(args):
    core, jobs, t_go = args
    os.sched_setaffinity(0, {core})
    A0 = _G[jobs[0][:2]]; run_one(A0, jobs[0][0], jobs[0][1], jobs[0][2], jobs[0][3])   # warm caches
    while time.perf_counter() < t_go:                     # common start time (CLOCK_MONOTONIC is system-wide)
        pass
    out = []; t0 = time.perf_counter()
    for (n, s, method, work) in jobs:
        A = _G[(n, s)]; c, ms = run_one(A, n, s, method, work)
        out.append((core, n, s, method, work, ms, eta_of(A, n, s, c)))
    return out, t0, time.perf_counter()

if __name__ == "__main__":
    sa(np.ones((50, 50)), 1, 1.0, 0.1, 0); tabu(np.ones((50, 50)), 10, 5, 0, np.array([10]))   # JIT
    # (a) single core, pinned to core 2
    os.sched_setaffinity(0, {2})
    w = csv.writer(open(f"{OUT}/cpu_single.csv", "w", newline="", buffering=1))
    w.writerow(["N", "seed", "method", "work", "time_ms", "eta"])
    for n in SIZES:
        for s in SEEDS:
            A = graph(n, s).astype(np.float64); _G[(n, s)] = A
            for f in TABU_F:
                c, ms = run_one(A, n, s, "tabu", f); w.writerow([n, s, "tabu", f, f"{ms:.2f}", f"{eta_of(A, n, s, c):.4f}"])
            for sw in SA_SW:
                c, ms = run_one(A, n, s, "SA", sw); w.writerow([n, s, "SA", sw, f"{ms:.2f}", f"{eta_of(A, n, s, c):.4f}"])
        print(f"single N={n} done", flush=True)
    os.sched_setaffinity(0, set(range(os.cpu_count())))
    # (b) throughput: CORES pinned processes, each solves all SEEDS at one (method, work) concurrently
    w2 = csv.writer(open(f"{OUT}/cpu_parallel.csv", "w", newline="", buffering=1))
    w2.writerow(["N", "method", "work", "cores", "solves", "wall_ms", "ms_per_solve_throughput",
                 "median_solve_ms", "eta_mean"])
    ctx = mp.get_context("fork")
    for n in SIZES:
        for method, works in (("tabu", (0.4, 0.5, 0.6, 0.8)), ("SA", (8, 12, 16))):
            for work in works:
                for cores in (1, CORES):
                    jobs = [[] for _ in range(cores)]
                    reps = 3 if n <= 1000 else 1
                    for k, s in enumerate(SEEDS * cores * reps):     # every core gets len(SEEDS)*reps solves
                        jobs[k % cores].append((n, s, method, work))
                    with ctx.Pool(cores) as pool:
                        t_go = time.perf_counter() + 1.0 + 0.002 * n
                        res = pool.map(worker, [(c, jobs[c], t_go) for c in range(cores)])
                    wall = (max(r[2] for r in res) - min(r[1] for r in res)) * 1e3
                    flat = [r for part, _a, _b in res for r in part]
                    w2.writerow([n, method, work, cores, len(flat), f"{wall:.1f}", f"{wall / len(flat):.2f}",
                                 f"{np.median([r[5] for r in flat]):.2f}", f"{np.mean([r[6] for r in flat]):.4f}"])
        print(f"parallel N={n} done", flush=True)
    print("CPU-PARALLEL-COMPLETE")
