"""Fastest-edge-software benchmark on the Jetson (Orin Nano). Usage: python bench_edge.py OUTDIR [sections]
Sections (default all): verify cpu1 cpu6 gpu gpurep hybrid
  verify : C tabu == paper tabu (heuristics-style, float64) move for move; GPU chains == C tabu.
  cpu1   : optimized C tabu vs paper numba tabu, one pinned core, time and eta per move budget.
  cpu6   : 6 pinned processes of C tabu, throughput (ms per solve).
  gpu    : GPU batched tabu, one block per problem: throughput vs batch and block size, plus B=1 latency.
  gpurep : GPU replicas of one problem (ABS-style best-of-R), latency to high eta.
  hybrid : GPU SB warm start (paper loop, CUDA graph, FP16, 1 agent, K0 iters) + C tabu polish on one core.
Env: SB_SIZES (default 100,500,1000,2000,3000,4500), SB_NSEEDS (10)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, csv, time, statistics as st, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import graph, refs, oc3, rand_spins
from ctabu import CTabu
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SECS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["verify", "cpu1", "cpu6", "gpu", "gpurep", "hybrid"]
SIZES = [int(x) for x in os.environ.get("SB_SIZES", "100,500,1000,2000,3000,4500").split(",")]
SEEDS = list(range(6000, 6000 + int(os.environ.get("SB_NSEEDS", "10"))))
R = refs()
FR = [0.1, 0.25, 0.5, 0.75, 1.0, 1.6, 2.4, 4.0, 6.4]
def ten(n): return max(10, n // 100)
def W2(A): return int(A.astype(np.int64).sum()) // 4
def eta(A, n, s, c): return (c - W2(A)) / (R[f"g{n}_50_{s}"] - W2(A))
def W(name, hdr):
    w = csv.writer(open(f"{OUT}/{name}.csv", "w", newline="", buffering=1)); w.writerow(hdr); return w
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def pin(core): os.sched_setaffinity(0, {core})
def ctime(T, A8, s0, mv, n, tr, cps, reps=3):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); b, o, s = T.run(A8, s0, mv, ten(n), tr, cps); ts.append((time.perf_counter() - t) * 1e3)
    return b, o, s, min(ts), st.median(ts)
log("oc3 start", oc3())

if "verify" in SECS:
    from reftabu_tr import tabu_ref_tr
    w = W("verify", ["what", "N", "seed", "match"])
    for n in (500, 1000):
        for s in SEEDS[:3]:
            A = graph(n, s); A8 = A.astype(np.int8); T = CTabu(n, 2 * n); s0 = rand_spins(n, s); tr = T.trand(s, 2 * n)
            cps = np.arange(1, 2 * n + 1, dtype=np.int64)
            _, o, _ = T.run(A8, s0, 2 * n, ten(n), tr, cps)
            r = tabu_ref_tr(A.astype(np.float64), s0, 2 * n, ten(n), tr, cps)
            w.writerow(["C_vs_paper_tabu", n, s, int(np.array_equal(o, r.astype(np.int64)))])
    try:
        import gtabu
        for n in (1000, 4500):
            S = SEEDS[:4]; As = np.stack([graph(n, s).astype(np.int8) for s in S]); mv = n
            s0 = np.stack([rand_spins(n, s) for s in S]); T = CTabu(n, mv); tr = np.stack([T.trand(s, mv) for s in S])
            cps = np.arange(1, mv + 1, dtype=np.int64)
            for th in (128, 256, 512):
                o, bests, _ = gtabu.run(As, s0, mv, ten(n), tr, cps, threads=th, reps=1)
                for i, s in enumerate(S):
                    b, oc, sb = T.run(As[i], s0[i], mv, ten(n), tr[i], cps)
                    w.writerow([f"GPU_vs_C_t{th}", n, s, int(np.array_equal(o[i], oc) and np.array_equal(bests[i].astype(np.int32), sb))])
    except Exception as e:
        log("GPU verify failed:", repr(e)); w.writerow(["GPU_ERROR", 0, 0, repr(e)])
    log("verify done")

if "cpu1" in SECS:
    from heuristics import tabu as paper_tabu
    paper_tabu(np.ones((50, 50)), 10, 5, 0, np.array([10]))
    pin(2)
    w = W("cpu1", ["impl", "N", "seed", "frac", "moves", "time_ms_min", "time_ms_med", "eta"])
    for n in SIZES:
        for s in SEEDS:
            A = graph(n, s); A8 = A.astype(np.int8); s0 = rand_spins(n, s); T = CTabu(n, int(6.4 * n) + 1)
            for f in FR:
                mv = max(1, int(round(f * n))); tr = T.trand(s, mv); cp = np.array([mv], np.int64)
                b, o, _, tmin, tmed = ctime(T, A8, s0, mv, n, tr, cp)
                w.writerow(["c_opt", n, s, f, mv, f"{tmin:.4f}", f"{tmed:.4f}", f"{eta(A, n, s, b):.4f}"])
            if s in SEEDS[:3]:     # paper's numba float64 tabu, same session, for the speedup
                A64 = A.astype(np.float64)
                for f in (0.5, 1.0, 2.4):
                    mv = int(round(f * n)); t = time.perf_counter(); c = paper_tabu(A64, mv, ten(n), s, np.array([mv], dtype=np.int64))[0]
                    w.writerow(["paper_numba", n, s, f, mv, f"{(time.perf_counter() - t) * 1e3:.4f}", "", f"{eta(A, n, s, c):.4f}"])
        log("cpu1", n)
    os.sched_setaffinity(0, set(range(os.cpu_count())))

if "cpu6" in SECS:
    import multiprocessing as mp
    def worker(core, n, seeds, f, q):
        pin(core); Ts = CTabu(n, int(f * n) + 1); mv = max(1, int(round(f * n))); cp = np.array([mv], np.int64)
        data = [(graph(n, s).astype(np.int8), rand_spins(n, s), Ts.trand(s, mv)) for s in seeds]
        Ts.run(data[0][0], data[0][1], mv, ten(n), data[0][2], cp)    # warm
        q.put(("ready", core)); go = q_go[core].get()
        t = time.perf_counter()
        for A8, s0, tr in data: Ts.run(A8, s0, mv, ten(n), tr, cp)
        q.put(("done", time.perf_counter() - t))
    w = W("cpu6", ["N", "frac", "workers", "solves", "wall_ms", "ms_per_solve"])
    ncores = min(6, os.cpu_count())
    for n in SIZES:
        for f in (0.5, 1.0, 2.4):
            per = max(10, int(4e7 / (f * n * n)))   # solves per worker (>= ~0.2 s of work)
            seeds = [SEEDS[i % len(SEEDS)] for i in range(per)]
            q = mp.Queue(); q_go = [mp.Queue() for _ in range(ncores)]
            ps = [mp.Process(target=worker, args=(c, n, seeds, f, q)) for c in range(ncores)]
            for p in ps: p.start()
            for _ in ps: q.get()
            t = time.perf_counter()
            for g in q_go: g.put(1)
            for _ in ps: q.get()
            wall = (time.perf_counter() - t) * 1e3
            for p in ps: p.join()
            w.writerow([n, f, ncores, ncores * per, f"{wall:.2f}", f"{wall / (ncores * per):.4f}"])
        log("cpu6", n)

if "gpu" in SECS:
    import gtabu
    w = W("gpu", ["N", "frac", "B", "threads", "kernel_ms_min", "kernel_ms_med", "ms_per_solve", "eta_mean", "oc3"])
    for n in SIZES:
        maxB = int(min(512, 1.5e9 / (n * n)))
        for f in (0.5, 1.0, 2.4):
            mv = max(1, int(round(f * n))); cp = np.array([mv], np.int64)
            for B in [b for b in (1, 8, 16, 32, 64, 128, 256, 512) if b <= maxB]:
                S = [SEEDS[i % len(SEEDS)] for i in range(B)]
                As = np.stack([graph(n, s).astype(np.int8) for s in S])   # distinct copies: no cross-chain cache reuse
                s0 = np.stack([rand_spins(n, 1000 * i + s) for i, s in enumerate(S)])
                tr = np.stack([np.random.default_rng(i).integers(0, 10, mv).astype(np.int32) for i in range(B)])
                for th in (128, 256, 512):
                    o, _, ms = gtabu.run(As, s0, mv, ten(n), tr, cp, threads=th, reps=3)
                    e = np.mean([eta(As[i], n, S[i], int(o[i, 0])) for i in range(B)])
                    w.writerow([n, f, B, th, f"{ms.min():.4f}", f"{np.median(ms):.4f}", f"{ms.min() / B:.4f}", f"{e:.4f}", oc3()])
        log("gpu", n)

if "gpurep" in SECS:
    import gtabu
    w = W("gpurep", ["N", "seed", "R", "threads", "frac", "kernel_ms", "eta_best", "eta_mean"])
    for n in [x for x in SIZES if x >= 1000]:
        for s in SEEDS[:3]:
            A8 = graph(n, s).astype(np.int8)[None]
            for Rr in (8, 32):
                mv = int(6.4 * n); cps = np.array(sorted({max(1, int(round(f * n))) for f in FR}), np.int64)
                s0 = np.stack([rand_spins(n, 77 * r + s) for r in range(Rr)])
                tr = np.stack([np.random.default_rng(r).integers(0, 10, mv).astype(np.int32) for r in range(Rr)])
                for th in (256,):
                    # one kernel per budget so each time is a real stop time
                    for c in cps:
                        o, _, ms = gtabu.run(A8, s0, int(c), ten(n), tr[:, :c], np.array([c], np.int64), threads=th, reps=2, share=True)
                        es = [eta(A8[0], n, s, int(x)) for x in o[:, 0]]
                        w.writerow([n, s, Rr, th, c / n, f"{ms.min():.4f}", f"{max(es):.4f}", f"{np.mean(es):.4f}"])
        log("gpurep", n)

if "hybrid" in SECS:
    import torch
    pass
    from sb_fast import SBProblem
    torch.backends.cuda.matmul.allow_tf32 = False
    pin(2)
    w = W("hybrid", ["N", "seed", "K0", "frac", "sb_ms", "tabu_ms", "total_ms", "eta_sb", "eta", "oc3"])
    for n in [x for x in SIZES if x >= 500]:
        T = CTabu(n, 3 * n)
        for K0 in (0, 10, 20, 30, 52):
            Pb = None
            if K0:
                Pb = SBProblem(n, 1, K0, torch.float16, "cuda"); Pb.load(graph(n, SEEDS[0])); Pb.capture()
                for _ in range(3): Pb.solve_graph()
            for s in SEEDS:
                A = graph(n, s); A8 = A.astype(np.int8)
                if K0:
                    Pb.load(A); tsb = []
                    for _ in range(3):
                        t = time.perf_counter(); sp = Pb.solve_graph(); s0 = sp[:, 0].to("cpu", torch.int32).numpy().copy()
                        tsb.append((time.perf_counter() - t) * 1e3)
                    sbms = min(tsb)
                else:
                    s0 = rand_spins(n, s); sbms = 0.0
                c0 = (int(A.astype(np.int64).sum()) - int(((A.astype(np.int64) @ s0) * s0).sum())) // 4
                for f in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.6, 2.4):
                    mv = int(round(f * n))
                    if mv == 0: w.writerow([n, s, K0, f, f"{sbms:.4f}", "0", f"{sbms:.4f}", f"{eta(A, n, s, c0):.4f}", f"{eta(A, n, s, c0):.4f}", oc3()]); continue
                    tr = T.trand(s, mv); b, o, _, tmin, _ = ctime(T, A8, s0, mv, n, tr, np.array([mv], np.int64))
                    w.writerow([n, s, K0, f, f"{sbms:.4f}", f"{tmin:.4f}", f"{sbms + tmin:.4f}", f"{eta(A, n, s, c0):.4f}", f"{eta(A, n, s, b):.4f}", oc3()])
            del Pb; torch.cuda.empty_cache()
        log("hybrid", n)
log("oc3 end", oc3()); print("BENCH-EDGE-COMPLETE")
