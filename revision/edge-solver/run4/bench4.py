"""Run 4 (overnight): follow-up experiments. Usage: python bench4.py OUTDIR [sections]
Sections: hiq_gpu  GPU tabu replicas (best of R chains on one problem) at long budgets, vs SB's eta>=0.99 regime
          hiq_cpu  single-chain C tabu at 16N, 32N (plateau check)
          hiq_sb   bSB 32/128 agents, K=416/832/1664 (SB headroom)
          agents   paper loop (cc, FP16, K=52) graph mode: agents 1..2048 (Sec. VII re-time)
          tabu6    6-core tabu throughput with >=2-4 s power windows
Needs run3 files in the same dir (common.py ctabu.py gtabu.py sb_fast.py power.py libtabu*.so)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, csv, time, math, statistics as st, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import graph, refs, oc3, rand_spins
from ctabu import CTabu
from power import Power
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SECS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["hiq_gpu", "hiq_cpu", "hiq_sb", "agents", "tabu6"]
SEEDS = list(range(6000, 6010))
R = refs()
def ten(n): return max(10, n // 100)
def W2(A): return int(A.astype(np.int64).sum()) // 4
def eta_c(A, n, s, c): return (c - W2(A)) / (R[f"g{n}_50_{s}"] - W2(A))
def W(name, hdr):
    w = csv.writer(open(f"{OUT}/{name}.csv", "w", newline="", buffering=1)); w.writerow(hdr); return w
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def pin(core): os.sched_setaffinity(0, {core})
def unpin(): os.sched_setaffinity(0, set(range(os.cpu_count())))
def pw(r): return r.get("VDD_IN", float("nan")), r.get("VDD_CPU_GPU_CV", float("nan")), r.get("VDD_SOC", float("nan"))
HQ = [1000, 2000, 3000, 4500]
log("oc3 start", oc3())

if "hiq_gpu" in SECS:
    import gtabu
    w = W("hiq_gpu", ["N", "seed", "R", "frac", "moves", "kernel_ms", "eta_best", "eta_mean", "oc3d"])
    for n in HQ:
        for s in SEEDS[:5]:
            A = graph(n, s); A8 = A.astype(np.int8)[None]
            for Rr in (16, 64):
                for f in (2.4, 6.4, 16.0, 32.0):
                    mv = int(f * n)
                    s0 = np.stack([rand_spins(n, 77 * r + s) for r in range(Rr)])
                    tr = np.stack([np.random.default_rng(1000 * r + s).integers(0, 10, mv).astype(np.int32) for r in range(Rr)])
                    try:
                        c0 = oc3(); o, _, ms = gtabu.run(A8, s0, mv, ten(n), tr, np.array([mv], np.int64), threads=256, reps=2, share=True)
                    except RuntimeError as ex:
                        log("hiq_gpu skip", n, s, Rr, f, repr(ex)[:60]); continue
                    es = [eta_c(A, n, s, int(x)) for x in o[:, 0]]
                    w.writerow([n, s, Rr, f, mv, f"{ms.min():.3f}", f"{max(es):.4f}", f"{np.mean(es):.4f}", oc3() - c0])
        log("hiq_gpu", n)

if "hiq_cpu" in SECS:
    pin(2)
    w = W("hiq_cpu", ["N", "seed", "frac", "moves", "time_ms", "eta"])
    for n in HQ:
        for s in SEEDS[:5]:
            A = graph(n, s); A8 = A.astype(np.int8); s0 = rand_spins(n, s); T = CTabu(n, 32 * n + 1)
            for f in (6.4, 16.0, 32.0):
                mv = int(f * n); tr = T.trand(s, mv); t = time.perf_counter(); b, o, _ = T.run(A8, s0, mv, ten(n), tr, np.array([mv], np.int64))
                w.writerow([n, s, f, mv, f"{(time.perf_counter() - t) * 1e3:.3f}", f"{eta_c(A, n, s, b):.4f}"])
        log("hiq_cpu", n)
    unpin()

if "hiq_sb" in SECS:
    import torch
    from sb_fast import SBProblem, eta as sb_eta
    torch.backends.cuda.matmul.allow_tf32 = False
    w = W("hiq_sb", ["N", "seed", "agents", "K", "dt", "time_ms", "eta_mean", "eta_best", "oc3d"])
    for n in HQ:
        dbsb = 0.9 * 2 / math.sqrt(1 + 0.5 * math.sqrt((n - 1) / 2))
        for ag, K in ((32, 832), (32, 1664), (128, 416), (128, 832)):
            try:
                P = SBProblem(n, ag, K, torch.float16, "cuda", variant="bsb", dt=dbsb); P.load(graph(n, SEEDS[0])); P.capture(); P.solve_graph()
            except RuntimeError as ex:
                log("hiq_sb skip", n, ag, K, repr(ex)[:60]); torch.cuda.empty_cache(); continue
            for s in SEEDS[:5]:
                A = graph(n, s); P.load(A); ts = []; c0 = oc3()
                for _ in range(2):
                    t = time.perf_counter(); sp = P.solve_graph(); ts.append((time.perf_counter() - t) * 1e3)
                e = sb_eta(sp, torch.tensor(A, dtype=torch.float64), R[f"g{n}_50_{s}"])
                w.writerow([n, s, ag, K, f"{dbsb:.4f}", f"{min(ts):.3f}", f"{e.mean():.4f}", f"{e.max():.4f}", oc3() - c0])
            del P; torch.cuda.empty_cache()
        log("hiq_sb", n)

if "agents" in SECS:
    import torch
    from sb_fast import SBProblem, eta as sb_eta
    torch.backends.cuda.matmul.allow_tf32 = False
    w = W("agents", ["N", "seed", "agents", "time_ms_med", "eta_mean", "eta_best", "oc3d"])
    for n in (100, 500, 1000, 2000, 3000, 4500):
        for ag in (1, 8, 32, 128, 512, 2048):
            try:
                P = SBProblem(n, ag, 52, torch.float16, "cuda"); P.load(graph(n, SEEDS[0])); P.capture()
                for _ in range(3): P.solve_graph()
            except RuntimeError as ex:
                log("agents skip", n, ag, repr(ex)[:60]); torch.cuda.empty_cache(); continue
            for s in SEEDS[:3]:
                A = graph(n, s); P.load(A); ts = []; c0 = oc3()
                for _ in range(5):
                    t = time.perf_counter(); sp = P.solve_graph(); ts.append((time.perf_counter() - t) * 1e3)
                e = sb_eta(sp, torch.tensor(A, dtype=torch.float64), R[f"g{n}_50_{s}"])
                w.writerow([n, s, ag, f"{st.median(ts):.4f}", f"{e.mean():.4f}", f"{e.max():.4f}", oc3() - c0])
            del P; torch.cuda.empty_cache()
        log("agents", n)

if "tabu6" in SECS:
    import multiprocessing as mp
    def worker(core, n, f, per, q, go):
        pin(core); Ts = CTabu(n, int(f * n) + 1); mv = max(1, int(round(f * n))); cp = np.array([mv], np.int64)
        data = [(graph(n, s).astype(np.int8), rand_spins(n, s), Ts.trand(s, mv)) for s in SEEDS]
        Ts.run(data[0][0], data[0][1], mv, ten(n), data[0][2], cp); q.put("ready"); go.get()
        t = time.perf_counter()
        for i in range(per):
            A8, s0, tr = data[i % len(data)]; Ts.run(A8, s0, mv, ten(n), tr, cp)
        q.put(time.perf_counter() - t)
    w = W("tabu6_long", ["N", "frac", "workers", "solves", "wall_ms", "ms_per_solve", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "mJ_per_solve", "n_samples"])
    nc = min(6, os.cpu_count())
    for n in (100, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500):
        for f in (0.5, 1.0, 2.4):
            per = min(20000, max(20, int(2e9 / (f * n * n))))
            q = mp.Queue(); gos = [mp.Queue() for _ in range(nc)]
            ps = [mp.Process(target=worker, args=(c, n, f, per, q, gos[c])) for c in range(nc)]
            for p in ps: p.start()
            for _ in ps: q.get()
            with Power(warm=0.05) as pm:
                t = time.perf_counter()
                for g in gos: g.put(1)
                for _ in ps: q.get()
                wall = (time.perf_counter() - t) * 1e3
            for p in ps: p.join()
            mps = wall / (nc * per); P0 = pw(pm.result)
            w.writerow([n, f, nc, nc * per, f"{wall:.2f}", f"{mps:.4f}", *(f"{x:.3f}" for x in P0), f"{P0[0] * mps:.4f}", pm.result.get("n_samples", 0)])
        log("tabu6", n)
log("oc3 end", oc3()); print("BENCH4-COMPLETE")
