"""Run 3: paper-grade head-to-head on the Jetson, all sizes, single session, with module power.
Usage: python bench_full.py OUTDIR [sections]   sections: idle,sb,tabu1,tabu6,gputabu,sbbatch (default all)
Needs (same dir): common.py ctabu.py gtabu.py sb_fast.py power.py libtabu.so libtabu_gpu.so"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, csv, time, math, statistics as st, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import graph, refs, oc3, rand_spins
from ctabu import CTabu
from power import Power, read as pread, RAILS
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SECS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["idle", "sb", "tabu1", "tabu6", "gputabu", "sbbatch"]
SIZES = [int(x) for x in os.environ.get("SB_SIZES", "100,500,1000,1500,2000,2500,3000,3500,4000,4500").split(",")]
SEEDS = list(range(6000, 6000 + int(os.environ.get("SB_NSEEDS", "10"))))
R = refs()
def ten(n): return max(10, n // 100)
def W2(A): return int(A.astype(np.int64).sum()) // 4
def eta_c(A, n, s, c): return (c - W2(A)) / (R[f"g{n}_50_{s}"] - W2(A))
def W(name, hdr):
    w = csv.writer(open(f"{OUT}/{name}.csv", "w", newline="", buffering=1)); w.writerow(hdr); return w
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def pin(core): os.sched_setaffinity(0, {core})
def unpin(): os.sched_setaffinity(0, set(range(os.cpu_count())))
PK = "VDD_IN"
def pw(r): return r.get(PK, float("nan")), r.get("VDD_CPU_GPU_CV", float("nan")), r.get("VDD_SOC", float("nan"))
log("rails", [r[0] for r in RAILS], "oc3", oc3())
FR = [0.1, 0.25, 0.5, 0.75, 1.0, 1.6, 2.4, 4.0, 6.4]

if "idle" in SECS:
    time.sleep(3)
    with Power() as p: time.sleep(8)
    w = W("idle_power", ["VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "n"]); w.writerow([*(f"{x:.3f}" for x in pw(p.result)), p.result["n_samples"]])
    log("idle", p.result)

if "sb" in SECS:
    import torch
    from sb_fast import SBProblem, eta as sb_eta
    torch.backends.cuda.matmul.allow_tf32 = False
    w = W("sb_latency", ["cfg", "variant", "dtype", "agents", "K", "dt", "N", "seed", "time_ms_min", "time_ms_med", "eta_mean", "eta_best", "oc3d"])
    for n in SIZES:
        G = {s: graph(n, s) for s in SEEDS}; A64 = {s: torch.tensor(G[s], dtype=torch.float64) for s in SEEDS}
        dbsb = 0.9 * 2 / math.sqrt(1 + 0.5 * math.sqrt((n - 1) / 2))
        CFG = [("cc_fp16_1", "cc", torch.float16, 1, 52, 0.4), ("cc_fp32_1", "cc", torch.float32, 1, 52, 0.4),
               ("cc_fp16_32", "cc", torch.float16, 32, 52, 0.4),
               ("bsb_fp16_1_K104", "bsb", torch.float16, 1, 104, dbsb), ("bsb_fp16_32_K104", "bsb", torch.float16, 32, 104, dbsb),
               ("bsb_fp16_32_K208", "bsb", torch.float16, 32, 208, dbsb), ("bsb_fp16_32_K416", "bsb", torch.float16, 32, 416, dbsb)]
        for name, var, dt, ag, K, step in CFG:
            P = SBProblem(n, ag, K, dt, "cuda", variant=var, dt=step); P.load(G[SEEDS[0]]); P.capture()
            for _ in range(3): P.solve_graph()
            for s in SEEDS:
                P.load(G[s]); ts = []; c0 = oc3()
                for rep in range(5):
                    t = time.perf_counter(); sp = P.solve_graph(); ts.append((time.perf_counter() - t) * 1e3)
                    if rep == 0: e = sb_eta(sp, A64[s], R[f"g{n}_50_{s}"])
                w.writerow([name, var, str(dt).split(".")[-1], ag, K, f"{step:.4f}", n, s, f"{min(ts):.4f}", f"{st.median(ts):.4f}",
                            f"{e.mean():.4f}", f"{e.max():.4f}", oc3() - c0])
            del P; torch.cuda.empty_cache()
        log("sb", n)

if "tabu1" in SECS:
    pin(2)
    w = W("tabu1", ["N", "seed", "frac", "moves", "time_ms_min", "time_ms_med", "eta"])
    for n in SIZES:
        for s in SEEDS:
            A = graph(n, s); A8 = A.astype(np.int8); s0 = rand_spins(n, s); T = CTabu(n, int(6.4 * n) + 1)
            for f in FR:
                mv = max(1, int(round(f * n))); tr = T.trand(s, mv); cp = np.array([mv], np.int64); ts = []
                for _ in range(5):
                    t = time.perf_counter(); b, o, _ = T.run(A8, s0, mv, ten(n), tr, cp); ts.append((time.perf_counter() - t) * 1e3)
                w.writerow([n, s, f, mv, f"{min(ts):.4f}", f"{st.median(ts):.4f}", f"{eta_c(A, n, s, b):.4f}"])
        log("tabu1", n)
    unpin()

if "tabu6" in SECS:
    import multiprocessing as mp
    def worker(core, n, seeds, f, q, go):
        pin(core); Ts = CTabu(n, int(f * n) + 1); mv = max(1, int(round(f * n))); cp = np.array([mv], np.int64)
        data = [(graph(n, s).astype(np.int8), rand_spins(n, s), Ts.trand(s, mv)) for s in seeds]
        Ts.run(data[0][0], data[0][1], mv, ten(n), data[0][2], cp); q.put("ready"); go.get()
        t = time.perf_counter()
        for A8, s0, tr in data: Ts.run(A8, s0, mv, ten(n), tr, cp)
        q.put(time.perf_counter() - t)
    w = W("tabu6", ["N", "frac", "workers", "solves", "wall_ms", "ms_per_solve", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "mJ_per_solve"])
    nc = min(6, os.cpu_count())
    for n in SIZES:
        for f in (0.5, 1.0, 2.4):
            per = max(10, int(1.5e8 / (f * n * n)))
            seeds = [SEEDS[i % len(SEEDS)] for i in range(per)]
            q = mp.Queue(); gos = [mp.Queue() for _ in range(nc)]
            ps = [mp.Process(target=worker, args=(c, n, seeds, f, q, gos[c])) for c in range(nc)]
            for p in ps: p.start()
            for _ in ps: q.get()
            with Power(warm=0.05) as pm:
                t = time.perf_counter()
                for g in gos: g.put(1)
                for _ in ps: q.get()
                wall = (time.perf_counter() - t) * 1e3
            for p in ps: p.join()
            mps = wall / (nc * per); P0 = pw(pm.result)
            w.writerow([n, f, nc, nc * per, f"{wall:.2f}", f"{mps:.4f}", *(f"{x:.3f}" for x in P0), f"{P0[0] * mps:.4f}"])
        log("tabu6", n)

if "gputabu" in SECS:
    import gtabu
    w = W("gputabu", ["N", "frac", "B", "threads", "kernel_ms_min", "ms_per_solve", "eta_mean", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "mJ_per_solve", "oc3d"])
    for n in SIZES:
        maxB = int(min(512, 1.5e9 / (n * n)))
        Bs = [b for b in (1, 32, 64, 128, 256, 512) if b <= maxB]
        for f in (0.5, 1.0, 2.4):
            mv = max(1, int(round(f * n))); cp = np.array([mv], np.int64)
            for B in Bs:
                S = [SEEDS[i % len(SEEDS)] for i in range(B)]
                As = np.stack([graph(n, s).astype(np.int8) for s in S])
                s0 = np.stack([rand_spins(n, 1000 * i + s) for i, s in enumerate(S)])
                tr = np.stack([np.random.default_rng(i).integers(0, 10, mv).astype(np.int32) for i in range(B)])
                for th in (128, 256, 512):
                    o, _, ms = gtabu.run(As, s0, mv, ten(n), tr, cp, threads=th, reps=2)
                    reps = max(3, int(math.ceil(1500 / max(ms.min(), 1e-3))))
                    c0 = oc3()
                    with Power(warm=0.1) as pm:
                        o, _, ms = gtabu.run(As, s0, mv, ten(n), tr, cp, threads=th, reps=reps)
                    e = np.mean([eta_c(As[i], n, S[i], int(o[i, 0])) for i in range(B)])
                    mps = float(np.median(ms)) / B; P0 = pw(pm.result)
                    w.writerow([n, f, B, th, f"{ms.min():.4f}", f"{mps:.5f}", f"{e:.4f}", *(f"{x:.3f}" for x in P0), f"{P0[0] * mps:.5f}", oc3() - c0])
                del As
        log("gputabu", n)

if "sbbatch" in SECS:
    import torch
    from sb_fast import SBProblem, eta as sb_eta
    w = W("sbbatch", ["N", "P", "batch_ms", "ms_per_solve", "eta_mean", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "mJ_per_solve", "oc3d"])
    for n in SIZES:
        for Pn in (1, 2, 4, 8, 16):
            if Pn * n * n * 6 > 2.5e9: continue
            try:
                Gs = [graph(n, SEEDS[i % len(SEEDS)]) for i in range(Pn)]
                P = SBProblem(n, 1, 52, torch.float16, "cuda", P=Pn); P.load(Gs if Pn > 1 else Gs[0]); P.capture()
                for _ in range(3): P.solve_graph()
                t = time.perf_counter(); P.solve_graph(); est = (time.perf_counter() - t) * 1e3
                reps = max(5, int(1500 / max(est, 1e-3))); c0 = oc3(); ts = []
                with Power(warm=0.1) as pm:
                    for _ in range(reps):
                        t = time.perf_counter(); sp = P.solve_graph(); ts.append((time.perf_counter() - t) * 1e3)
                spc = sp.to("cpu", torch.float64)
                es = []
                for i in range(Pn):
                    A64 = torch.tensor(Gs[i], dtype=torch.float64); si = spc[i] if Pn > 1 else spc
                    es.append(float(sb_eta(si, A64, R[f"g{n}_50_{SEEDS[i % len(SEEDS)]}"]).mean()))
                bm = st.median(ts); P0 = pw(pm.result)
                w.writerow([n, Pn, f"{bm:.4f}", f"{bm / Pn:.4f}", f"{np.mean(es):.4f}", *(f"{x:.3f}" for x in P0), f"{P0[0] * bm / Pn:.4f}", oc3() - c0])
                del P; torch.cuda.empty_cache()
            except RuntimeError as ex:
                log("sbbatch skip", n, Pn, repr(ex)[:80]); torch.cuda.empty_cache()
        log("sbbatch", n)
log("oc3 end", oc3()); print("BENCH-FULL-COMPLETE")
