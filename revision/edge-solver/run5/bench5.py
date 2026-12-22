"""Run 5: follow-up experiments on the Jetson.
  idle     : idle module power (for dynamic energy)
  fused    : fused single-kernel SB (1-bit and int8 matrix) latency, eta, p50/p99, all sizes
  fbatch   : fused SB throughput and energy with P problems per launch
  p99      : tail latency of PyTorch-graph SB and 1-core tabu
  i8mm     : high-quality bSB 32 agents with int8 tensor-core matmul vs FP16
  n60      : N=60 50%-density MaxCut at the CIM chip's metric (cut >= 0.93 x best known), all solvers (M9)
Usage: python bench5.py OUTDIR [sections]"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, csv, time, math, ctypes, statistics as st, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import graph, refs, oc3, rand_spins
from power import Power, RAILS
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SECS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["idle", "fused", "fbatch", "p99", "i8mm", "n60", "idle"]
SIZES = [int(x) for x in os.environ.get("SB_SIZES", "100,500,1000,1500,2000,2500,3000,3500,4000,4500").split(",")]
SEEDS = list(range(6000, 6000 + int(os.environ.get("SB_NSEEDS", "10"))))
R = refs()
def ten(n): return max(10, n // 100)
def W2(A): return int(A.astype(np.int64).sum()) // 4
def eta_c(A, n, s, c): return (c - W2(A)) / (R[f"g{n}_50_{s}"] - W2(A))
def W(name, hdr):
    new = not os.path.exists(f"{OUT}/{name}.csv")
    w = csv.writer(open(f"{OUT}/{name}.csv", "a", newline="", buffering=1))
    if new: w.writerow(hdr)
    return w
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def pin(core): os.sched_setaffinity(0, {core})
def unpin(): os.sched_setaffinity(0, set(range(os.cpu_count())))
def pw(r): return r.get("VDD_IN", float("nan")), r.get("VDD_CPU_GPU_CV", float("nan")), r.get("VDD_SOC", float("nan"))
def pct(a, q): return float(np.percentile(np.asarray(a), q))
log("rails", [r[0] for r in RAILS], "oc3", oc3())
idle_w = [float("nan")]

def do_idle():
    time.sleep(3)
    with Power() as p: time.sleep(10)
    w = W("idle_power", ["when", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "n_samples", "seconds"])
    w.writerow([time.strftime("%H:%M:%S"), *(f"{x:.3f}" for x in pw(p.result)), p.result["n_samples"], 10])
    idle_w[0] = pw(p.result)[0]; log("idle", p.result)

for sec in SECS:
    if sec == "idle": do_idle()

    if sec == "fused":
        from sbf import Fused, cut, pack_ms
        w = W("fused", ["N", "mode", "variant", "K", "dt", "threads", "grid", "seeds", "reps", "ms_min", "ms_p50", "ms_p99", "ms_max",
                        "eta_mean", "eta_min", "eta_max", "pack_ms", "oc3d"])
        for n in SIZES:
            G = {s: graph(n, s) for s in SEEDS}; pk = pack_ms(G[SEEDS[0]])
            dbsb = 0.9 * 2 / math.sqrt(1 + 0.5 * math.sqrt((n - 1) / 2))
            CFG = [(1, "cc", 52, 0.4, 512), (1, "cc", 52, 0.4, 256), (1, "cc", 26, 0.4, 512), (1, "cc", 104, 0.4, 512),
                   (1, "bsb", 104, dbsb, 512), (8, "cc", 52, 0.4, 512), (8, "cc", 52, 0.4, 256)]
            for mode, var, K, dt, th in CFG:
                ts, es, c0, grid = [], [], oc3(), 0
                for s in SEEDS:
                    F = Fused(G[s], mode)
                    ms, sp, _, grid = F.run(K=K, variant=var, dt=dt, threads=th, reps=20, seed=s)
                    ts += list(ms); es.append(eta_c(G[s], n, s, int(cut(G[s], sp[0]))))
                w.writerow([n, mode, var, K, f"{dt:.4f}", th, grid, len(SEEDS), 20, f"{min(ts):.4f}", f"{pct(ts, 50):.4f}", f"{pct(ts, 99):.4f}",
                            f"{max(ts):.4f}", f"{np.mean(es):.4f}", f"{min(es):.4f}", f"{max(es):.4f}", f"{pk:.4f}", oc3() - c0])
            log("fused", n)

    if sec == "fbatch":
        from sbf import Fused, cut
        w = W("fbatch", ["N", "mode", "K", "P", "grid", "solves", "ms_per_launch_p50", "ms_per_solve", "eta_mean",
                         "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "mJ_per_solve", "dyn_mJ_per_solve", "oc3d"])
        for n in SIZES:
            for mode in (1, 8):
                for Pn in (1, 4, 16, 64):
                    if Pn * n * n * (1 / 8 if mode == 1 else 1) > 6e8 or (Pn > 16 and n > 1000): continue
                    S = [SEEDS[i % len(SEEDS)] for i in range(Pn)]
                    try:
                        F = Fused(np.stack([graph(n, s) for s in S]), mode)
                        ms, _, _, grid = F.run(K=52, reps=5, spins=False)
                        c0 = oc3()
                        with Power(warm=0.2) as pm:
                            ms, sp, nr, grid = F.run(K=52, reps=5, sustain=2.0, spins=True)
                        es = [eta_c(graph(n, S[i]), n, S[i], int(cut(graph(n, S[i]), sp[i]))) for i in range(min(Pn, 10))]
                        P0 = pw(pm.result); per = pct(ms, 50) / Pn
                        w.writerow([n, mode, 52, Pn, grid, nr * Pn, f"{pct(ms, 50):.4f}", f"{per:.5f}", f"{np.mean(es):.4f}",
                                    *(f"{x:.3f}" for x in P0), f"{P0[0] * per:.5f}", f"{(P0[0] - idle_w[0]) * per:.5f}", oc3() - c0])
                        del F
                    except RuntimeError as ex:
                        log("fbatch skip", n, mode, Pn, repr(ex)[:80])
            log("fbatch", n)

    if sec == "p99":
        import torch
        from sb_fast import SBProblem
        from ctabu import CTabu
        torch.backends.cuda.matmul.allow_tf32 = False
        w = W("p99", ["method", "N", "seed", "reps", "ms_min", "ms_p50", "ms_p90", "ms_p99", "ms_max"])
        for n in (1000, 2000, 4500):
            s = SEEDS[0]; A = graph(n, s)
            P = SBProblem(n, 1, 52, torch.float16, "cuda", variant="cc", dt=0.4); P.load(A); P.capture()
            for _ in range(5): P.solve_graph()
            ts = []
            for _ in range(200):
                t = time.perf_counter(); P.solve_graph(); ts.append((time.perf_counter() - t) * 1e3)
            w.writerow(["sb_graph_fp16_K52", n, s, 200, *(f"{x:.4f}" for x in (min(ts), pct(ts, 50), pct(ts, 90), pct(ts, 99), max(ts)))])
            del P; torch.cuda.empty_cache()
            pin(2); A8 = A.astype(np.int8); s0 = rand_spins(n, s); mv = n // 2; T = CTabu(n, mv + 1); tr = T.trand(s, mv); cp = np.array([mv], np.int64)
            T.run(A8, s0, mv, ten(n), tr, cp); ts = []
            for _ in range(200):
                t = time.perf_counter(); T.run(A8, s0, mv, ten(n), tr, cp); ts.append((time.perf_counter() - t) * 1e3)
            unpin()
            w.writerow(["tabu1_0.5N", n, s, 200, *(f"{x:.4f}" for x in (min(ts), pct(ts, 50), pct(ts, 90), pct(ts, 99), max(ts)))])
            log("p99", n)

    if sec == "i8mm":
        import torch
        from sb_fast import SBProblem, eta as sb_eta
        from sb_i8 import SBInt8
        w = W("i8mm", ["N", "impl", "agents", "K", "dt", "seed", "ms_min", "ms_p50", "eta_mean", "eta_best", "oc3d"])
        for n in (1000, 2000, 3000, 4500):
            dbsb = 0.9 * 2 / math.sqrt(1 + 0.5 * math.sqrt((n - 1) / 2))
            for impl in ("fp16", "int8tc"):
                for K in (416, 832):
                    try:
                        if impl == "fp16": P = SBProblem(n, 32, K, torch.float16, "cuda", variant="bsb", dt=dbsb)
                        else: P = SBInt8(n, 32, K, variant="bsb", dt=dbsb)
                        P.load(graph(n, SEEDS[0])); P.capture()
                        for s in SEEDS[:5]:
                            A = graph(n, s); P.load(A); ts = []; c0 = oc3()
                            for rep in range(3):
                                t = time.perf_counter(); sp = P.solve_graph(); ts.append((time.perf_counter() - t) * 1e3)
                                if rep == 0: e = sb_eta(sp, torch.tensor(A, dtype=torch.float64), R[f"g{n}_50_{s}"])
                            w.writerow([n, impl, 32, K, f"{dbsb:.4f}", s, f"{min(ts):.3f}", f"{pct(ts, 50):.3f}", f"{e.mean():.4f}", f"{e.max():.4f}", oc3() - c0])
                        del P; torch.cuda.empty_cache()
                    except Exception as ex:
                        log("i8mm skip", n, impl, K, repr(ex)[:160]); torch.cuda.empty_cache()
            log("i8mm", n)

    if sec == "n60":
        import gtabu
        from sbf import Fused, cut
        import json
        J = json.load(open(os.path.join(HERE, "g60_ref.json"))); ref = np.array(J["ref"], np.int64)
        As = np.zeros((100, 60, 60), np.uint8)
        for g in range(100):
            U = np.triu(np.random.default_rng(60000 + g).random((60, 60)) < 0.5, 1); As[g] = U | U.T
        assert (As.reshape(100, -1).sum(1) // 2).tolist() == J["edges"], "N=60 graphs differ from the reference set"
        Gn, n = As.shape[0], As.shape[1]; thr = 0.93 * ref
        w = W("n60", ["method", "budget", "param", "solves", "ns_per_solve", "succ_093", "ratio_mean", "ratio_min",
                      "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "uJ_per_solve", "dyn_uJ_per_solve", "oc3d"])
        # (a) tabu, one Arm core, C loop (no Python overhead)
        L = ctypes.CDLL(os.path.join(HERE, "libt60.so")); L.tabu_batch.restype = ctypes.c_double
        Pp = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        A8 = np.ascontiguousarray(As.astype(np.int8)); pin(2)
        for mv in (5, 10, 20, 30, 60, 120):
            reps = 200; k = reps * Gn
            s0 = np.where(np.random.default_rng(mv).random((k, n)) < .5, -1, 1).astype(np.int32)
            tr = np.random.default_rng(mv + 1).integers(0, 10, (k, mv)).astype(np.int32); bo = np.zeros(k, np.int64)
            L.tabu_batch(Pp(A8), Gn, n, Pp(s0), 2, mv, 10, Pp(tr), Pp(bo))
            ns = L.tabu_batch(Pp(A8), Gn, n, Pp(s0), reps, mv, 10, Pp(tr), Pp(bo))
            c0 = oc3(); nss = []
            with Power(warm=0.2) as pm:
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < 2.0: nss.append(L.tabu_batch(Pp(A8), Gn, n, Pp(s0), reps, mv, 10, Pp(tr), Pp(bo)))
            ns2 = min(nss)
            ratio = bo.reshape(reps, Gn) / ref[None]; P0 = pw(pm.result); nsx = min(ns, ns2)
            w.writerow(["tabu_1core", f"{mv} moves", "", k, f"{nsx:.1f}", f"{(bo.reshape(reps, Gn) >= thr[None]).mean():.4f}",
                        f"{ratio.mean():.4f}", f"{ratio.min():.4f}", *(f"{x:.3f}" for x in P0), f"{P0[0] * nsx / 1e3:.4f}",
                        f"{(P0[0] - idle_w[0]) * nsx / 1e3:.4f}", oc3() - c0])
            log("n60 tabu", mv, ns, ns2)
        unpin()
        # (b) GPU tabu, one block per chain
        B = Gn * 41
        Ab = np.ascontiguousarray(np.repeat(A8, 41, axis=0)); gidx = np.repeat(np.arange(Gn), 41)
        for mv in (10, 20, 30, 60):
            s0 = np.where(np.random.default_rng(mv).random((B, n)) < .5, -1, 1).astype(np.int32)
            tr = np.random.default_rng(mv + 1).integers(0, 10, (B, mv)).astype(np.int32); cp = np.array([mv], np.int64)
            for th in (64, 128):
                o, _, ms = gtabu.run(Ab, s0, mv, 10, tr, cp, threads=th, reps=3)
                reps = max(5, int(2000 / max(ms.min(), 1e-3))); c0 = oc3()
                with Power(warm=0.2) as pm: o, _, ms = gtabu.run(Ab, s0, mv, 10, tr, cp, threads=th, reps=reps)
                ratio = o[:, 0] / ref[gidx]; nsx = float(np.median(ms)) * 1e6 / B; P0 = pw(pm.result)
                w.writerow(["gpu_tabu", f"{mv} moves", f"threads={th}", B, f"{nsx:.1f}", f"{(o[:, 0] >= thr[gidx]).mean():.4f}",
                            f"{ratio.mean():.4f}", f"{ratio.min():.4f}", *(f"{x:.3f}" for x in P0), f"{P0[0] * nsx / 1e3:.4f}",
                            f"{(P0[0] - idle_w[0]) * nsx / 1e3:.4f}", oc3() - c0])
        log("n60 gputabu")
        # (c) fused SB (1-bit), P problems per launch
        for Pn in (1, 4100):
            idx = np.arange(Pn) % Gn; F = Fused(As[idx], 1)
            for K in (10, 20, 30, 52, 104):
                ms, sp, _, grid = F.run(K=K, reps=5, seed=K, threads=128)
                c0 = oc3()
                with Power(warm=0.2) as pm: ms, sp, nr, grid = F.run(K=K, reps=5, sustain=2.0, seed=K, threads=128)
                cuts = np.array([cut(As[idx[i]], sp[i]) for i in range(Pn)]); ratio = cuts / ref[idx]
                nsx = pct(ms, 50) * 1e6 / Pn; P0 = pw(pm.result)
                w.writerow(["sb_fused_1bit", f"K={K}", f"P={Pn},grid={grid}", Pn, f"{nsx:.1f}", f"{(cuts >= thr[idx]).mean():.4f}",
                            f"{ratio.mean():.4f}", f"{ratio.min():.4f}", *(f"{x:.3f}" for x in P0), f"{P0[0] * nsx / 1e3:.4f}",
                            f"{(P0[0] - idle_w[0]) * nsx / 1e3:.4f}", oc3() - c0])
            del F
        log("n60 sb")
log("oc3 end", oc3()); print("BENCH5-COMPLETE")
