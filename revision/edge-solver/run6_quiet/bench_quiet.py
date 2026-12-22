"""Quiet-board control: re-time the GPU results that were measured with the desktop running.
Usage: python bench_quiet.py OUTDIR SECTION     SECTION = idle | gputabu | fused | fbatch
gputabu: byte-for-byte the run 3 bench_full.py 'gputabu' section (same graphs, starts, tenure arrays, B, threads, reps rule).
fused / fbatch: the run 5c bench5.py 'fused' (paper config: 1-bit, cc, K=52, dt 0.4, 512 threads) and 'fbatch' (1-bit) sections.
Sizes: env SB_SIZES (default 1000,2000,3000,4500). Compare with ana_quiet.py against run 3 / run 5c."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, csv, time, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import graph, refs, oc3, rand_spins
from power import Power
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); SEC = sys.argv[2]
SIZES = [int(x) for x in os.environ.get("SB_SIZES", "1000,2000,3000,4500").split(",")]
SEEDS = list(range(6000, 6010)); R = refs()
def ten(n): return max(10, n // 100)
def W2(A): return int(A.astype(np.int64).sum()) // 4
def eta_c(A, n, s, c): return (c - W2(A)) / (R[f"g{n}_50_{s}"] - W2(A))
def W(name, hdr):
    w = csv.writer(open(f"{OUT}/{name}.csv", "w", newline="", buffering=1)); w.writerow(hdr); return w
def pw(r): return r.get("VDD_IN", float("nan")), r.get("VDD_CPU_GPU_CV", float("nan")), r.get("VDD_SOC", float("nan"))
def pct(a, q): return float(np.percentile(np.asarray(a), q))
def log(*a): print(time.strftime("%H:%M:%S"), SEC, *a, flush=True)
log("start oc3", oc3())

if SEC == "idle":
    time.sleep(3)
    with Power() as p: time.sleep(10)
    W("idle_power", ["VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "n"]).writerow([*(f"{x:.3f}" for x in pw(p.result)), p.result["n_samples"]])

if SEC == "gputabu":     # copied from run 3 bench_full.py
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
        log(n)

if SEC == "fused":       # run 5c 'fused', paper configuration only
    from sbf import Fused, cut
    w = W("fused", ["N", "mode", "variant", "K", "dt", "threads", "grid", "seeds", "reps", "ms_min", "ms_p50", "ms_p99", "ms_max", "eta_mean", "oc3d"])
    for n in SIZES:
        G = {s: graph(n, s) for s in SEEDS}; ts, es, c0, grid = [], [], oc3(), 0
        for s in SEEDS:
            F = Fused(G[s], 1); ms, sp, _, grid = F.run(K=52, variant="cc", dt=0.4, threads=512, reps=20, seed=s)
            ts += list(ms); es.append(eta_c(G[s], n, s, int(cut(G[s], sp[0]))))
        w.writerow([n, 1, "cc", 52, "0.4000", 512, grid, len(SEEDS), 20, f"{min(ts):.4f}", f"{pct(ts, 50):.4f}", f"{pct(ts, 99):.4f}", f"{max(ts):.4f}", f"{np.mean(es):.4f}", oc3() - c0])
        log(n)

if SEC == "fbatch":      # run 5c 'fbatch', 1-bit mode
    from sbf import Fused, cut
    w = W("fbatch", ["N", "mode", "K", "P", "grid", "solves", "ms_per_launch_p50", "ms_per_solve", "eta_mean", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "mJ_per_solve", "oc3d"])
    for n in SIZES:
        for Pn in (1, 4, 16, 64):
            if Pn * n * n / 8 > 6e8 or (Pn > 16 and n > 1000): continue
            S = [SEEDS[i % len(SEEDS)] for i in range(Pn)]
            try:
                F = Fused(np.stack([graph(n, s) for s in S]), 1)
                F.run(K=52, reps=5, spins=False); c0 = oc3()
                with Power(warm=0.2) as pm: ms, sp, nr, grid = F.run(K=52, reps=5, sustain=2.0, spins=True)
                es = [eta_c(graph(n, S[i]), n, S[i], int(cut(graph(n, S[i]), sp[i]))) for i in range(min(Pn, 10))]
                P0 = pw(pm.result); per = pct(ms, 50) / Pn
                w.writerow([n, 1, 52, Pn, grid, nr * Pn, f"{pct(ms, 50):.4f}", f"{per:.5f}", f"{np.mean(es):.4f}", *(f"{x:.3f}" for x in P0), f"{P0[0] * per:.5f}", oc3() - c0])
                del F
            except RuntimeError as ex: log("skip", n, Pn, repr(ex)[:80])
        log(n)
log("end oc3", oc3()); print("QUIET-SECTION-COMPLETE", SEC, flush=True)
