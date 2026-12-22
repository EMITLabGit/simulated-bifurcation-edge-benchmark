"""Run 6: simulated annealing (SA) on the Jetson, in the same campaign style as the tabu runs.
Usage: python bench_sa.py OUTDIR SECTION        (one section per process; run_sa.sh calls them in order)

Schedule: the paper's tuned schedule, T0 = 0.25 sqrt(N), T1 = 0.1 T0, geometric
(tuning-check/TUNING_REPORT.md: best of 20 schedules; rechecked for the sequential order, see README).
Proposal order (env SA_ORDER, default 1): 1 = sequential sweeps, one temperature per sweep (as run 5a's SA,
reaches a given eta in about half the sweeps); 0 = random site, temperature per step (heuristics.sa, the
paper's x86 SA). sa1 measures both orders; every other section uses SA_ORDER.
Solver: sa6_c.c (C, one core, int8 matrix, int16 fields), sa_gpu.cu (one thread block per chain).
Both reproduce refsa.py (plain reference) step for step; section 'check' proves it on this board.

Sections
  check    self-check: C SA == reference SA (exact), cut recount of returned spins, GPU SA == C SA (exact)
  idle     idle module power (for energy above idle)
  tabu1    control: 1-core C tabu at 0.5N moves, same graphs/starts/timer as run 3 (its times must match run 3)
  sa1      1-core latency at eta ~0.91: sweep ladder, 10 graphs x 3 seeds per size, 5 timed repeats each (+ p99 at 16 sweeps)
  sa1e     1-core energy: back-to-back solves for ~2 s under the power sampler
  sa6      6-core throughput + energy (6 processes pinned to cores 0-5), same as run 3 tabu6
  gsa      GPU SA throughput + energy, B chains per launch (one problem per block), as run 3 gputabu
  tts_sa   long runs: N=1000/2000/4500 x 5 graphs, 30 independent 1-core runs per sweep budget (TTS99, like tts_tabu)
  tts_gsa  long runs on the GPU: best of 16 chains, 10 replays per budget (like tts_gtabu)
  ctl      control: 1-core tabu N/20 at 1.0N and 2.4N on graph 6000, same seeds as run5_tenure_n20 (cuts must match exactly)
Every section writes raw cuts and times; eta / TTS are computed afterwards by ana_sa.py."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, csv, time, math, itertools, statistics as st, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import graph, refs, oc3, rand_spins
from power import Power
from csa import CSA, schedule
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); SEC = sys.argv[2]
SIZES = [int(x) for x in os.environ.get("SB_SIZES", "100,500,1000,1500,2000,2500,3000,3500,4000,4500").split(",")]
SEEDS = list(range(6000, 6000 + int(os.environ.get("SB_NSEEDS", "10"))))
SEEDS5 = SEEDS[:5]; TTSN = [int(x) for x in os.environ.get("TTS_SIZES", "1000,2000,4500").split(",")]
LADDER = [int(x) for x in os.environ.get("SA_LADDER", "1,2,4,6,8,12,16,24,32").split(",")]
TTSL = [int(x) for x in os.environ.get("TTS_LADDER", "16,32,64,128,256,512,1024,2048,4096").split(",")]
ORDER = int(os.environ.get("SA_ORDER", "1"))
GTTSL = [int(x) for x in os.environ.get("TTS_GSA_LADDER", "16,32,64,128,256,512,1024").split(",")]
SMOKE = bool(os.environ.get("SMOKE"))
if SMOKE: SIZES = [100, 1000]; SEEDS = SEEDS[:2]; SEEDS5 = SEEDS5[:2]; TTSN = [1000]; LADDER = [4, 16]; TTSL = [16, 64]; GTTSL = [16, 64]
def log(*a): print(time.strftime("%H:%M:%S"), SEC, *a, flush=True)
def W(name, hdr):
    w = csv.writer(open(f"{OUT}/{name}.csv", "w", newline="", buffering=1), lineterminator="\n"); w.writerow(hdr); return w
def pin(core): os.sched_setaffinity(0, {core})
def unpin(): os.sched_setaffinity(0, set(range(os.cpu_count())))
def pw(r): return r.get("VDD_IN", float("nan")), r.get("VDD_CPU_GPU_CV", float("nan")), r.get("VDD_SOC", float("nan"))
def pct(a, q): return float(np.percentile(np.asarray(a), q))
def sa_seed(s, r): return 1_000_003 * r + s          # RNG stream of run r on graph s
def sa_start(n, s, r): return rand_spins(n, 500_000 + 7919 * r + s)
def cut_np(A, s):                                     # independent recount: edges whose ends differ
    i, j = np.nonzero(np.triu(A, 1)); s = np.asarray(s)
    return int((s[i] != s[j]).sum())
log("start oc3", oc3(), "gpu_freq", open("/sys/class/devfreq/17000000.gpu/cur_freq").read().strip() if os.path.exists("/sys/class/devfreq/17000000.gpu/cur_freq") else "?")

# ------------------------------------------------------------------------------------------------ self-check
if SEC == "check":
    from refsa import refsa
    w = W("check", ["test", "N", "graph", "seed", "sweeps", "order", "solver_cut", "reference_cut", "recount", "same_spins", "result"])
    fails = 0
    def rec(test, n, g, seed, sw, order, a, b, rc, same):
        global fails
        ok = (a == b == rc) and same; fails += not ok
        w.writerow([test, n, g, seed, sw, order, a, b, rc, same, "PASS" if ok else "FAIL"])
    # (a) C SA vs plain reference, small random graphs (reference is O(N) per proposal in pure Python)
    for n in (8, 20, 40, 60, 100):
        for g in range(4):
            rng = np.random.default_rng(100 * n + g); U = np.triu(rng.random((n, n)) < 0.5, 1); A = (U | U.T).astype(np.int8)
            s0 = np.where(rng.random(n) < .5, -1, 1).astype(np.int32)
            for sw in (1, 4, 16):
                for order in (0, 1):
                    T0, T1 = schedule(n); seed = 7 * g + sw
                    b, s, _ = CSA(n, sw).run(A, s0, sw, T0, T1, seed, order); rb, rs = refsa(A.tolist(), s0.tolist(), sw, T0, T1, seed, order)
                    rec("C_vs_reference", n, f"rand{g}", seed, sw, order, int(b), int(rb), cut_np(A, s), list(s) == rs)
    log("C vs reference done")
    # (b) C SA on the benchmark graphs: reported cut == independent recount of the returned spins
    for n in (100, 1000, 2000, 4500):
        if n not in SIZES: continue
        for gs in SEEDS[:2]:
            A = graph(n, gs); A8 = A.astype(np.int8); T0, T1 = schedule(n)
            for order in (0, 1):
                b, s, _ = CSA(n, 16).run(A8, sa_start(n, gs, 0), 16, T0, T1, sa_seed(gs, 0), order)
                rc = cut_np(A, s); rec("C_recount_16sw", n, gs, sa_seed(gs, 0), 16, order, int(b), int(b), rc, True)
    log("recount done")
    # (c) GPU SA vs C SA, same starts and seeds: identical best cut and spins for every chain
    try:
        import gsa
        for n in (100, 1000, 2000, 4500):
            if n not in SIZES: continue
            A = graph(n, SEEDS[0]); A8 = A.astype(np.int8); T0, T1 = schedule(n); B = 4
            s0 = np.stack([sa_start(n, SEEDS[0], r) for r in range(B)]); sd = np.array([sa_seed(SEEDS[0], r) for r in range(B)], np.uint64)
            for th, order in ((64, 1), (256, 1), (128, 0)):
                o, bs, stt, _ = gsa.run(A8[None], s0, 16, T0, T1, sd, threads=th, reps=1, share=True, order=order)
                C = CSA(n, 16)
                for r in range(B):
                    cb, cs, _ = C.run(A8, s0[r], 16, T0, T1, int(sd[r]), order)
                    rec(f"GPU_vs_C_th{th}", n, SEEDS[0], int(sd[r]), 16, order, int(o[r]), int(cb), cut_np(A, bs[r].astype(np.int32)),
                        bool((bs[r].astype(np.int32) == cs).all()))
        log("GPU vs C done")
    except OSError as ex:
        log("GPU check skipped (no libsa_gpu.so):", repr(ex)[:80])
    print(f"SELF-CHECK {'PASS' if fails == 0 else 'FAIL'} ({fails} failures)", flush=True)
    if fails: sys.exit(3)

if SEC == "idle":
    time.sleep(3)
    with Power() as p: time.sleep(10)
    w = W("idle_power", ["when", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "n_samples", "seconds"])
    w.writerow([time.strftime("%H:%M:%S"), *(f"{x:.3f}" for x in pw(p.result)), p.result["n_samples"], 10]); log(p.result)

# ------------------------------------------------------------------------------------------------ eta ~ 0.91
if SEC == "tabu1":      # identical to run 3 bench_full.py tabu1 at frac 0.5 (same start spins, tenure, timer)
    from ctabu import CTabu
    pin(2)
    w = W("tabu1_ctl", ["N", "seed", "frac", "moves", "time_ms_min", "time_ms_med", "cut"])
    for n in SIZES:
        for s in SEEDS:
            A8 = graph(n, s).astype(np.int8); s0 = rand_spins(n, s); mv = max(1, int(round(0.5 * n))); T = CTabu(n, mv + 1)
            tr = T.trand(s, mv); cp = np.array([mv], np.int64); ts = []
            for _ in range(5):
                t = time.perf_counter(); b, _, _ = T.run(A8, s0, mv, max(10, n // 100), tr, cp); ts.append((time.perf_counter() - t) * 1e3)
            w.writerow([n, s, 0.5, mv, f"{min(ts):.4f}", f"{st.median(ts):.4f}", b])
        log(n)
    unpin()

if SEC == "sa1":
    pin(2)
    w = W("sa1", ["N", "seed", "run", "order", "sweeps", "T0", "T1", "time_ms_min", "time_ms_med", "cut", "accepted"])
    wp = W("sa1_p99", ["N", "seed", "sweeps", "reps", "ms_min", "ms_p50", "ms_p90", "ms_p99", "ms_max"])
    for n in SIZES:
        T0, T1 = schedule(n); C = CSA(n, max(LADDER))
        for s in SEEDS:
            A8 = graph(n, s).astype(np.int8)
            C.run(A8, sa_start(n, s, 0), LADDER[0], T0, T1, 1)          # warm caches
            for r, order in itertools.product(range(3), (1, 0)):
                s0 = sa_start(n, s, r)
                for sw in LADDER:
                    ts = []
                    for _ in range(5):
                        t = time.perf_counter(); b, _, stt = C.run(A8, s0, sw, T0, T1, sa_seed(s, r), order); ts.append((time.perf_counter() - t) * 1e3)
                    w.writerow([n, s, r, order, sw, f"{T0:.4f}", f"{T1:.4f}", f"{min(ts):.4f}", f"{st.median(ts):.4f}", b, int(stt[0])])
        s = SEEDS[0]; A8 = graph(n, s).astype(np.int8); s0 = sa_start(n, s, 0); ts = []
        for _ in range(200):
            t = time.perf_counter(); C.run(A8, s0, 16, T0, T1, sa_seed(s, 0), ORDER); ts.append((time.perf_counter() - t) * 1e3)
        wp.writerow([n, s, 16, 200, *(f"{x:.4f}" for x in (min(ts), pct(ts, 50), pct(ts, 90), pct(ts, 99), max(ts)))])
        log(n)
    unpin()

ESW = [int(x) for x in os.environ.get("SA_ENERGY_SWEEPS", "4,6,8,12,16").split(",")] if not SMOKE else [16]
if SEC == "sa1e":
    pin(2)
    w = W("sa1e", ["N", "sweeps", "solves", "wall_ms", "ms_per_solve", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "mJ_per_solve", "mean_cut"])
    for n in SIZES:
        T0, T1 = schedule(n); C = CSA(n, max(ESW)); data = [(graph(n, s).astype(np.int8), s) for s in SEEDS]
        for sw in ESW:
            t = time.perf_counter(); C.run(data[0][0], sa_start(n, data[0][1], 0), sw, T0, T1, 1); est = (time.perf_counter() - t) * 1e3
            reps = max(len(data), int(2000 / max(est, 1e-3))); cuts = []
            with Power(warm=0.05) as pm:
                t = time.perf_counter()
                for k in range(reps):
                    A8, s = data[k % len(data)]; cuts.append(C.run(A8, sa_start(n, s, k), sw, T0, T1, sa_seed(s, k), ORDER)[0])
                wall = (time.perf_counter() - t) * 1e3
            mps = wall / reps; P0 = pw(pm.result)
            w.writerow([n, sw, reps, f"{wall:.2f}", f"{mps:.4f}", *(f"{x:.3f}" for x in P0), f"{P0[0] * mps:.4f}", f"{np.mean(cuts):.1f}"])
        log(n)
    unpin()

if SEC == "sa6":        # same harness as run 3 tabu6: 6 worker processes pinned to cores 0-5, released together
    import multiprocessing as mp
    def worker(core, n, seeds, sw, q, go):
        pin(core); T0, T1 = schedule(n); C = CSA(n, sw)
        G = {s: graph(n, s).astype(np.int8) for s in set(seeds)}          # one copy per distinct graph (memory)
        data = [(G[s], sa_start(n, s, 100 + core * 1000 + k), sa_seed(s, 100 + core * 1000 + k)) for k, s in enumerate(seeds)]
        C.run(data[0][0], data[0][1], sw, T0, T1, data[0][2], ORDER); q.put("ready"); go.get()
        t = time.perf_counter(); cuts = []
        for A8, s0, sd in data: cuts.append(C.run(A8, s0, sw, T0, T1, sd, ORDER)[0])
        q.put((time.perf_counter() - t, float(np.mean(cuts))))
    w = W("sa6", ["N", "sweeps", "workers", "solves", "wall_ms", "ms_per_solve", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "mJ_per_solve", "mean_cut"])
    nc = min(6, os.cpu_count())
    for n in SIZES:
        for sw in ESW:
            T0, T1 = schedule(n); A8 = graph(n, SEEDS[0]).astype(np.int8); C = CSA(n, sw)
            t = time.perf_counter(); C.run(A8, sa_start(n, SEEDS[0], 0), sw, T0, T1, 1); est = (time.perf_counter() - t) * 1e3
            per = max(10, int(2500 / max(est, 1e-3)))
            seeds = [SEEDS[i % len(SEEDS)] for i in range(per)]
            q = mp.Queue(); gos = [mp.Queue() for _ in range(nc)]
            ps = [mp.Process(target=worker, args=(c, n, seeds, sw, q, gos[c])) for c in range(nc)]
            for p in ps: p.start()
            for _ in ps: q.get()
            with Power(warm=0.05) as pm:
                t = time.perf_counter()
                for g in gos: g.put(1)
                res = [q.get() for _ in ps]
                wall = (time.perf_counter() - t) * 1e3
            for p in ps: p.join()
            mps = wall / (nc * per); P0 = pw(pm.result)
            w.writerow([n, sw, nc, nc * per, f"{wall:.2f}", f"{mps:.4f}", *(f"{x:.3f}" for x in P0), f"{P0[0] * mps:.4f}", f"{np.mean([r[1] for r in res]):.1f}"])
        log(n)

GSW = [int(x) for x in os.environ.get("GSA_SWEEPS", "6,8,12").split(",")] if not SMOKE else [8]
if SEC == "gsa":        # as run 3 gputabu: B problems per launch (one per block), best threads, sustained >= 1.5 s under the sampler
    import gsa
    w = W("gsa", ["N", "sweeps", "B", "threads", "kernel_ms_min", "ms_per_solve", "mean_cut", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "mJ_per_solve", "oc3d"])
    for n in SIZES:
        maxB = int(min(512, 1.5e9 / (n * n)))
        Bs = [b for b in (1, 64, 256, 512) if b <= maxB]
        T0, T1 = schedule(n)
        for sw in GSW:
            for B in Bs:
                S = [SEEDS[i % len(SEEDS)] for i in range(B)]
                As = np.stack([graph(n, s).astype(np.int8) for s in S])
                s0 = np.stack([sa_start(n, s, 2000 + i) for i, s in enumerate(S)]); sd = np.array([sa_seed(s, 2000 + i) for i, s in enumerate(S)], np.uint64)
                for th in (64, 128, 256):
                    try:
                        o, _, _, ms = gsa.run(As, s0, sw, T0, T1, sd, threads=th, reps=2, order=ORDER)
                        reps = max(3, int(math.ceil(1500 / max(ms.min(), 1e-3)))); c0 = oc3()
                        with Power(warm=0.1) as pm: o, _, _, ms = gsa.run(As, s0, sw, T0, T1, sd, threads=th, reps=reps, order=ORDER)
                    except RuntimeError as ex:
                        log("skip", n, sw, B, th, repr(ex)[:80]); continue
                    mps = float(np.median(ms)) / B; P0 = pw(pm.result)
                    w.writerow([n, sw, B, th, f"{ms.min():.4f}", f"{mps:.5f}", f"{o.mean():.1f}", *(f"{x:.3f}" for x in P0), f"{P0[0] * mps:.5f}", oc3() - c0])
                del As
        log(n)

# ------------------------------------------------------------------------------------------------ long runs (TTS99)
if SEC == "tts_sa":
    pin(2)
    w = W("tts_sa", ["method", "N", "seed", "sweeps", "run", "time_ms", "cut"])
    for n in TTSN:
        T0, T1 = schedule(n); C = CSA(n, max(TTSL))
        for s in SEEDS5:
            A8 = graph(n, s).astype(np.int8); C.run(A8, sa_start(n, s, 0), TTSL[0], T0, T1, 1)
            for sw in TTSL:
                for r in range(30):
                    s0 = sa_start(n, s, 10_000 + r)
                    t = time.perf_counter(); b, _, _ = C.run(A8, s0, sw, T0, T1, sa_seed(s, 10_000 + r), ORDER)
                    w.writerow([f"sa1_o{ORDER}", n, s, sw, r, f"{(time.perf_counter() - t) * 1e3:.4f}", b])
            log(n, s)
    unpin()

if SEC == "tts_gsa":
    import gsa
    w = W("tts_gsa", ["method", "N", "seed", "sweeps", "run", "time_ms", "cut"])
    for n in TTSN:
        T0, T1 = schedule(n)
        for s in SEEDS5:
            A8 = graph(n, s).astype(np.int8)[None]; R = 16
            for sw in GTTSL:
                for r in range(10):
                    s0 = np.stack([sa_start(n, s, 20_000 + 100 * r + k) for k in range(R)])
                    sd = np.array([sa_seed(s, 20_000 + 100 * r + k) for k in range(R)], np.uint64)
                    try: o, _, _, ms = gsa.run(A8, s0, sw, T0, T1, sd, threads=256, reps=1, share=True, order=ORDER)
                    except RuntimeError as ex: log("skip", n, sw, repr(ex)[:80]); break
                    w.writerow([f"gsa16_o{ORDER}", n, s, sw, r, f"{ms.min():.3f}", int(o.max())])
            log(n, s)

if SEC == "ctl":        # same arguments as run5_tenure_n20 bench_tenure.py tabu_runs (graph 6000, runs 0-29)
    from ctabu import CTabu
    pin(2)
    w = W("ctl_tabu_tN20", ["method", "N", "seed", "frac", "run", "time_ms", "cut"])
    for n in TTSN:
        s = SEEDS5[0]; A8 = graph(n, s).astype(np.int8); fr = (1.0, 2.4); T = CTabu(n, int(max(fr) * n) + 1)
        for f in fr:
            mv = max(1, int(round(f * n))); cp = np.array([mv], np.int64)
            for r in range(30):
                s0 = rand_spins(n, 100003 * r + s); tr = T.trand(7919 * r + s, mv)
                t = time.perf_counter(); b, _, _ = T.run(A8, s0, mv, n // 20, tr, cp)
                w.writerow(["tabu1_tN20", n, s, f, r, f"{(time.perf_counter() - t) * 1e3:.4f}", b])
        log(n)
    unpin()
log("end oc3", oc3()); print("BENCH-SA-SECTION-COMPLETE", SEC, flush=True)
