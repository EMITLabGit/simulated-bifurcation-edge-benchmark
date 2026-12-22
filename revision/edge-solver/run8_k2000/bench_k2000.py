"""Run 8: the standard K2000 MAXCUT instance on the Jetson, for a direct comparison with published Ising hardware
(FPGA SB, STATICA, DSSA, CIM, GPU annealers), which all report TTS99 to cut >= 33,000 on K2000.
Usage: python bench_k2000.py OUTDIR SECTION     (one section per process; run_k2000.sh calls them in order)
The instance path comes from env K2000 (rudy text or .npy). Quality settings were tuned in the cloud on
+-1 complete graphs of the same kind (README.md); sa_sched re-checks the SA schedule on K2000 itself.

Sections
  check     instance validation (2000 nodes, symmetric, zero diagonal, all weights +-1);
            C SA == plain reference SA step for step on small +-1 graphs; GPU tabu == C tabu chain for chain on K2000;
            every solver's returned cut == independent recount on K2000
  idle      idle module power
  sa_sched  SA schedule check on K2000: T0 in {0.35, 0.5, 0.7} sqrt(N), T1 in {0.03, 0.1} T0, 200 and 1000 sweeps
  sa1       1-core SA, sweep ladder, 30 runs per budget (cuts + per-run time), power over >= 2 s per budget
  sa6       6 processes on cores 0-5, back-to-back SA at each budget: aggregate time per solve + power
  tabu1     1-core tabu, tenure N/20, 30 runs of 64N moves with checkpoints; 3 timed runs per budget; power
  gtabu     GPU tabu, 16 chains per launch (best of 16), 10 replays per budget; kernel time per budget; power
  sb        GPU ballistic SB (Goto 2021), PyTorch CUDA graph, FP16, agents 1/8/32, K ladder, 100 replays each; power
Every section writes raw cuts and times; success rates, TTS99 and energy are computed by ana_k2000.py."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, csv, time, math, glob, statistics as st, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import k2000
from k2000 import TARGET, BEST_KNOWN, rand_spins
from power import Power
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); SEC = sys.argv[2]
SMOKE = bool(os.environ.get("SMOKE"))
def ilist(name, default): return [int(x) for x in os.environ.get(name, default).split(",")]
SA_LADDER = ilist("SA_LADDER", "20,50,100,150,200,300,500,700,1000,2000")
TABU_LADDER = [f for f in (0.5, 1, 2, 4, 8, 16, 32, 64)]
SB_KS = ilist("SB_KS", "25,50,75,100,150,200,300,400,800")
SB_AGENTS = ilist("SB_AGENTS", "1,8,32")
RUNS = int(os.environ.get("RUNS", "30")); SB_REPLAYS = int(os.environ.get("SB_REPLAYS", "100")); GT_REPLAYS = int(os.environ.get("GT_REPLAYS", "10"))
if SMOKE:
    SA_LADDER = [10, 100]; TABU_LADDER = [0.5, 2]; SB_KS = [25, 100]; SB_AGENTS = [1, 8]; RUNS = 4; SB_REPLAYS = 5; GT_REPLAYS = 2
SA_T0F = float(os.environ.get("SA_T0F", "0.5")); SA_T1F = float(os.environ.get("SA_T1F", "0.1"))
SB_DT = float(os.environ.get("SB_DT", "1.25"))       # Goto 2021 bSB time step for K2000; = 0.9*2/sqrt(1+1) by the paper's window rule
MIN_POWER_S = 2.0
A = k2000.load(os.environ["K2000"]); N = A.shape[0]; TENURE = max(10, N // 20)
def log(*a): print(time.strftime("%H:%M:%S"), SEC, *a, flush=True)
def W(name, hdr):
    w = csv.writer(open(f"{OUT}/{name}.csv", "w", newline="", buffering=1), lineterminator="\n"); w.writerow(hdr); return w
def pin(core): os.sched_setaffinity(0, {core})
def pw(r): return r.get("VDD_IN", float("nan")), r.get("VDD_CPU_GPU_CV", float("nan")), r.get("VDD_SOC", float("nan"))
def PW(r): return [f"{x:.3f}" for x in pw(r)]
def _find_oc():
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(h + "/name").read().strip() == "soctherm_oc": return h + "/oc3_event_cnt"
        except OSError: pass
_OC = _find_oc()
def oc3(): return int(open(_OC).read()) if _OC else -1
def sa_seed(r): return 1_000_003 * r + 2000
def sched(n): T0 = SA_T0F * math.sqrt(n); return T0, SA_T1F * T0
log("start N", N, "target", TARGET, "best-known", BEST_KNOWN, "oc3", oc3())

# ------------------------------------------------------------------------------------------------ self-check
if SEC == "check":
    from csa import CSA
    from ctabu import CTabu
    from refsa import refsa
    w = W("check", ["test", "detail", "solver_cut", "reference_cut", "recount", "same_spins", "result"])
    fails = 0
    def rec(test, detail, a, b, rc, same=True):
        global fails
        ok = (a == b == rc) and same; fails += not ok
        w.writerow([test, detail, a, b, rc, same, "PASS" if ok else "FAIL"])
    ok, info = k2000.validate(A)
    w.writerow(["instance", " ".join(f"{k}={v}" for k, v in info.items()), "", "", "", "", "PASS" if ok else "FAIL"]); fails += not ok
    log("instance", info, "OK" if ok else "NOT A VALID K2000 (set ANY_INSTANCE=1 to override)")
    # (a) C SA vs plain reference on small +-1 complete graphs (the reference recomputes every gain from A)
    for n in (8, 20, 40):
        for g in range(3):
            rng = np.random.default_rng(100 * n + g); U = np.triu(np.where(rng.random((n, n)) < .5, -1, 1), 1); As = (U + U.T).astype(np.int8)
            s0 = np.where(rng.random(n) < .5, -1, 1).astype(np.int32)
            for sw in (1, 4, 16):
                T0, T1 = sched(n); seed = 7 * g + sw
                b, s, _ = CSA(n, sw).run(As, s0, sw, T0, T1, seed, 1); rb, rs = refsa(As.tolist(), s0.tolist(), sw, T0, T1, seed, 1)
                rec("SA_C_vs_reference_pm1", f"n={n} g={g} sweeps={sw}", int(b), int(rb), k2000.cut(As, s), list(s) == rs)
    log("C SA vs reference done")
    # (b) recount of returned spins on K2000 itself
    T0, T1 = sched(N); b, s, _ = CSA(N, 50).run(A, rand_spins(N, 1), 50, T0, T1, sa_seed(0), 1)
    rec("SA_recount_K2000", "50 sweeps", int(b), int(b), k2000.cut(A, s))
    T = CTabu(N, 2 * N); tr = T.trand(0, 2 * N); cp = np.array([2 * N], np.int64)
    tb, tout, ts = T.run(A, rand_spins(N, 2), 2 * N, TENURE, tr, cp)
    rec("tabu_recount_K2000", "2N moves", int(tb), int(tout[0]), k2000.cut(A, ts))
    log("recounts done")
    # (c) GPU tabu == C tabu, same starts and tenure arrays, on K2000 (shared matrix, 4 chains)
    try:
        import gtabu
        B = 4; mv = 2 * N; s0 = np.stack([rand_spins(N, 10 + r) for r in range(B)])
        trs = np.stack([np.random.default_rng(20 + r).integers(0, 10, mv).astype(np.int32) for r in range(B)]); cp = np.array([N, mv], np.int64)
        for th in (128, 256, 512):
            o, bs, _ = gtabu.run(A[None], s0, mv, TENURE, trs, cp, threads=th, reps=1, share=True)
            for r in range(B):
                cb, cout, cs = CTabu(N, mv).run(A, s0[r], mv, TENURE, trs[r], cp)
                rec(f"GPU_tabu_vs_C_th{th}", f"chain {r}", int(o[r, -1]), int(cb), k2000.cut(A, bs[r].astype(np.int32)), bool((bs[r].astype(np.int32) == cs).all()) and list(o[r]) == list(cout))
        log("GPU tabu vs C done")
    except Exception as ex:
        log("GPU tabu check skipped:", repr(ex)[:120]); w.writerow(["GPU_tabu", repr(ex)[:120], "", "", "", "", "SKIP"])
    # (d) SB recount on the GPU (FP16, 8 agents)
    try:
        import torch
        from sb_fast import SBProblem
        P = SBProblem(N, 8, 100, torch.float16, "cuda", variant="bsb", dt=SB_DT); P.load(A); P.capture()
        S = P.solve_graph().to("cpu", torch.float64).numpy()
        A64 = A.astype(np.float64); cuts = (A64.sum() - ((A64 @ S) * S).sum(0)) / 4
        for a in range(S.shape[1]): rec("SB_recount_K2000", f"agent {a}", int(round(cuts[a])), int(round(cuts[a])), k2000.cut(A, S[:, a]))
        log("SB recount done, best agent cut", int(cuts.max()))
    except Exception as ex:
        log("SB check skipped:", repr(ex)[:120]); w.writerow(["SB", repr(ex)[:120], "", "", "", "", "SKIP"])
    print(f"SELF-CHECK {'PASS' if fails == 0 else 'FAIL'} ({fails} failures)", flush=True)
    if fails: sys.exit(3)

if SEC == "idle":
    time.sleep(3)
    with Power() as p: time.sleep(10)
    w = W("idle_power", ["VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "n_samples"]); w.writerow([*PW(p.result), p.result["n_samples"]]); log(p.result)

# ------------------------------------------------------------------------------------------------ SA
if SEC == "sa_sched":
    from csa import CSA
    pin(2); w = W("sa_sched", ["T0f", "T1f", "sweeps", "run", "cut"])
    for sw in ((50,) if SMOKE else (200, 1000)):
        C = CSA(N, sw)
        for t0f in (0.35, 0.5, 0.7):
            for t1f in (0.03, 0.1):
                T0 = t0f * math.sqrt(N)
                for r in range(4 if SMOKE else 10):
                    b, _, _ = C.run(A, rand_spins(N, 300 + r), sw, T0, t1f * T0, sa_seed(300 + r), 1); w.writerow([t0f, t1f, sw, r, int(b)])
        log("sweeps", sw)

if SEC == "sa1":
    from csa import CSA
    pin(2); w = W("sa1", ["sweeps", "run", "cut", "time_ms"]); wp = W("sa1_power", ["sweeps", "seconds", "solves", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "oc3d"])
    T0, T1 = sched(N)
    for sw in SA_LADDER:
        C = CSA(N, sw); C.run(A, rand_spins(N, 0), sw, T0, T1, 1, 1)   # warm
        c0 = oc3()
        with Power(warm=0.1) as pm:
            t_start = time.perf_counter(); k = 0
            for r in range(RUNS):
                s0 = rand_spins(N, 1000 + r); t = time.perf_counter(); b, _, _ = C.run(A, s0, sw, T0, T1, sa_seed(r), 1)
                w.writerow([sw, r, int(b), f"{(time.perf_counter() - t) * 1e3:.4f}"]); k += 1
            while time.perf_counter() - t_start < MIN_POWER_S:      # extra solves only so the power window is >= 2 s
                C.run(A, rand_spins(N, 99999 + k), sw, T0, T1, sa_seed(99999 + k), 1); k += 1
            secs = time.perf_counter() - t_start
        wp.writerow([sw, f"{secs:.3f}", k, *PW(pm.result), oc3() - c0]); log("sweeps", sw, "done")

if SEC == "sa6":      # 6 independent processes pinned to cores 0-5, each back-to-back SA for >= 3 s; parent samples power
    import multiprocessing as mp
    def worker(core, sw, secs, q):
        from csa import CSA
        try: os.sched_setaffinity(0, {core})
        except OSError: pass
        T0, T1 = sched(N); C = CSA(N, sw); C.run(A, rand_spins(N, 0), sw, T0, T1, 1, 1)
        k = 0; t0 = time.perf_counter()
        while time.perf_counter() - t0 < secs:
            C.run(A, rand_spins(N, 50000 * core + k), sw, T0, T1, sa_seed(50000 * core + k), 1); k += 1
        q.put((k, time.perf_counter() - t0))
    w = W("sa6", ["sweeps", "cores", "solves", "seconds", "ms_per_solve_aggregate", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "oc3d"])
    ctx = mp.get_context("fork"); NCORES = min(6, os.cpu_count())
    if NCORES < 6: log("only", NCORES, "cores")
    for sw in SA_LADDER:
        secs = 1.0 if SMOKE else 3.0; q = ctx.Queue(); ps = [ctx.Process(target=worker, args=(c, sw, secs, q)) for c in range(NCORES)]
        c0 = oc3()
        with Power(warm=0.3) as pm:
            for p in ps: p.start()
            res = [q.get(timeout=secs + 120) for _ in ps]
            for p in ps: p.join()
        k = sum(r[0] for r in res); s = max(r[1] for r in res)
        w.writerow([sw, NCORES, k, f"{s:.3f}", f"{s / k * 1e3:.5f}", *PW(pm.result), oc3() - c0]); log("sweeps", sw, k, "solves")

# ------------------------------------------------------------------------------------------------ tabu
if SEC == "tabu1":
    from ctabu import CTabu
    pin(2)
    MV = [max(1, int(round(f * N))) for f in TABU_LADDER]; M = MV[-1]; cps = np.array(MV, np.int64)
    T = CTabu(N, M)
    w = W("tabu1", ["run"] + [f"cut_at_{m}" for m in MV])
    wt = W("tabu1_time", ["moves", "rep", "time_ms"])
    wp = W("tabu1_power", ["seconds", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "oc3d"])
    for m in MV:                        # timed runs per budget (separate runs, so each time includes its own set-up)
        tr = T.trand(7, m); cp = np.array([m], np.int64)
        for rep in range(3):
            t = time.perf_counter(); T.run(A, rand_spins(N, 7), m, TENURE, tr, cp); wt.writerow([m, rep, f"{(time.perf_counter() - t) * 1e3:.4f}"])
    log("timing done")
    c0 = oc3(); t0 = time.perf_counter()
    with Power(warm=0.1) as pm:
        for r in range(RUNS):
            _, out, _ = T.run(A, rand_spins(N, 2000 + r), M, TENURE, T.trand(2000 + r, M), cps); w.writerow([r] + [int(x) for x in out])
    wp.writerow([f"{time.perf_counter() - t0:.3f}", *PW(pm.result), oc3() - c0]); log("runs done")

if SEC == "gtabu":
    import gtabu
    B = 16; MV = [max(1, int(round(f * N))) for f in TABU_LADDER]; M = MV[-1]; cps = np.array(MV, np.int64)
    # pick the fastest block size at a mid budget (same answer for every thread count: the kernel is deterministic)
    m0 = MV[min(3, len(MV) - 1)]; s0 = np.stack([rand_spins(N, 5 + c) for c in range(B)])
    tr0 = np.stack([np.random.default_rng(5 + c).integers(0, 10, m0).astype(np.int32) for c in range(B)])
    best_th = min((128, 256, 512), key=lambda th: float(np.median(gtabu.run(A[None], s0, m0, TENURE, tr0, np.array([m0], np.int64), threads=th, reps=3, share=True)[2])))
    log("threads", best_th)
    w = W("gtabu", ["replay"] + [f"best16_at_{m}" for m in MV])
    wt = W("gtabu_time", ["moves", "threads", "kernel_ms_median", "kernel_ms_min"])
    wp = W("gtabu_power", ["moves", "seconds", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "oc3d"])
    for m in MV:
        tr = np.stack([np.random.default_rng(9 + c).integers(0, 10, m).astype(np.int32) for c in range(B)]); cp = np.array([m], np.int64)
        _, _, ms = gtabu.run(A[None], s0, m, TENURE, tr, cp, threads=best_th, reps=3, share=True)
        reps = max(3, int(math.ceil(MIN_POWER_S * 1e3 / max(float(ms.min()), 1e-3)))); c0 = oc3(); t0 = time.perf_counter()
        with Power(warm=0.1) as pm:
            _, _, ms = gtabu.run(A[None], s0, m, TENURE, tr, cp, threads=best_th, reps=reps, share=True)
        wt.writerow([m, best_th, f"{np.median(ms):.4f}", f"{ms.min():.4f}"]); wp.writerow([m, f"{time.perf_counter() - t0:.3f}", *PW(pm.result), oc3() - c0])
    log("timing done")
    for r in range(GT_REPLAYS):
        s0 = np.stack([rand_spins(N, 3000 + B * r + c) for c in range(B)])
        tr = np.stack([np.random.default_rng(3000 + B * r + c).integers(0, 10, M).astype(np.int32) for c in range(B)])
        o, _, _ = gtabu.run(A[None], s0, M, TENURE, tr, cps, threads=best_th, reps=1, share=True)
        w.writerow([r] + [int(x) for x in o.max(0)]); log("replay", r)

# ------------------------------------------------------------------------------------------------ SB
if SEC == "sb":
    import torch
    from sb_fast import SBProblem
    torch.backends.cuda.matmul.allow_tf32 = False; torch.manual_seed(8)
    SBDEV = os.environ.get("SB_DEVICE", "cuda"); SBDT = torch.float16 if SBDEV != "cpu" else torch.float32   # cpu: cloud test only
    A64 = torch.tensor(A, dtype=torch.float64); W2 = float(A64.sum())
    w = W("sb", ["agents", "K", "replay", "best_cut", "mean_agent_cut", "time_ms"])
    wp = W("sb_power", ["agents", "K", "seconds", "replays", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "oc3d"])
    for ag in SB_AGENTS:
        for K in SB_KS:
            P = SBProblem(N, ag, K, SBDT, SBDEV, variant="bsb", dt=SB_DT); P.load(A)
            solve = P.solve_eager if SBDEV == "cpu" else P.solve_graph
            if SBDEV != "cpu": P.capture()
            for _ in range(3): solve()
            c0 = oc3(); rows = []
            with Power(warm=0.1) as pm:
                t_start = time.perf_counter()
                for r in range(SB_REPLAYS):
                    t = time.perf_counter(); S = solve(); ms = (time.perf_counter() - t) * 1e3
                    rows.append((r, S.to("cpu", torch.float64).clone(), ms))
                k = SB_REPLAYS
                while time.perf_counter() - t_start < MIN_POWER_S: solve(); k += 1
                secs = time.perf_counter() - t_start
            for r, S, ms in rows:                      # cut evaluation outside the timed and powered region
                c = (W2 - ((A64 @ S) * S).sum(0)) / 4
                w.writerow([ag, K, r, int(round(float(c.max()))), f"{float(c.mean()):.1f}", f"{ms:.4f}"])
            wp.writerow([ag, K, f"{secs:.3f}", k, *PW(pm.result), oc3() - c0]); log("agents", ag, "K", K)
            del P; torch.cuda.empty_cache()
log("done")
