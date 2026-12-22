"""Run 7: SA on the 60-node CIM task (the TODO in Table targets), with tabu in the same session and harness.
Task (as run 5 bench5.py n60): 100 graphs, N = 60, 50% density (rng 60000+g), success = cut >= 0.93 x ground state
(g60_ref.json, best of 3000 tabu restarts, confirmed on the Jetson). Same metric as the CIM SB chip.
Usage: python bench_n60.py OUTDIR SECTION

Sections
  check  C SA batch == C SA (run 6) == plain reference SA (exact); reported cut == recount; GPU SA == C SA (exact);
         tabu batch == run 5 tabu (same function, same inputs)
  idle   idle module power
  sa1    SA, one Arm core (pinned to core 2): latency per solve by sweeps, success rate, power over >= 2 s
  tabu1  tabu, one Arm core, run 5's harness and inputs (control: success must equal run 5 exactly, times close)
  sa6    SA, six cores (6 processes pinned to cores 0-5, released together): time per solve in aggregate, power
  tabu6  tabu, six cores, same harness as sa6 (run 5a's 6-core tabu used its own harness; this one is shared)
  gsa    GPU SA, 4100 chains per launch (41 per graph), one block per chain, power
Raw rows only; ana_n60.py makes the summary."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, csv, time, json, ctypes, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from power import Power
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); SEC = sys.argv[2]
SMOKE = bool(os.environ.get("SMOKE"))
def log(*a): print(time.strftime("%H:%M:%S"), SEC, *a, flush=True)
def W(name, hdr):
    p = f"{OUT}/{name}.csv"; new = not os.path.exists(p); f = open(p, "a", newline=""); w = csv.writer(f)
    if new: w.writerow(hdr)
    class _W:
        def writerow(self, r): w.writerow(r); f.flush()
    return _W()
def pin(core): os.sched_setaffinity(0, {core})
def unpin(): os.sched_setaffinity(0, set(range(os.cpu_count())))
def pw(r): return r.get("VDD_IN", float("nan")), r.get("VDD_CPU_GPU_CV", float("nan")), r.get("VDD_SOC", float("nan"))
def oc3():
    import glob
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(h + "/name").read().strip() == "soctherm_oc": return int(open(h + "/oc3_event_cnt").read())
        except OSError: pass
    return -1

# ---------------------------------------------------------------- the task (identical to run 5)
J = json.load(open(os.path.join(HERE, "g60_ref.json"))); REF = np.array(J["ref"], np.int64)
GN, N = 100, 60
AS = np.zeros((GN, N, N), np.uint8)
for g in range(GN):
    U = np.triu(np.random.default_rng(60000 + g).random((N, N)) < 0.5, 1); AS[g] = U | U.T
assert (AS.reshape(GN, -1).sum(1) // 2).tolist() == J["edges"], "N=60 graphs differ from the reference set"
A8 = np.ascontiguousarray(AS.astype(np.int8)); THR = 0.93 * REF
T0 = 0.25 * np.sqrt(N); T1 = 0.1 * T0          # paper schedule (Section sa_setup)
SW = [int(x) for x in os.environ.get("N60_SWEEPS", "1,2,3,4,6,8,12,16").split(",")]
MV = [int(x) for x in os.environ.get("N60_MOVES", "5,10,15,20,30,60").split(",")]
if SMOKE: SW = [2, 8]; MV = [10, 20]

L = ctypes.CDLL(os.path.join(HERE, "libn60.so")); L.sa_batch.restype = ctypes.c_double; L.tabu_batch.restype = ctypes.c_double
L.sa_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                       ctypes.c_double, ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
L.tabu_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                         ctypes.c_void_p, ctypes.c_void_p]
P = lambda a: a.ctypes.data_as(ctypes.c_void_p) if a is not None else None
def sa_inputs(sw, reps): return np.where(np.random.default_rng(1000 + sw).random((reps * GN, N)) < .5, -1, 1).astype(np.int32), 10**6 * sw
def tabu_inputs(mv, reps):      # exactly run 5 bench5.py n60 (a)
    k = reps * GN
    s0 = np.where(np.random.default_rng(mv).random((k, N)) < .5, -1, 1).astype(np.int32)
    tr = np.random.default_rng(mv + 1).integers(0, 10, (k, mv)).astype(np.int32); return s0, tr
def sa_run(sw, reps, s0, seed0, spins=False):
    bo = np.zeros(reps * GN, np.int64); so = np.zeros((reps * GN, N), np.int32) if spins else None
    ns = L.sa_batch(P(A8), GN, N, P(s0), reps, sw, T0, T1, seed0, 1, P(bo), P(so)); return ns, bo, so
def tabu_run(mv, reps, s0, tr):
    bo = np.zeros(reps * GN, np.int64); ns = L.tabu_batch(P(A8), GN, N, P(s0), reps, mv, 10, P(tr), P(bo)); return ns, bo
def cut_np(A, s): s = np.asarray(s); return int((A[s[:, None] != s[None, :]].sum()) // 2)
def quality(bo, reps):
    b = bo.reshape(reps, GN); r = b / REF[None]; return float((b >= THR[None]).mean()), float(r.mean()), float(r.min())

if SEC == "check":
    sys.path.insert(0, HERE); from csa import CSA; from refsa import refsa
    w = W("check", ["test", "sweeps_or_moves", "problems", "mismatches", "result"]); fails = 0
    def rec(t, x, k, m):
        global fails; fails += m > 0; w.writerow([t, x, k, m, "PASS" if m == 0 else "FAIL"]); log(t, x, k, m)
    for sw in (1, 4, 16):
        s0, sd = sa_inputs(sw, 1); _, bo, so = sa_run(sw, 1, s0, sd, spins=True); C = CSA(N, sw); m = mr = 0
        for g in range(GN):
            cb, cs, _ = C.run(A8[g], s0[g], sw, T0, T1, sd + g, 1)
            m += (cb != bo[g]) or not (cs == so[g]).all(); mr += cut_np(AS[g], so[g]) != bo[g]
        rec("batch_vs_run6_C", sw, GN, int(m)); rec("cut_recount", sw, GN, int(mr))
        m = 0
        for g in range(0, GN, 20 if not SMOKE else 50):
            rb, rs = refsa(AS[g].astype(int).tolist(), s0[g].tolist(), sw, T0, T1, sd + g, 1); m += (rb != bo[g]) or rs != so[g].tolist()
        rec("batch_vs_reference", sw, len(range(0, GN, 20 if not SMOKE else 50)), int(m))
    for mv in (10, 20):        # tabu batch vs run 6's ctypes tabu (= run 5's tabu_c), same inputs
        s0, tr = tabu_inputs(mv, 1); _, bo = tabu_run(mv, 1, s0, tr)
        lt = ctypes.CDLL(os.path.join(HERE, "libn60.so")); lt.tabu_c.restype = ctypes.c_int64; m = 0
        h = np.empty(N, np.int32); u = np.empty(N, np.int32); bb = np.empty(N, np.int32); cp = np.array([mv], np.int64); o = np.empty(1, np.int64)
        for g in range(GN):
            s = s0[g].copy(); b = lt.tabu_c(P(A8[g]), N, P(s), mv, 10, P(np.ascontiguousarray(tr[g])), P(cp), 1, P(o), P(h), P(u), P(bb))
            m += b != bo[g] or cut_np(AS[g], bb) != b
        rec("tabu_batch_vs_single_and_recount", mv, GN, int(m))
    try:
        import gsa
        for sw in (2, 8):
            B = 2 * GN; idx = np.arange(B) % GN
            s0 = np.where(np.random.default_rng(7 + sw).random((B, N)) < .5, -1, 1).astype(np.int32); sd = np.arange(B, dtype=np.uint64) + 555
            for th in (32, 64, 128):
                o, bs, _, _ = gsa.run(A8[idx], s0, sw, T0, T1, sd, threads=th, reps=1, order=1); C = CSA(N, sw); m = 0
                for i in range(B):
                    cb, cs, _ = C.run(A8[idx[i]], s0[i], sw, T0, T1, int(sd[i]), 1); m += (cb != o[i]) or not (bs[i].astype(np.int32) == cs).all()
                rec(f"GPU_vs_C_th{th}", sw, B, int(m))
    except OSError as ex:
        log("GPU check skipped:", repr(ex)[:100])
    print(f"SELF-CHECK {'PASS' if fails == 0 else 'FAIL'} ({fails} failures)", flush=True)
    if fails: sys.exit(3)

if SEC == "idle":
    time.sleep(3)
    with Power() as p: time.sleep(10 if not SMOKE else 1)
    W("idle_power", ["VDD_IN_W", "CPU_GPU_CV_W", "SOC_W"]).writerow([f"{x:.3f}" for x in pw(p.result)]); log(p.result)

HDR = ["method", "budget", "param", "solves", "ns_per_solve", "succ_093", "ratio_mean", "ratio_min", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "uJ_per_solve", "oc3d"]
SUST = 2.0 if not SMOKE else 0.2
if SEC in ("sa1", "tabu1"):    # one core, as run 5 (a): min of a first timed batch and of batches repeated for >= 2 s under the sampler
    w = W(SEC, HDR); pin(2); reps = 200 if not SMOKE else 5
    for x in (SW if SEC == "sa1" else MV):
        if SEC == "sa1": s0, sd = sa_inputs(x, reps); f = lambda: sa_run(x, reps, s0, sd)[:2]
        else: s0, tr = tabu_inputs(x, reps); f = lambda: tabu_run(x, reps, s0, tr)
        f(); ns, bo = f(); c0 = oc3(); nss = []
        with Power(warm=0.2) as pm:
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < SUST: nss.append(f()[0])
        nsx = min(ns, min(nss)); P0 = pw(pm.result); q = quality(bo, reps)
        w.writerow([SEC, f"{x} {'sweeps' if SEC == 'sa1' else 'moves'}", "", reps * GN, f"{nsx:.1f}", f"{q[0]:.4f}", f"{q[1]:.4f}", f"{q[2]:.4f}",
                    *(f"{v:.3f}" for v in P0), f"{P0[0] * nsx / 1e3:.4f}", oc3() - c0])
        log(x, f"{nsx:.0f} ns", q)
    unpin()

if SEC in ("sa6", "tabu6"):     # 6 pinned worker processes, each runs its own batch of all 100 graphs, released together
    import multiprocessing as mp
    def worker(core, x, reps, q, go):
        pin(core)
        if SEC == "sa6":
            s0, sd = sa_inputs(x, reps); sd += 10**5 * (core + 1); f = lambda: sa_run(x, reps, s0, sd)[:2]
        else:
            s0, tr = tabu_inputs(x + 1000 * (core + 1), reps)[0], np.random.default_rng(x + 7 + core).integers(0, 10, (reps * GN, x)).astype(np.int32)
            f = lambda: tabu_run(x, reps, s0, tr)
        f(); q.put("ready"); go.get(); t = time.perf_counter(); n = 0; bos = []
        while True:
            _, bo = f(); n += 1; bos.append(bo)
            if time.perf_counter() - t >= SUST: break
        q.put((time.perf_counter() - t, n * reps * GN, np.concatenate(bos)))
    w = W(SEC, HDR); nc = min(6, os.cpu_count())
    for x in (SW if SEC == "sa6" else MV):
        reps = 20 if not SMOKE else 2
        q = mp.Queue(); gos = [mp.Queue() for _ in range(nc)]
        ps = [mp.Process(target=worker, args=(c, x, reps, q, gos[c])) for c in range(nc)]
        for p in ps: p.start()
        for _ in ps: q.get()
        c0 = oc3()
        with Power(warm=0.1) as pm:
            t = time.perf_counter()
            for g in gos: g.put(1)
            res = [q.get() for _ in ps]
            wall = time.perf_counter() - t
        for p in ps: p.join()
        solves = sum(r[1] for r in res); nsx = wall * 1e9 / solves; P0 = pw(pm.result)
        bo = np.concatenate([r[2] for r in res]); reps_all = bo.size // GN; q2 = quality(bo[: reps_all * GN], reps_all)
        w.writerow([SEC, f"{x} {'sweeps' if SEC == 'sa6' else 'moves'}", f"workers={nc}", solves, f"{nsx:.1f}", f"{q2[0]:.4f}", f"{q2[1]:.4f}",
                    f"{q2[2]:.4f}", *(f"{v:.3f}" for v in P0), f"{P0[0] * nsx / 1e3:.4f}", oc3() - c0])
        log(x, f"{nsx:.0f} ns aggregate", q2)

if SEC == "gsa":                # as run 5 (b) GPU tabu: 41 chains per graph, 4100 per launch
    import gsa
    w = W("gsa", HDR); B = GN * 41 if not SMOKE else GN * 2; idx = np.repeat(np.arange(GN), B // GN)
    Ab = np.ascontiguousarray(A8[idx])
    for sw in SW:
        s0 = np.where(np.random.default_rng(2000 + sw).random((B, N)) < .5, -1, 1).astype(np.int32); sd = np.arange(B, dtype=np.uint64) + 10**6 * sw
        for th in (32, 64, 128):
            o, _, _, ms = gsa.run(Ab, s0, sw, T0, T1, sd, threads=th, reps=3, order=1)
            reps = max(5, int(SUST * 1000 / max(ms.min(), 1e-3))); c0 = oc3()
            with Power(warm=0.2) as pm: o, _, _, ms = gsa.run(Ab, s0, sw, T0, T1, sd, threads=th, reps=reps, order=1)
            r = o / REF[idx]; nsx = float(np.median(ms)) * 1e6 / B; P0 = pw(pm.result)
            w.writerow(["gpu_sa", f"{sw} sweeps", f"threads={th}", B, f"{nsx:.1f}", f"{(o >= THR[idx]).mean():.4f}", f"{r.mean():.4f}", f"{r.min():.4f}",
                        *(f"{v:.3f}" for v in P0), f"{P0[0] * nsx / 1e3:.4f}", oc3() - c0])
            log(sw, th, f"{nsx:.0f} ns per solve")
print("SECTION-DONE", SEC, flush=True)
