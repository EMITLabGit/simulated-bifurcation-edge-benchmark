"""Density sweep, three solvers, large graphs. python density.py OUT.csv sizes instances workers"""
import sys, csv, time; from solvers import *
from concurrent.futures import ProcessPoolExecutor
FAM = [("01", p) for p in (.05, .1, .25, .5, .75, .9)] + [("pm1", p) for p in (.1, .5, 1.)] + [("gauss", 1.)]
def make(fam, p, n, g):
    r = np.random.default_rng([n, g, int(p * 1000), {"01": 0, "pm1": 1, "gauss": 2}[fam]])
    W = (r.random((n, n)) < p).astype(np.float32)
    if fam == "pm1": W *= np.where(r.random((n, n)) < .5, -1, 1).astype(np.float32)
    if fam == "gauss": W = r.standard_normal((n, n)).astype(np.float32)
    W = np.triu(W, 1); return -(W + W.T)
def job(a):
    fam, p, n, g = a; t0 = time.time(); J = make(fam, p, n, g); h = np.zeros(n); rows = []; allg = []
    sg = sigma(J); lo, hi = lam(J); big = n > 3000
    def add(solver, cfg, work, gs, extra=""): gs = np.atleast_1d(gs); allg.append(gs.max()); rows.append((solver, cfg, work, gs, extra))
    R = 8 if big else 20
    F = (0.5, 1, 3.2, 8, 16) if big else (0.5, 1, 3.2, 8, 16, 32); cps = np.array([int(x * n) for x in F])
    for nm, ten in (("default", max(10, n // 100)), ("N/20", n // 20)):
        o = []
        for r in range(R): s0 = spins(n, r); o.append(gain(J, h, s0) + tabu(J, h, s0, int(cps[-1]), ten, 10, r, cps)[0])
        for i, x in enumerate(F): add("tabu", nm, x, np.array(o)[:, i])
    for nm, T0 in (("paper", .25 * n ** .5), ("scaled", .5 * sg * n ** .5)):
        for sw in (8, 16, 64, 256) if big else (8, 16, 64, 128, 256, 512):
            v = [sa(J, h, spins(n, r), sw, T0, .1 * T0, r) for r in range(R)]
            add("SA", nm, sw, [gain(J, h, x[1]) for x in v], f"{np.mean([x[2] for x in v]) / sw / n:.4f}")
    # constant-pump SB: paper point (0.3, 1.0, 0.4), then the window rule: same drive above threshold, dt cut to stay at 0.8 of the edge
    be = .707 / hi; dt = min(.4, math.sqrt(4 / (be * lo / .8 + .3)))
    for K in (52, 104): 
        add("SB-cc", "paper", K, gain(J, h, sb(J, h, K, .4, 32, K, "cc")))
        add("SB-cc", "window", K, gain(J, h, sb(J, h, K, dt, 32, K, "cc", beta=be)), f"beta={be:.3f};dt={dt:.3f}")
    # ballistic SB, 32 agents, best-of-32 per repeat: dt of the paper (set for p = 0.5), then dt from this graph's own spectrum
    dp = 1.8 / math.sqrt(1 + .5 * math.sqrt((n - 1) / 2)); dw = min(1.0, 1.8 / math.sqrt(1 + lo))
    for nm, d in (("paper-dt", dp), ("own-dt", dw)):
        for K in (100, 200) if big else (50, 100, 200, 400):
            G = gain(J, h, sb(J, h, K, d, 32 * (2 if big else 10), K, "bsb")).reshape(-1, 32)
            add("bSB32", nm, K, G.max(1), f"dt={d:.3f}"); add("bSB1", nm, K, G.ravel(), f"dt={d:.3f}")
    # reference
    for r in range(4 if big else 8):
        s0 = spins(n, 900 + r); T0 = .5 * sg * n ** .5
        allg.append(gain(J, h, sa(J, h, s0, 2048 if big else 4096, T0, .1 * T0, 900 + r)[1]))
        if not big or r < 1: allg.append(gain(J, h, tabu(J, h, s0, 64 * n, n // 20, 10, 900 + r, np.array([64 * n]))[1]))
    if not big: allg.append(gain(J, h, sb(J, h, 1664, dw, 32, 900)).max())
    ref = max(allg); out = []
    for s, c, w, gs, ex in rows:
        e = gs / ref
        out.append([fam, p, n, g, s, c, w, e.size, f"{e.mean():.4f}", f"{e.min():.4f}", f"{(e >= .9).mean():.3f}", f"{(e >= .99).mean():.3f}", ex, f"{lo:.3f}", f"{hi:.3f}", f"{2 * ref / (sg * n ** 1.5):.4f}"])
    print(f"{fam} p={p} N={n} g{g} {time.time() - t0:.0f}s", flush=True); return out
if __name__ == "__main__":
    sizes = [int(x) for x in sys.argv[2].split(",")]; G = int(sys.argv[3])
    jobs = [(f, p, n, g) for n in sorted(sizes, reverse=True) for f, p in FAM for g in range(G) if n < 3000 or f == "01"]
    job(("01", .5, 100, 0))
    with ProcessPoolExecutor(int(sys.argv[4])) as ex, open(sys.argv[1], "w", newline="") as f:
        w = csv.writer(f); w.writerow("family,p,N,graph,solver,config,work,runs,eta_mean,eta_min,P90,P99,extra,c_lmin,c_lmax,ref_norm".split(","))
        for o in ex.map(job, jobs): w.writerows(o); f.flush()
