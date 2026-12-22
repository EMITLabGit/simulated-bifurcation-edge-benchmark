"""Tabu tenure and SA temperature sweep with the paper's own numba code (heuristics.py)."""
import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import sys, os, csv, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, REV)
G = os.environ["CS_WORKDIR"] + "/.cache/g"

def cut(A, s): return (A.sum() - s @ A @ s) / 4.0

def job(args):
    from heuristics import sa, tabu
    kind, n, g, p = args
    A = np.load(f"{G}/g{n}_{g}.npy").astype(np.float64)
    rows = []
    if kind == "tabu":
        name, ten, seed, fmax = p
        cps = np.unique(np.round(np.array([0.5, 0.8, 1, 2, 3.2, 4, 8, 16, 32, 64]) * n).astype(np.int64))
        cps = cps[cps <= fmax * n]
        t = time.perf_counter(); b = tabu(A, int(cps[-1]), int(ten), seed, cps); dt = time.perf_counter() - t
        for cp, c in zip(cps, b):
            rows.append([n, g, "tabu", name, seed, round(cp / n, 2), c, dt])
    else:
        f0, r1, sw, seed = p
        T0 = f0 * 0.25 * np.sqrt(n)
        t = time.perf_counter(); c = sa(A, sw, T0, r1 * T0, seed); dt = time.perf_counter() - t
        rows.append([n, g, "SA", f"T0x{f0}_T1r{r1}", seed, sw, c, dt])
    return rows

if __name__ == "__main__":
    out = sys.argv[1]
    jobs = []
    for n in (1000, 2000, 4500):
        tens = {"paper max(10,N/100)": max(10, n // 100), "N/40": n // 40, "N/20": n // 20, "N/10": n // 10, "N/5": n // 5}
        for g in (1, 2, 3):
            for name, ten in tens.items():
                for seed in (11, 12):
                    jobs.append(("tabu", n, g, (name, ten, seed, 32)))
            jobs.append(("tabu", n, g, ("ref N/20 64N", n // 20, 99, 64)))
            for f0 in (0.25, 0.5, 1.0, 2.0, 4.0):
                for r1 in (0.01, 0.03, 0.1, 0.3):
                    for sw in (16, 64, 256):
                        for seed in (11, 12):
                            jobs.append(("sa", n, g, (f0, r1, sw, seed)))
    jobs.sort(key=lambda j: -j[1])
    from heuristics import sa, tabu  # compile once (cache=True)
    sa(np.ones((50, 50)), 1, 1.0, 0.1, 0); tabu(np.ones((50, 50)), 10, 5, 0, np.array([10]))
    with ProcessPoolExecutor(4) as ex, open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["N", "graph", "method", "config", "seed", "work", "cut", "seconds"])
        for i, rows in enumerate(ex.map(job, jobs, chunksize=1)):
            w.writerows(rows); f.flush()
    print("DONE", len(jobs))
