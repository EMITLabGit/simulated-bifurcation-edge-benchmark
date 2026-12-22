"""Quality vs single-core CPU time for SA, tabu and SB (FP32, 1 agent, torch 1 thread)
on the same machine. Output: results/baselines_<N>.csv"""
import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[_v] = "1"   # one core
import sys, time, csv, numpy as np, torch
sys.path.insert(0, REV + '/analysis'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, load_refs, run_sb, cuts, GDIR
from heuristics import sa, tabu
torch.set_num_threads(1)
n = int(sys.argv[1]); seeds = [int(x) for x in sys.argv[2].split(",")]
R = load_refs(); os.makedirs("results", exist_ok=True)
w = csv.writer(open(f"results/baselines_{n}.csv", "w", newline=""))
w.writerow(["N", "seed", "method", "work", "time_ms", "eta"])
for s in seeds:
    A = load(f"{GDIR}/g{n}_50_{s}.txt"); ref = R[f"g{n}_50_{s}"]; W2 = A.sum() / 4
    e = lambda c: (c - W2) / (ref - W2)
    sa(A[:50, :50].copy(), 1, 1.0, 0.1, 0); tabu(A[:50, :50].copy(), 10, 5, 0, np.array([10]))   # JIT warm-up
    T0 = 0.25 * np.sqrt(n) ; T1 = 0.1 * T0                                       # tuned on N=1000 (see tune_sa)
    for sw in (1, 2, 4, 8, 16, 32, 64):
        t = time.perf_counter(); c = sa(A, sw, T0, T1, s); dt = time.perf_counter() - t
        w.writerow([n, s, "SA", sw, f"{dt*1e3:.2f}", f"{e(c):.4f}"])
    cps = np.unique(np.round(np.array([0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2]) * n).astype(np.int64))
    for cp in cps:                                    # each budget timed as its own run (same seed, same trajectory)
        t = time.perf_counter(); c = tabu(A, int(cp), max(10, n // 100), s, np.array([cp]))[0]; dt = time.perf_counter() - t
        w.writerow([n, s, "tabu", int(cp), f"{dt*1e3:.2f}", f"{e(c):.4f}"])
    At = torch.tensor(A)
    for K in (12, 24, 52, 128, 256):
        sp, tt = run_sb(A, K, 1, seed=s + K); run_sb(A, K, 1, seed=s + K)   # second call = steady state
        sp, tt = run_sb(A, K, 1, seed=s + K + 1)
        w.writerow([n, s, "SB-fp32", K, f"{tt*1e3:.2f}", f"{e(float(cuts(sp, At).max())):.4f}"])
    print(n, s, flush=True)
