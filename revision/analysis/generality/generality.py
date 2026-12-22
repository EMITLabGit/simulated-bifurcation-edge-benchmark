"""Do the operating-window prediction and the size-independent iteration budget carry over
to sparse, signed, heavy-tailed and structured instances?
For each instance: (1) spectrum-based window, Eq. (window); (2) beta sweep at alpha=0.05,
dt=0.5, 100 iterations, 32 agents -> measured stability edge; (3) eta vs iterations at the
paper's operating point rescaled into the window -> K for eta=0.9.
Reference = best of all SB runs here and a 3.2N-move tabu search (best-found)."""
import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import sys, os, csv, subprocess, numpy as np, torch
sys.path.insert(0, REV + '/analysis'); sys.path.insert(0, REV + '/analysis/baselines')
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from common import load, run_sb, cuts, RUDY, load_refs
GT = load_refs()
from heuristics import tabu
torch.set_num_threads(1)
G = GRAPHS_GEN; os.makedirs(G, exist_ok=True)

def rudy(args, name):
    p = f"{G}/{name}.txt"
    if not os.path.exists(p):
        with open(p + ".tmp", "w") as f: subprocess.run([RUDY] + [str(a) for a in args], stdout=f, check=True)
        os.rename(p + ".tmp", p)
    return load(p)

def instances():
    rng = lambda s: np.random.default_rng(s)
    D = {n: load(GRAPHS + f"/g{n}_50_6000.txt") for n in (1000, 2000)}
    for n in (1000, 2000):
        yield f"dense-p0.5-N{n}", D[n]
        S = np.triu(np.where(rng(n).random((n, n)) < 0.5, -1.0, 1.0), 1); S = S + S.T
        yield f"dense-pm1-N{n}", D[n] * S
        L = np.triu(rng(n + 1).lognormal(0, 1.0, (n, n)), 1); L = L + L.T
        yield f"dense-lognormal-N{n}", D[n] * L
    yield "sparse-d20-N1000", rudy(["-rnd_graph", 1000, 2, 7001], "sp_1000_2")
    yield "sparse-d20-N2000", rudy(["-rnd_graph", 2000, 1, 7002], "sp_2000_1")
    yield "torus-pm1-N1000", rudy(["-spinglass2pm", 25, 40, 50, 7003], "tor_25x40")
    yield "torus-pm1-N2000", rudy(["-spinglass2pm", 50, 40, 50, 7004], "tor_50x40")

def spec(A):
    J = -A; F = np.sqrt((J ** 2).sum()); n = A.shape[0]; c = np.sqrt(n - 1) / (2 * F)
    ev = np.linalg.eigvalsh(J); return c, ev[0], ev[-1], (A != 0).sum() / n

BETAS = np.geomspace(0.05, 50, 22)
out = csv.writer(open("generality.csv", "w", newline=""))
out.writerow(["instance", "N", "mean_deg", "c_lammax", "c_abs_lammin", "beta_min_pred", "beta_max_pred",
              "beta_max_meas", "ref", "W2", "K90_single", "eta_single_at_52", "eta_best_at_52"])
for name, A in instances():
    n = A.shape[0]; At = torch.tensor(A); W2 = A.sum() / 4
    c, lmin, lmax, deg = spec(A)
    bmin_p = 0.05 / (c * lmax); bmax_p = (4 / 0.25 - 0.05) / (c * abs(lmin))
    best = -1e300; sweep = []
    for b in BETAS:
        sp, _ = run_sb(A, 100, 32, alpha=0.05, beta=float(b), dt=0.5, seed=1)
        cu = cuts(sp, At); best = max(best, float(cu.max())); sweep.append(cu)
    # strong reference: 4 restarts of 500N-move tabu (tenure N/40; beats the repo reference on g1000_50_6000),
    # and for the dense benchmark graphs never below the paper's own reference
    for r in range(4):
        best = max(best, float(tabu(A, 500 * n, max(10, n // 40), 100 + r, np.array([500 * n]))[0]))
    if name.startswith("dense-p0.5"): best = max(best, GT[f"g{n}_50_6000"])
    eta_sw = np.array([float(((cu - W2) / (best - W2)).mean()) for cu in sweep])
    ok = np.where(eta_sw >= 0.5 * eta_sw.max())[0]; bmax_m = BETAS[ok.max()]
    # operating point: same placement in the window as the paper's (alpha .3, dt .4, beta at ~0.5 x beta_max at N=1000)
    # transfer the paper's operating point by keeping the bifurcation drive beta*c*lam_max - alpha
    # equal to its dense-graph value (1.0*0.707 - 0.3); clip to 0.8 x the dt=0.4 stability limit
    b_op = float(min(0.707 / (c * lmax), 0.8 * (4 / 0.16 - 0.3) / (c * abs(lmin))))
    ks = [8, 16, 24, 32, 52, 96, 192]; es = []; eb = []
    for k in ks:
        sp, _ = run_sb(A, k, 32, alpha=0.3, beta=b_op, dt=0.4, seed=k)
        cu = cuts(sp, At); best = max(best, float(cu.max()))
        es.append(cu); 
    es_m = [float(((cu - W2) / (best - W2)).mean()) for cu in es]; eb_m = [float(((cu - W2) / (best - W2)).max()) for cu in es]
    k90 = next((k for k, e in zip(ks, es_m) if e >= 0.9), float("nan"))
    out.writerow([name, n, f"{deg:.1f}", f"{c*lmax:.3f}", f"{c*abs(lmin):.3f}", f"{bmin_p:.3f}", f"{bmax_p:.3f}",
                  f"{bmax_m:.3f}", best, W2, k90, f"{es_m[ks.index(52)]:.3f}", f"{eb_m[ks.index(52)]:.3f}"])
    print(name, f"c|lmin|={c*abs(lmin):.2f} bmax pred {bmax_p:.2f} meas {bmax_m:.2f} beta_op {b_op:.2f} K90 {k90} eta52 {es_m[ks.index(52)]:.3f}", flush=True)
