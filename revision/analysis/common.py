"""Shared helpers: rudy instance generation, cut/eta scoring, SB runner.
Runs the repo's own modified SB library (SB_REPO) on CPU."""
import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import os, sys, subprocess, numpy as np, torch
SB_REPO = os.environ.get("SB_REPO", SB_REPO)
RUDY = os.environ.get("RUDY", RUDY_BIN)
GDIR = os.environ.get("GDIR", GRAPHS)
sys.path.insert(0, SB_REPO)
import src.simulated_bifurcation as sb

def rudy_graph(args, name):
    """args: rudy argument list, e.g. ['-rnd_graph','1000','50','6000']; cached as .txt"""
    p = os.path.join(GDIR, name + ".txt")
    if not os.path.exists(p):
        with open(p, "w") as f:
            subprocess.run([RUDY] + [str(a) for a in args], stdout=f, check=True)
    return load(p)

def load(p):
    with open(p) as f:
        n, m = map(int, f.readline().split())
        d = np.loadtxt(f, ndmin=2)
    A = np.zeros((n, n), dtype=np.float64)
    i = d[:, 0].astype(int) - 1; j = d[:, 1].astype(int) - 1; w = d[:, 2]
    A[i, j] = w; A[j, i] = w
    return A

def cuts(spins, A_t):
    """spins: (N, agents) +/-1 tensor; returns cut per agent (float64)."""
    S = spins.to(torch.float64)
    sumA = A_t.sum()
    return ((sumA - ((A_t @ S) * S).sum(0)) / 4.0)

def run_sb(A, steps, agents, dtype=torch.float32, alpha=0.3, beta=1.0, dt=0.4, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    sb.set_env(time_step=dt, self_coupling_coefficient=alpha,
               adjacency_coupling_coefficient=beta, noise=False, zeta0=0.0)
    spins, _v, t = sb.minimize(A, domain="spin", device="cpu", dtype=dtype, agents=agents,
                               max_steps=steps, verbose=False, early_stopping=False, best_only=False)
    if spins.dim() == 1:
        spins = spins.reshape(-1, 1)
    elif spins.shape[0] != A.shape[0]:
        spins = spins.t()
    return spins, t

def eta(cut, A, ref):
    e2 = A.sum() / 4.0   # expected cut of a uniformly random partition = W/2, W = sum(A)/2
    return (cut - e2) / (ref - e2)

import csv as _csv
def load_refs():
    """Best-found reference per graph: max over the repo's standard and course-grain reference files."""
    r = {}
    for f in ("standard_ground_truths.csv", "course_grain_ground_truths.csv"):
        for d in _csv.DictReader(open(f"{SB_REPO}/{f}")):
            r[d['Name']] = max(r.get(d['Name'], 0.0), float(d['MAXCUT']))
    return r
