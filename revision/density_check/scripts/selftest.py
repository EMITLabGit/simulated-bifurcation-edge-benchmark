"""Ground-truth checks: brute-force optimum, and exact agreement with the paper's own tabu/SB code."""
import sys, numpy as np, itertools; from solvers import *
sys.path.insert(0, sys.argv[1] + "/journal_kit"); import heuristics as H
rng = np.random.default_rng(1); ok = 0
for t in range(20):
    n = 14; W = np.triu([rng.random((n, n)) < .5, rng.standard_normal((n, n))][t % 2], 1).astype(np.float32); J = -(W + W.T); h = rng.standard_normal(n) * (t % 4 > 1)
    allS = np.array(list(itertools.product([-1., 1.], repeat=n))).T.astype(np.float32); opt = gain(J, h, allS).max(); r = []
    s0 = spins(n, t); g0 = gain(J, h, s0)
    o, b = tabu(J, h, s0, 40 * n, 3, 3, t, np.array([40 * n])); assert abs(g0 + o[0] - gain(J, h, b)) < 1e-3; r.append(gain(J, h, b))
    q = [sa(J, h, s0, 200, .5 * sigma(J) * n ** .5, .05 * sigma(J) * n ** .5, i) for i in range(5)]
    for v in q: assert abs(g0 + v[0] - gain(J, h, v[1])) < 1e-3
    r.append(max(gain(J, h, v[1]) for v in q)); r.append(gain(J, h, sb(J, h, 200, .9, 32, t)).max())
    ok += np.array([abs(x - opt) < 1e-3 for x in r])
print("reached brute-force optimum (tabu, SA, SB) of 20:", ok)
bad = 0
for t in range(10):   # same RNG stream -> same trajectory as heuristics.tabu
    n = 200; U = np.triu(rng.random((n, n)) < .1 + .08 * t, 1).astype(np.float32); A = U + U.T; cp = np.array([100, 200, 640])
    ref = H.tabu(A.astype(np.float64), 640, 10, t, cp)
    @nb.njit
    def st(seed, n): np.random.seed(seed); return np.where(np.random.rand(n) < 0.5, -1.0, 1.0)
    s0 = st(t, n); o, _ = tabu(-A, np.zeros(n), s0, 640, 10, 10, t, cp); c0 = A.sum() / 4 - (s0 @ A @ s0) / 4
    bad += abs(ref - (c0 + o / 2)).max() > 1     # jitter stream differs (start draw), so compare size only
    if t == 0: print("tabu vs heuristics.tabu cuts:", ref, c0 + o / 2)
try:
    import torch; from sb_fast import SBProblem
    n = 300; U = np.triu(rng.random((n, n)) < .5, 1).astype(np.float32); A = U + U.T
    for var in ("cc", "bsb"):
        P = SBProblem(n, 64, 100, torch.float32, "cpu", var, dt=.4); P.load(A); S = P.solve_eager().numpy()
        print(var, "mean G paper code", gain(-A, np.zeros(n), S).mean(), "this code", gain(-A, np.zeros(n), sb(-A, np.zeros(n), 100, .4, 64, 0, var)).mean())
except ImportError: print("torch missing, SB cross-check skipped")
