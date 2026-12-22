import sys, numpy as np, numba as nb; sys.path.insert(0, sys.argv[1])
from csa import CSA, schedule
def recount(A, s):
    i, j = np.nonzero(np.triu(A, 1)); return int((s[i] != s[j]).sum())
@nb.njit(cache=True)
def brute(A):
    n = A.shape[0]; s = np.ones(n, np.int64); h = A.sum(1); cut = 0; best = 0
    for k in range(1, 1 << (n - 1)):
        i = 0
        while not (k >> i) & 1: i += 1
        d = s[i] * h[i]; cut += d
        for j in range(n): h[j] -= 2 * s[i] * A[i, j]
        s[i] = -s[i]
        if cut > best: best = cut
    return best
hit = tot = 0
for n in (16, 20, 24):
    for g in range(4):
        rng = np.random.default_rng(900 + 10 * n + g); U = np.triu(rng.random((n, n)) < 0.5, 1); A = (U | U.T).astype(np.int64)
        opt = brute(A); A8 = A.astype(np.int8); T0, T1 = schedule(n); C = CSA(n, 64); best = 0
        for r in range(20):
            for order in (0, 1):
                b, s, _ = C.run(A8, np.where(np.random.default_rng(r).random(n) < .5, -1, 1).astype(np.int32), 64, T0, T1, 31 + r, order)
                assert recount(A, s) == b and b <= opt; best = max(best, b)
        hit += best == opt; tot += 1
print(f"exact optimum (brute force, 16-24 nodes): SA best of 20x2 runs hits it on {hit}/{tot}; no cut above optimum; every cut recounted")
d = np.load(sys.argv[2] if len(sys.argv) > 2 else 'n60.npz'); ref = d['ref']; eq = above = 0
for g in range(100):
    U = np.triu(np.random.default_rng(60000 + g).random((60, 60)) < 0.5, 1); A = (U | U.T).astype(np.int8); C = CSA(60, 256); T0, T1 = schedule(60); best = 0
    for r in range(20):
        b, s, _ = C.run(A, np.where(np.random.default_rng(r).random(60) < .5, -1, 1).astype(np.int32), 256, T0, T1, 77 + r, 1)
        assert recount(A, s) == b; best = max(best, b)
    eq += best == ref[g]; above += best > ref[g]
print(f"N=60 set (100 graphs): SA best of 20 equals the stored ground state on {eq}/100, above it on {above}/100")
