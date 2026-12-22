"""Plain reference SA, written from the algorithm statement only (no numba, no tricks), float/int Python.
Uses the same splitmix64 stream as sa6_c.c, so it must make exactly the same proposals and decisions.
refsa(A, s0, sweeps, T0, T1, seed, order) -> (best_cut, best_spins)."""
import math
M64 = (1 << 64) - 1
def splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & M64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return state, z ^ (z >> 31)
def refsa(A, s0, sweeps, T0, T1, seed, order=1):
    """A: list of lists (0/1). Recomputes the flip gain from A directly (O(N) per proposal), no local-field cache."""
    n = len(A); s = list(s0)
    def cut(sp): return sum(A[i][j] for i in range(n) for j in range(i + 1, n) if sp[i] != sp[j])
    c = cut(s); best = c; best_s = list(s)
    total = sweeps * n; rho = math.pow(T1 / T0, 1.0 / max(1, total - 1)); T = T0; st = seed
    for t in range(total):
        if order == 0:                      # random site, temperature lowered every step
            st, r = splitmix64(st)
            i = ((r >> 32) * n) >> 32
            Tt = T
        else:                               # sites in order, one temperature per sweep
            k, i = divmod(t, n)
            Tt = T0 * math.pow(T1 / T0, k / (sweeps - 1)) if sweeps > 1 else T1
        # gain of flipping i = (edges to same side) - (edges to other side)
        d = sum(A[i][j] for j in range(n) if j != i and s[j] == s[i]) - sum(A[i][j] for j in range(n) if s[j] != s[i])
        ok = d >= 0
        if not ok:
            st, r2 = splitmix64(st)
            u = (r2 >> 11) * 2.0 ** -53
            ok = u < math.exp(d / Tt)
        if ok:
            s[i] = -s[i]; c += d
            if c > best: best = c; best_s = list(s)
        T *= rho
    assert cut(best_s) == best
    return best, best_s
