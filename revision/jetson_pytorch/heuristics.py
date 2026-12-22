"""Classical MAXCUT baselines on dense graphs (numba, single core, CPU):
simulated annealing (SA) and 1-flip tabu search, both O(N) per move via local fields.
Same code runs on the Jetson's Arm CPU (numba supports aarch64)."""
import numpy as np, numba as nb

@nb.njit(cache=True)
def _cut(A, s):
    n = s.size; c = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if s[i] != s[j]: c += A[i, j]
    return c

@nb.njit(cache=True)
def sa(A, sweeps, T0, T1, seed):
    """Metropolis SA, geometric schedule from T0 to T1 over `sweeps` sweeps of N proposals.
    Returns best cut seen."""
    np.random.seed(seed); n = A.shape[0]
    s = np.where(np.random.rand(n) < 0.5, -1.0, 1.0)
    h = A @ s
    cut = _cut(A, s); best = cut
    total = sweeps * n; r = (T1 / T0) ** (1.0 / max(1, total - 1)); T = T0
    for t in range(total):
        i = np.random.randint(n)
        d = s[i] * h[i]                          # cut gain of flipping i
        if d >= 0 or np.random.rand() < np.exp(d / T):
            si = s[i]
            for j in range(n): h[j] -= 2.0 * si * A[i, j]   # row i (A symmetric): contiguous reads
            s[i] = -si; cut += d
            if cut > best: best = cut
        T *= r
    return best

@nb.njit(cache=True)
def tabu(A, moves, tenure, seed, checkpoints):
    """1-flip tabu search with aspiration. Returns best cut at each checkpoint (move counts)."""
    np.random.seed(seed); n = A.shape[0]
    s = np.where(np.random.rand(n) < 0.5, -1.0, 1.0)
    h = A @ s; cut = _cut(A, s); best = cut
    until = np.zeros(n, dtype=np.int64)
    out = np.empty(checkpoints.size); k = 0
    for m in range(moves):
        bi = -1; bd = -1e300
        for i in range(n):
            d = s[i] * h[i]
            if (until[i] <= m or cut + d > best) and d > bd:
                bd = d; bi = i
        si = s[bi]
        for j in range(n): h[j] -= 2.0 * si * A[bi, j]  # row bi (A symmetric): contiguous reads
        s[bi] = -si; cut += bd
        until[bi] = m + tenure + np.random.randint(10)
        if cut > best: best = cut
        while k < checkpoints.size and checkpoints[k] == m + 1:
            out[k] = best; k += 1
    return out
