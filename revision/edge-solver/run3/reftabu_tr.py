import numpy as np, numba as nb
@nb.njit(cache=True)
def tabu_ref_tr(A, s0, moves, tenure, trand, checkpoints):
    """heuristics.tabu (float64, unoptimized) with given start and tenure-random array."""
    n = A.shape[0]; s = s0.astype(np.float64)
    h = A @ s; cut = (A.sum() - (h * s).sum()) / 4.0; best = cut
    until = np.zeros(n, dtype=np.int64); out = np.empty(checkpoints.size); k = 0
    for m in range(moves):
        bi = -1; bd = -1e300
        for i in range(n):
            d = s[i] * h[i]
            if (until[i] <= m or cut + d > best) and d > bd:
                bd = d; bi = i
        si = s[bi]
        for j in range(n): h[j] -= 2.0 * si * A[bi, j]
        s[bi] = -si; cut += bd
        until[bi] = m + tenure + trand[m]
        if cut > best: best = cut
        while k < checkpoints.size and checkpoints[k] == m + 1:
            out[k] = best; k += 1
    return out
