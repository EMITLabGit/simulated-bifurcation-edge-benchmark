"""Three solvers on one Ising form: maximise G(s) = 1/2 s'Js + h's (zero-diagonal symmetric J).
MAXCUT is J = -A, h = 0, and then eta = G/G_ref equals the paper's (C - W/2)/(C_ref - W/2).
tabu, sa: rules of heuristics.py / run6_sa (1-flip tabu with aspiration; SA with sequential sweeps, one T per sweep).
sb: rules of sb_fast.py (cc = constant pump, bsb = ballistic) and of mimo_ising.py for the constant field."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
import math, numpy as np, numba as nb

def gain(J, h, S):
    """S (N,) or (N, R) of +-1. Recomputed from J and h, no solver state."""
    S = np.asarray(S, np.float32); S2 = S[:, None] if S.ndim == 1 else S
    g = 0.5 * np.einsum("ij,ij->j", S2.astype(np.float64), (J @ S2).astype(np.float64)) + h @ S2.astype(np.float64)
    return g[0] if S.ndim == 1 else g

@nb.njit(cache=True, fastmath=True)
def _field(J, h, s):
    n = s.size; f = np.empty(n)
    for i in range(n):
        a = 0.0
        for j in range(n): a += J[i, j] * s[j]
        f[i] = a + h[i]
    return f

@nb.njit(cache=True, fastmath=True)
def tabu(J, h, s0, moves, tenure, jit, seed, cps):
    """Returns best G (relative to G(s0)) at each checkpoint, and best spins."""
    np.random.seed(seed); n = s0.size; s = s0.copy(); f = _field(J, h, s)
    until = np.zeros(n, np.int64); g = 0.0; best = 0.0; bs = s.copy(); out = np.zeros(cps.size); k = 0; key = np.empty(n)
    for m in range(moves):
        for i in range(n): key[i] = -2.0 * s[i] * f[i]
        bi = -1; bd = -1e300; need = best - g + 1e-7
        for i in range(n):
            if key[i] > bd and (until[i] <= m or key[i] > need): bd = key[i]; bi = i
        if bi < 0: continue
        c = -2.0 * s[bi]; r = J[bi]
        for j in range(n): f[j] += c * r[j]
        s[bi] = -s[bi]; g += bd; until[bi] = m + tenure + np.random.randint(jit)
        if g > best + 1e-7: best = g; bs[:] = s
        while k < cps.size and cps[k] == m + 1: out[k] = best; k += 1
    return out, bs

@nb.njit(cache=True, fastmath=True)
def sa(J, h, s0, sweeps, T0, T1, seed):
    """T is on the paper's scale (cut gain d = half the change in G). Returns best G - G(s0), best spins, accepted flips."""
    np.random.seed(seed); n = s0.size; s = s0.copy(); f = _field(J, h, s); g = 0.0; best = 0.0; bs = s.copy(); acc = 0
    for k in range(sweeps):
        T = T0 * (T1 / T0) ** (k / (sweeps - 1)) if sweeps > 1 else T1
        for i in range(n):
            d = -s[i] * f[i]
            if d >= 0 or np.random.random() < math.exp(d / T):
                c = -2.0 * s[i]; r = J[i]
                for j in range(n): f[j] += c * r[j]
                s[i] = -s[i]; g += 2.0 * d; acc += 1
                if g > best + 1e-7: best = g; bs[:] = s
    return best, bs, acc

def sb(J, h, K, dt, agents, seed, variant="bsb", alpha=0.3, beta=1.0, amp=1.0):
    """Final spins (N, agents). c0 = sqrt(N-1)/(2||J||_F) as in the paper."""
    n = J.shape[0]; rng = np.random.default_rng(seed)
    c = 0.5 * math.sqrt(n - 1) / math.sqrt(float((J.astype(np.float64) ** 2).sum())) * (beta if variant == "cc" else 1.0)
    Js = (J * np.float32(dt * c)).astype(np.float32); hs = (h * dt * c).astype(np.float32)[:, None]; hf = bool(np.any(h))
    x = (rng.random((n, agents), np.float32) * 2 - 1) * np.float32(amp); y = (rng.random((n, agents), np.float32) * 2 - 1) * np.float32(amp)
    for k in range(K):
        y += np.float32(-dt * alpha if variant == "cc" else -dt * (1 - k / K)) * x
        y += Js @ x
        if hf: y += hs
        x += np.float32(dt) * y
        y[np.abs(x) > 1] = 0; np.clip(x, -1, 1, out=x)
    return np.where(x >= 0, 1.0, -1.0).astype(np.float32)

def sigma(J):
    n = J.shape[0]; o = J[~np.eye(n, dtype=bool)]; return float(o.std())
def lam(J):
    """c|lambda_min(J)|, c lambda_max(J)."""
    from scipy.sparse.linalg import eigsh
    n = J.shape[0]; c = 0.5 * math.sqrt(n - 1) / math.sqrt(float((J.astype(np.float64) ** 2).sum())); D = J.astype(np.float64)
    return c * abs(eigsh(D, 1, which="SA", return_eigenvectors=False)[0]), c * eigsh(D, 1, which="LA", return_eigenvectors=False)[0]
def spins(n, seed): return np.where(np.random.default_rng(seed).random(n) < .5, -1.0, 1.0)
