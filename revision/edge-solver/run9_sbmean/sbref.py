"""Plain float64 reference for the fused kernel (numpy only) and an independent cut counter."""
import numpy as np
def cut_value(A, s):
    iu = np.triu_indices(A.shape[0], 1); return int((A[iu].astype(np.int64) * (s[iu[0]] != s[iu[1]])).sum())
def urand(seed, idx):
    M = np.uint64(0xFFFFFFFF); idx = idx.astype(np.uint64); seed = np.uint64(seed)
    h = ((idx * np.uint64(0x9E3779B1)) & M) ^ ((seed * np.uint64(0x85EBCA77) + np.uint64(0x165667B1)) & M)
    h ^= h >> np.uint64(16); h = (h * np.uint64(0x7feb352d)) & M; h ^= h >> np.uint64(15)
    h = (h * np.uint64(0x846ca68b)) & M; h ^= h >> np.uint64(16)
    return (h >> np.uint64(8)).astype(np.float32) * np.float32(1.0 / 16777216.0)
def ref_sb(A, x, y, K, variant, dt, alpha=0.3, a0=1.0):
    """The matrix is built explicitly: for bsbm the mean off-diagonal weight is subtracted and the diagonal set to 0."""
    J = -A.astype(np.float64); N = len(J)
    if variant == "bsbm": J -= J.sum() / (N * (N - 1)); np.fill_diagonal(J, 0)
    sc = 0.5 * np.sqrt(N - 1) / np.sqrt((J * J).sum()); x = x.astype(np.float64); y = y.astype(np.float64)
    for k in range(K):
        st = alpha if variant == "cc" else a0 - a0 * k / K
        y = y + dt * (-st * x + sc * (J @ x)); x = x + dt * y
        o = np.abs(x) > 1; y[o] = 0; x[o] = np.sign(x[o])
    return np.where(x >= 0, 1, -1)
def ref_run(A, seed, K, variant, dt):
    N = len(A); g = np.arange(N); return ref_sb(A, 2 * urand(seed, 2 * g) - 1, 2 * urand(seed, 2 * g + 1) - 1, K, variant, dt)
