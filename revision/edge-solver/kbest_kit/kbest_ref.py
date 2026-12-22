"""sqrd and kbest copied unchanged from edge-solver/ber/kbest.py (the BER reference)."""
import numpy as np
def sqrd(H):
    """Sorted QR (Wubben et al. 2001): greedily pick the column of least remaining norm, so the last-detected
    (first in the K-best tree, top level) layers are the strongest."""
    m, n = H.shape; Q = H.astype(float).copy(); R = np.zeros((n, n)); p = np.arange(n)
    for i in range(n):
        k = i + np.argmin((Q[:, i:] ** 2).sum(0))
        Q[:, [i, k]] = Q[:, [k, i]]; R[:, [i, k]] = R[:, [k, i]]; p[[i, k]] = p[[k, i]]
        R[i, i] = np.linalg.norm(Q[:, i]); Q[:, i] /= R[i, i]
        for j in range(i + 1, n):
            R[i, j] = Q[:, i] @ Q[:, j]; Q[:, j] -= R[i, j] * Q[:, i]
    return Q, R, p
def kbest(d, K):
    mod = d["mod"]; A = np.array([-1.0, 1.0]) / np.sqrt(2) if mod == "qpsk" else np.array([-3.0, -1, 1, 3]) / np.sqrt(10)
    B, m, n = d["Hr"].shape; Rs = np.zeros((B, n, n)); zs = np.zeros((B, n)); ps = np.zeros((B, n), int)
    for b in range(B):
        Q, R, p = sqrd(d["Hr"][b]); Rs[b] = R; zs[b] = Q.T @ d["yr"][b]; ps[b] = p
    X = np.zeros((B, 1, n)); M = np.zeros((B, 1)); nA = len(A)
    for l in range(n - 1, -1, -1):
        intf = np.einsum("bj,bkj->bk", Rs[:, l, l + 1:], X[:, :, l + 1:])          # (B,k)
        r = zs[:, l, None, None] - intf[:, :, None] - Rs[:, l, l, None, None] * A[None, None, :]   # (B,k,nA)
        Mc = (M[:, :, None] + r ** 2).reshape(B, -1)
        kk = min(K, Mc.shape[1]); sel = np.argsort(Mc, axis=1, kind="stable")[:, :kk]
        par, sym = sel // nA, sel % nA
        X = np.take_along_axis(X, par[:, :, None], axis=1).copy(); X[:, :, l] = A[sym]
        M = np.take_along_axis(Mc, sel, axis=1)
    xp = X[:, 0, :]; xr = np.zeros_like(xp); np.put_along_axis(xr, ps, xp, axis=1)
    mults = sum(min(K, nA ** (n - l)) * (n - 1 - l) + min(K, nA ** (n - 1 - l)) * nA for l in range(n))
    return xr, mults
