"""Exact ML for 32x32 QPSK by sphere decoding with SQRD column ordering and an initial radius
from a strong tabu solution (best of 4 tabu runs at 4N from the MMSE start). The search still proves ML:
it returns the best leaf within the radius, which includes the tabu point. Capped problems are reported.
Same channels as ber_qpsk32.csv (rng seed 7000 + snr + 100*Nt)."""
import sys, time, numpy as np, numba as nb
from mimo_ising import gen_batch, mmse_detect, to_ising, xr_to_spins, spins_to_bits, xr_to_bits, spins_to_xr

@nb.njit(fastmath=True)
def tabu_ising(J, h, s0, moves, tenure, seed):
    np.random.seed(seed); B, N = s0.shape; out = np.empty_like(s0)
    for b in range(B):
        s = s0[b].copy(); f = J[b] @ s + h[b]
        E = -0.5 * (s @ (J[b] @ s)) - h[b] @ s; best = E; bs = s.copy()
        until = np.zeros(N, np.int64)
        for m in range(moves):
            bi = -1; bg = -1e300
            for i in range(N):
                g = -2.0 * s[i] * f[i]
                if (until[i] <= m or E - g < best) and g > bg: bg = g; bi = i
            si = s[bi]
            for j in range(N): f[j] -= 2.0 * si * J[b, bi, j]
            s[bi] = -si; E -= bg
            until[bi] = m + tenure + np.random.randint(3)
            if E < best: best = E; bs[:] = s
        out[b] = bs
    return out

@nb.njit
def sd_init(R, z, alph, max_nodes, xinit, dinit):
    n = R.shape[0]; A = alph.shape[0]
    x = np.zeros(n); best = xinit.copy(); best_d = dinit * (1 + 1e-12)
    order = np.zeros((n, A), dtype=np.int64); pos = np.zeros(n, dtype=np.int64); pd = np.zeros(n + 1)
    k = n - 1; nodes = 0; capped = False
    while True:
        if pos[k] == 0:
            c = z[k]
            for j in range(k + 1, n): c -= R[k, j] * x[j]
            c /= R[k, k]
            dist = np.empty(A)
            for a in range(A): dist[a] = abs(alph[a] - c)
            order[k] = np.argsort(dist)
        if pos[k] >= A:
            pos[k] = 0; k += 1
            if k == n: break
            continue
        a = order[k, pos[k]]; pos[k] += 1; x[k] = alph[a]
        r = z[k]
        for j in range(k, n): r -= R[k, j] * x[j]
        dk = pd[k + 1] + r * r; nodes += 1
        if dk >= best_d:
            pos[k] = 0; k += 1
            if k == n: break
            continue
        if k == 0:
            best_d = dk; best[:] = x; continue
        pd[k] = dk; k -= 1
        if nodes > max_nodes: capped = True; break
    return best, nodes, capped

def sqrd(H):
    """Sorted QR (Wuebben et al.): weakest column first, so the strongest are searched first."""
    m, n = H.shape; Q = H.copy(); R = np.zeros((n, n)); p = np.arange(n); nrm = (Q ** 2).sum(0)
    for i in range(n):
        k = i + int(np.argmin(nrm[i:]))
        Q[:, [i, k]] = Q[:, [k, i]]; R[:, [i, k]] = R[:, [k, i]]; nrm[[i, k]] = nrm[[k, i]]; p[[i, k]] = p[[k, i]]
        R[i, i] = np.sqrt(nrm[i]); Q[:, i] /= R[i, i]
        for j in range(i + 1, n):
            R[i, j] = Q[:, i] @ Q[:, j]; Q[:, j] -= R[i, j] * Q[:, i]; nrm[j] -= R[i, j] ** 2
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

B = int(sys.argv[1]); cfg = sys.argv[2]; cap = int(sys.argv[3]); snrs = [int(x) for x in sys.argv[4].split(",")]
mod, Nt = {"qpsk16": ("qpsk", 16), "qpsk32": ("qpsk", 32), "qam16": ("16qam", 16)}[cfg]
N = 2 * Nt if mod == "qpsk" else 4 * Nt
alph = np.array([-1.0, 1.0]) / np.sqrt(2) if mod == "qpsk" else np.array([-3.0, -1, 1, 3]) / np.sqrt(10)
print("cfg,snr_db,B,bits,mmse,tabu_m2N,kbest64,ml,ml_capped_frac,t_s", flush=True)
for snr in snrs:
    rng = np.random.default_rng(7000 + snr + 100 * Nt + (1 if mod != "qpsk" else 0))
    d = gen_batch(B, Nt, Nt, mod, snr, rng); bits = spins_to_bits(d["s"], mod)
    xm = mmse_detect(d); J, h, _, _ = to_ising(d); s_m = xr_to_spins(xm, mod).astype(np.float64); ten = max(2, N // 8)
    s2 = tabu_ising(J, h, s_m, 2 * N, ten, 1); x2 = spins_to_xr(s2, mod)
    xk, _ = kbest(d, 64)
    cost = lambda xr: ((d["yr"] - np.einsum("bij,bj->bi", d["Hr"], xr)) ** 2).sum(1)
    xi_all = np.where((cost(xk) < cost(x2))[:, None], xk, x2)
    t0 = time.time(); out = np.zeros((B, Nt * 2)); capped = np.zeros(B, bool)
    for b in range(B):
        Q, R, p = sqrd(d["Hr"][b]); z = Q.T @ d["yr"][b]
        xi = xi_all[b][p]; di = ((z - R @ xi) ** 2).sum()
        xb, nodes, capped[b] = sd_init(R, z, alph, cap, xi, di)
        out[b, p] = xb
    f = lambda xr: (xr_to_bits(xr, mod) != bits).mean()
    print(f"{cfg},{snr},{B},{bits.size},{f(xm):.3e},{f(x2):.3e},{f(xk):.3e},{f(out):.3e},{capped.mean():.3e},{time.time()-t0:.1f}", flush=True)
