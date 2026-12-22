"""Is a 50% 0/1 graph a good stand-in for a MIMO detection problem of the same size?
python mimo_family.py OUTDIR workers.  All solvers start from random states (SB from +-0.1), so only the instances differ."""
import sys, csv, time; from solvers import *
from concurrent.futures import ProcessPoolExecutor
def mimo(Nt, m, snr_db, rng, Nr=None, rho=0.0):
    """m spins per real dimension (1 QPSK, 2 16-QAM, 6 4096-QAM). J = -2 offdiag(Q), h = 2b as in mimo_ising.py."""
    Nr = Nr or Nt; H = (rng.standard_normal((Nr, Nt)) + 1j * rng.standard_normal((Nr, Nt))) / 2 ** .5
    if rho:
        ex = lambda n: np.linalg.cholesky(rho ** abs(np.subtract.outer(np.arange(n), np.arange(n))))
        H = ex(Nr) @ H @ ex(Nt).T
    Hr = np.block([[H.real, -H.imag], [H.imag, H.real]]); w = 2.0 ** np.arange(m - 1, -1, -1); c = 1 / math.sqrt(2 * (w ** 2).sum())
    T = np.hstack([c * x * np.eye(2 * Nt) for x in w]); s = rng.choice([-1., 1.], 2 * Nt * m); s2 = Nt / 10 ** (snr_db / 10)
    y = Hr @ (T @ s) + rng.standard_normal(2 * Nr) * math.sqrt(s2 / 2); A = Hr @ T; Q = A.T @ A; b = A.T @ y
    J = -2 * Q; np.fill_diagonal(J, 0); J = ((J + J.T) / 2)
    xm = np.linalg.solve(Hr.T @ Hr + s2 * np.eye(2 * Nt), Hr.T @ y); top = 2 ** m - 1
    lv = np.clip(np.round((xm / c + top) / 2), 0, top).astype(int)
    sm = np.concatenate([2.0 * ((lv >> (m - 1 - k)) & 1) - 1 for k in range(m)])
    return J.astype(np.float32), 2 * b, s, sm
def inst(fam, N, rng):
    z = np.zeros(N)
    if fam.startswith("mimo"):
        _, m, snr, f = fam.split("_"); J, h, s, sm = mimo(N // (2 * int(m)), int(m), float(snr), rng)
        return (J, h, s, sm) if f == "h" else (J, z, None, None)
    k, p = fam.split("_"); p = float(p); W = (rng.random((N, N)) < p).astype(np.float32)
    if k == "pm1": W *= np.where(rng.random((N, N)) < .5, -1, 1).astype(np.float32)
    if k == "gauss": W = rng.standard_normal((N, N)).astype(np.float32)
    W = np.triu(W, 1); return -(W + W.T), z, None, None
def job(a):
    fam, N, i, large = a; rng = np.random.default_rng([N, i, sum(map(ord, fam))]); J, h, st, sm = inst(fam, N, rng); sg = sigma(J)
    lim = 2 / math.sqrt(1 + lam(J)[0]); dt = min(1.0, .9 * lim); ten = max(2, N // 8) if N <= 64 else N // 20; jit = 3 if N <= 64 else 10
    T0 = .5 * sg * N ** .5; S = {}; R = 4
    for M in ((N // 2, N, 2 * N, 4 * N) if not large else (N // 2, N, 4 * N, 16 * N)):
        S["tabu", M / N] = [tabu(J, h, spins(N, [i, r]), M, ten, jit, r, np.array([M]))[1] for r in range(R)]
    for sw in ((2, 4, 8, 16) if not large else (8, 16, 64, 256)): S["SA", sw] = [sa(J, h, spins(N, [i, r]), sw, T0, .1 * T0, r)[1] for r in range(R)]
    for K in (25, 50, 100, 200): S["SB", K] = list(sb(J, h, K, dt, R, i, amp=.1).T)
    pool = [tabu(J, h, spins(N, [9, r]), (60 if N <= 64 else 64) * N, ten, jit, r, np.array([1]))[1] for r in range(12 if N <= 64 else 3)]
    pool += [sa(J, h, spins(N, [8, r]), 256 if N <= 64 else 2048, T0, .05 * T0, r)[1] for r in range(12 if N <= 64 else 3)]
    if st is not None: pool += [st, sm]
    P = np.array(pool + [x for v in S.values() for x in v]).T; g = gain(J, h, P); ref = g.max(); so = P[:, g.argmax()]; tol = 1e-5 * abs(ref); out = []
    if st is not None: S["MMSE", 0] = [sm]
    gm = gain(J, h, sm) if st is not None else np.nan
    for (sv, wk), v in S.items():
        V = np.array(v).T; G = gain(J, h, V); d = V != so[:, None]
        if not h.any(): d = np.minimum(d.mean(0), 1 - d.mean(0))
        else: d = d.mean(0)
        out.append([fam, N, i, sv, wk, len(G), G.mean() / ref, (G >= ref - tol).mean(), d.mean(), (V != st[:, None]).mean() if st is not None else np.nan, (ref - G.mean()) / (ref - gm) if ref > gm + tol else np.nan, dt])
    return out
def stats():
    """Structure of the MIMO couplings themselves."""
    rng = np.random.default_rng(5); print("case, N, exact density %, mean/sd of weights, |J|>max/127 %, |J|>max/7 %, c|lmin|, c lmax, rms field / rms local coupling")
    for nm, Nt, m, Nr, rho in (("16x16 QPSK", 16, 1, 16, 0), ("32x32 QPSK", 32, 1, 32, 0), ("16x16 16QAM", 16, 2, 16, 0), ("16x32 QPSK", 16, 1, 32, 0), ("16x64 QPSK", 16, 1, 64, 0), ("16x16 QPSK corr .7", 16, 1, 16, .7), ("64x64 4096QAM", 64, 6, 64, 0)):
        r = []
        for _ in range(100 if Nt < 64 else 5):
            J, h, _, _ = mimo(Nt, m, 10, rng, Nr, rho); n = len(J); o = J[~np.eye(n, dtype=bool)]; a = abs(o); mx = a.max()
            r.append([(a > 1e-5 * mx).mean() * 100, o.mean() / o.std(), (a > mx / 127).mean() * 100, (a > mx / 7).mean() * 100, *lam(J), h.std() / (o.std() * n ** .5)])
        print(nm, n, *np.round(np.mean(r, 0), 3), sep=", ")
if __name__ == "__main__":
    out = sys.argv[1]; stats(); job(("01_.5", 32, 0, False)); fam = ["01_.5", "01_.97", "pm1_1", "gauss_1"]
    J1 = [(f, 32, i, False) for f in fam + ["mimo_1_10_J", "mimo_1_10_h"] for i in range(400)] + [(f, 64, i, False) for f in fam + ["mimo_1_10_J", "mimo_1_10_h", "mimo_2_22_h"] for i in range(400)]
    J2 = [(f, n, i, True) for n, fs in ((128, ["01_.5", "gauss_1", "mimo_1_10_h"]), (256, ["01_.5", "gauss_1", "mimo_2_20_h"]), (768, ["01_.5", "gauss_1", "mimo_1_10_h", "mimo_6_44_h"])) for f in fs for i in range(10)]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex, open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow("family,N,inst,solver,work,runs,eta,Popt,spin_diff_from_best,BER_spin,excess_vs_mmse,dt".split(","))
        for o in ex.map(job, J1 + J2, chunksize=4): w.writerows(o)
    print("DONE")
