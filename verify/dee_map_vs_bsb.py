"""
dee_map_vs_bsb.py -- Sanity check: the discrete thresholded map of Dee et al.
(TCAS-I 2024, deeCIM) vs our continuous bSB formulation, on the SAME 60-node,
50%-density graph. Backs the Section V contrast paragraph and the zeta
discussion in Test Setup. Pure NumPy; runs in seconds on any machine.

Findings (2026-07-18, seeds as below):
  1. REVERSED alpha/beta relation.
     - Dee map x_{k+1} = sign(a*x - b*Jx + zeta): settles only when self-feedback
       dominates; reproduces their empirical bound a/b >= 1.5*sigma + 3
       (onset ~3 at sigma=0, ~9 at sigma=4, 100% settle exactly at a/b=14 at
       sigma=8). Below the bound: mass oscillation (their Fig. 2 left).
     - Continuous bSB (this work): converges only when COUPLING dominates;
       transition onset at beta = 2*alpha, operating point beta/alpha=3.3
       converges, quality collapses at beta=8 (integrator stability limit).
       At Dee's regime (a/b=14) bSB does not bifurcate: mean cut 446, equal to
       the discrete map's noiseless frozen quality (445).
  2. ZETA role flips.
     - Dee map NEEDS noise for quality: best cut 482 with sigma=8 vs 445 without
       (thresholding freezes state; noise is the only escape mechanism).
     - bSB reaches best-known 530 with ZERO noise (mean 526, within-2% fraction
       55/90/99% at 30/60/100 iters; best-of-32 batch ~100% at 30 iters).
       Exploration comes from the random initial trajectories.
"""
import numpy as np

rng = np.random.default_rng(0)
N = 60
J = (rng.random((N, N)) < 0.5).astype(float)
J = np.triu(J, 1); J = J + J.T
sumJ = J.sum()

def cut_of(s):
    return 0.25 * (sumJ - s @ J @ s)

# ---------------- Dee et al. discrete thresholded map (their Eq. 2) ----------
def dee_map(alpha, beta, sigma, iters=30, trials=100, seed=1):
    r = np.random.default_rng(seed)
    settled = 0; cuts = []
    for t in range(trials):
        x = r.choice([-1.0, 1.0], N)
        for k in range(iters):
            zeta = r.normal(0, sigma, N) if sigma > 0 else 0.0
            xn = np.where(alpha * x - beta * (J @ x) + zeta >= 0, 1.0, -1.0)
            if np.array_equal(xn, x):
                settled += 1; break
            x = xn
        cuts.append(cut_of(x))
    return settled / trials, float(np.mean(cuts)), float(np.max(cuts))

# ---------------- our continuous bSB (Frobenius-normalized coupling) ---------
BSTAR = 0.5 * np.sqrt(N - 1) / np.linalg.norm(J)   # = Goto's c0

def bsb(alpha, beta, dt=0.5, iters=30, trials=100, seed=1):
    r = np.random.default_rng(seed)
    bs = beta * BSTAR
    x = r.uniform(-0.1, 0.1, (trials, N)); y = r.uniform(-0.1, 0.1, (trials, N))
    for k in range(iters):
        y += dt * (-alpha * x - bs * (x @ J))
        x += dt * y
        wall = np.abs(x) > 1
        x = np.clip(x, -1, 1); y[wall] = 0.0
    s = np.where(x >= 0, 1.0, -1.0)
    return 0.25 * (sumJ - np.einsum('ti,ij,tj->t', s, J, s))

if __name__ == "__main__":
    print("== Dee map: settle% / mean cut (their bound: a/b >= 1.5*sigma+3, cap ~14)")
    print(f"{'a/b':>6} | " + " | ".join(f"sigma={s}" for s in (0, 4, 8)))
    for a in (1, 3, 5, 8, 10, 14, 20, 30):
        row = []
        for s in (0, 4, 8):
            st, mc, _ = dee_map(a, 1.0, s)
            row.append(f"{100*st:4.0f}% {mc:4.0f}")
        print(f"{a:>6} | " + " | ".join(row))

    ref = bsb(0.3, 1.0, iters=200, trials=4000, seed=7).max()
    print(f"\n== bSB (zeta=0), reference best cut = {ref:.0f}")
    print(f"{'alpha':>6} {'beta':>6} {'b/a':>6} | {'mean':>5} {'best':>5} {'>=98%ref':>8}")
    for a, b in [(1.0, 0.07), (0.3, 0.15), (0.3, 0.3), (0.3, 0.6),
                 (0.3, 1.0), (0.3, 2.0), (0.3, 8.0)]:
        c = bsb(a, b)
        print(f"{a:>6} {b:>6} {b/a:>6.2f} | {c.mean():>5.0f} {c.max():>5.0f} "
              f"{100*np.mean(c >= 0.98*ref):>7.0f}%")

    print("\n== bSB convergence vs iterations at operating point (0.3, 1.0)")
    for it in (30, 60, 100):
        c = bsb(0.3, 1.0, iters=it)
        p = np.mean(c >= 0.98 * ref)
        print(f"iters={it:>3}: mean {c.mean():.0f}  best {c.max():.0f}  "
              f"within-2%: {100*p:.0f}%  best-of-32: {100*(1-(1-p)**32):.2f}%")
