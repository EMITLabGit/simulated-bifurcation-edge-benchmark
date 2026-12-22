"""SB above 50% density: (a) longer runs with the graph's own dt, (b) mean weight removed inside SB (J + p(11'-I)), scored on the original graph."""
import sys; from density import *
def one(a):
    n, p, g = a; J = make("01", p, n, g); h = np.zeros(n); sg = sigma(J); T0 = .5 * sg * n ** .5; lo, hi = lam(J)
    C = J - np.float32(J[~np.eye(n, dtype=bool)].mean()); np.fill_diagonal(C, 0); lc, _ = lam(C); r = []
    gs = [gain(J, h, sa(J, h, spins(n, 900 + r_), 4096, T0, .1 * T0, 900 + r_)[1]) for r_ in range(8)]
    for nm, M, l in (("plain", J, lo), ("mean removed", C, lc)):
        d = min(1., 1.8 / math.sqrt(1 + l))
        for K in (100, 200, 400, 800, 1600):
            if nm != "plain" and K > 400: continue
            r.append((nm, K, d, gain(J, h, sb(M, h, K, d, 128, K)).reshape(-1, 32).max(1)))
        r.append((nm + " cc K52", 52, .4, gain(J, h, sb(M, h, 52, .4, 32, 5, "cc"))))
    ref = max(gs + [x[3].max() for x in r]); return [(n, p, nm, K, round(d, 3), x / ref) for nm, K, d, x in r]
if __name__ == "__main__":
    jobs = [(n, p, g) for n in (2000, 1000) for p in (.5, .75, .9) for g in range(3)]; one((100, .5, 0)); acc = {}
    with ProcessPoolExecutor(4) as ex:
        for o in ex.map(one, jobs):
            for n, p, nm, K, d, e in o: acc.setdefault((n, p, nm, K, d), []).append(e)
    seen = {}
    print("N,p,variant,K,dt,eta_mean(best of 32; cc: single),P(eta>=.99)")
    for k, v in sorted(acc.items(), key=lambda t: t[0][:4]): e = np.concatenate(v); print(*k, f"{e.mean():.3f}", f"{(e >= .99).mean():.2f}", sep=",")
