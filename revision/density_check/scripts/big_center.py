from density import *
def one(a):
    g, nm = a; n = 4500; J = make("01", .5, n, g); h = np.zeros(n); lo, _ = lam(J); T0 = .25 * n ** .5
    if nm == "ref": return g, nm, 0, max(gain(J, h, sa(J, h, spins(n, 900 + r), 4096, T0, .1 * T0, r)[1]) for r in range(6))
    C = J - np.float32(J[~np.eye(n, dtype=bool)].mean()); np.fill_diagonal(C, 0); K = nm
    return g, "centered", K, gain(J, h, sb(C, h, K, .9 * 2 / 2 ** .5 if False else 1.0, 64, K)).reshape(-1, 32).max(1)
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, [(g, k) for g in (0, 1) for k in ("ref", 400, 200, 100)]))
    ref = {g: v for g, nm, K, v in R if nm == "ref"}
    for g, nm, K, v in R:
        if nm != "ref": ref[g] = max(ref[g], v.max())
    for g, nm, K, v in R: print(g, nm, K, np.round(v / ref[g], 4))
