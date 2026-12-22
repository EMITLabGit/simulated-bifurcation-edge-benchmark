"""Tabu at 0.5N moves on the Appendix C families (same instances, references and W/2 as generality.py).
Tabu = heuristics.tabu (paper's reference tabu), vectorized per move with the same RNG calls."""
import sys, numpy as np, csv
sys.path.insert(0, "/tmp/rs2/baselines")
import heuristics as H
D = sys.argv[1]
def load(p):
    with open(p) as f:
        n, m = map(int, f.readline().split()); d = np.loadtxt(f, ndmin=2)
    A = np.zeros((n, n)); i = d[:, 0].astype(int) - 1; j = d[:, 1].astype(int) - 1
    A[i, j] = d[:, 2]; A[j, i] = d[:, 2]; return A
def tabu_v(A, moves, tenure, seed, checkpoints):
    np.random.seed(seed); n = A.shape[0]
    s = np.where(np.random.rand(n) < 0.5, -1.0, 1.0)
    h = A @ s; cut = H._cut(A, s); best = cut; until = np.zeros(n, np.int64)
    out = np.empty(checkpoints.size); k = 0
    for m in range(moves):
        d = s * h; ok = (until <= m) | (cut + d > best)
        dd = np.where(ok, d, -np.inf); bi = int(np.argmax(dd)); bd = dd[bi]
        si = s[bi]; h -= 2.0 * si * A[bi]; s[bi] = -si; cut += bd
        until[bi] = m + tenure + np.random.randint(10)
        if cut > best: best = cut
        while k < checkpoints.size and checkpoints[k] == m + 1: out[k] = best; k += 1
    return out
if D == "selftest":
    rng = np.random.default_rng(1); bad = 0
    for t in range(12):
        n = 40 + 10 * t; U = np.triu(rng.random((n, n)) < 0.5, 1).astype(float)
        if t % 3 == 1: U *= np.where(rng.random((n, n)) < .5, -1, 1)
        if t % 3 == 2: U *= rng.lognormal(0, 1, (n, n))
        A = U + U.T; cp = np.array([n // 2, n, 3 * n])
        a = H.tabu(A, 3 * n, 10, t, cp); b = tabu_v(A, 3 * n, 10, t, cp); bad += not np.array_equal(a, b)
    print("selftest vectorized == heuristics.tabu:", "PASS" if bad == 0 else f"FAIL {bad}/12"); sys.exit()
ref = {r["instance"]: (float(r["ref"]), float(r["W2"]), r["eta_single_at_52"]) for r in csv.DictReader(open("/tmp/rs2/generality/generality.csv"))}
rng = lambda s: np.random.default_rng(s)
Dn = {1000: load(f"{D}/g1000.txt"), 2000: load(f"{D}/g2000.txt")}
inst = []
for n in (1000, 2000):
    inst.append((f"dense-p0.5-N{n}", Dn[n]))
    S = np.triu(np.where(rng(n).random((n, n)) < 0.5, -1.0, 1.0), 1); S = S + S.T; inst.append((f"dense-pm1-N{n}", Dn[n] * S))
    L = np.triu(rng(n + 1).lognormal(0, 1.0, (n, n)), 1); L = L + L.T; inst.append((f"dense-lognormal-N{n}", Dn[n] * L))
inst += [("sparse-d20-N1000", load(f"{D}/sp1000.txt")), ("sparse-d20-N2000", load(f"{D}/sp2000.txt")),
         ("torus-pm1-N1000", load(f"{D}/tor1000.txt")), ("torus-pm1-N2000", load(f"{D}/tor2000.txt"))]
w = csv.writer(open(f"{D}/fam_tabu.csv", "w", newline="")); R = 32
w.writerow(["instance", "N", "W2_check", "tenure", "moves", "runs", "eta_mean_0.5N", "eta_min_0.5N", "eta_mean_N", "eta_mean_3.2N", "best_cut", "ref", "above_ref", "sb_eta_at_52"])
for name, A in inst:
    n = A.shape[0]; rf, W2, sb = ref[name]; W2c = A.sum() / 4
    assert abs(W2c - W2) < 1e-6 * max(1, abs(W2)), (name, W2c, W2)
    ten = max(10, n // 100); cp = np.array([n // 2, n, int(3.2 * n)])
    out = np.array([tabu_v(A, int(3.2 * n), ten, 100 + r, cp) for r in range(R)])
    e = (out - W2) / (rf - W2)
    w.writerow([name, n, "OK", ten, "0.5N/N/3.2N", R, f"{e[:,0].mean():.3f}", f"{e[:,0].min():.3f}", f"{e[:,1].mean():.3f}", f"{e[:,2].mean():.3f}",
                f"{out.max():.1f}", rf, int(out.max() > rf + 1e-6), sb])
    print(name, f"eta@0.5N {e[:,0].mean():.3f} (min {e[:,0].min():.3f})  @N {e[:,1].mean():.3f}  @3.2N {e[:,2].mean():.3f}  SB@52 {sb}", flush=True)
