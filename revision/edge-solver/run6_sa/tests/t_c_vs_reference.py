import sys, numpy as np; sys.path.insert(0, sys.argv[1])
from csa import CSA, schedule; from refsa import refsa
ok = 0; tot = 0
for n in (8, 20, 40, 60, 100):
    for g in range(4):
        rng = np.random.default_rng(100 * n + g); U = np.triu(rng.random((n, n)) < 0.5, 1); A = (U | U.T).astype(np.int8)
        s0 = np.where(rng.random(n) < .5, -1, 1).astype(np.int32)
        for sw in (1, 4, 16):
          for order in (0, 1):
            T0, T1 = schedule(n); seed = 7 * g + sw
            b, s, stt = CSA(n, sw).run(A, s0, sw, T0, T1, seed, order)
            rb, rs = refsa(A.tolist(), s0.tolist(), sw, T0, T1, seed, order)
            recount = int(sum(int(A[i, j]) for i in range(n) for j in range(i + 1, n) if s[i] != s[j]))
            good = (b == rb) and (list(s) == rs) and recount == b
            ok += good; tot += 1
            if not good: print("FAIL", n, g, sw, b, rb, recount)
print(f"C SA vs reference SA: {ok}/{tot} identical best cut + best spins + recount")
