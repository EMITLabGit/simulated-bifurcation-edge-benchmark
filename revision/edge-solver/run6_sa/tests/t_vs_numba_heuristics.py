import sys, time, numpy as np; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
from csa import CSA, schedule; from heuristics import sa
sa(np.ones((50, 50)), 1, 1.0, 0.1, 0)
for n in (1000, 2000):
    rng = np.random.default_rng(n); U = np.triu(rng.random((n, n)) < 0.5, 1); A8 = (U | U.T).astype(np.int8); Af = A8.astype(np.float64)
    W2 = A8.sum(dtype=np.int64) / 4
    for sw in (4, 16, 64):
        T0, T1 = schedule(n); C = CSA(n, sw); cc, cn, tc, tn = [], [], [], []
        for k in range(12):
            s0 = np.where(np.random.default_rng(k).random(n) < .5, -1, 1).astype(np.int32)
            t = time.perf_counter(); b, s, _ = C.run(A8, s0, sw, T0, T1, 1000 + k, 0); tc.append(time.perf_counter() - t); cc.append(b)
            t = time.perf_counter(); cn.append(sa(Af, sw, T0, T1, k)); tn.append(time.perf_counter() - t)
        cc, cn = np.array(cc), np.array(cn)
        print(n, sw, f"C mean cut {cc.mean():.1f} sd {cc.std():.1f} | numba {cn.mean():.1f} sd {cn.std():.1f} | diff/sd_mean {(cc.mean()-cn.mean())/np.sqrt((cc.var()+cn.var())/12):+.2f} | ms C {1e3*np.median(tc):.2f} numba {1e3*np.median(tn):.2f}")
