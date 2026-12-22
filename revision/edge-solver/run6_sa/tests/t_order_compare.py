import sys, time, ctypes, math, numpy as np; sys.path.insert(0, sys.argv[1])
from csa import CSA, schedule
L = ctypes.CDLL("" + sys.argv[2] + ""); L.sa_c.restype = ctypes.c_int64
L.sa_c.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]
def old(A8, s0, sw, T0, T1, seed):
    n = A8.shape[0]; s = s0.copy(); h = np.empty(n, np.int32); b = np.empty(n, np.int32)
    return L.sa_c(A8.ctypes.data, n, s.ctypes.data, sw, T0, T1, seed, h.ctypes.data, b.ctypes.data)
for n in (1000, 2000):
    rng = np.random.default_rng(n + 7); U = np.triu(rng.random((n, n)) < 0.5, 1); A8 = (U | U.T).astype(np.int8)
    W2 = A8.sum(dtype=np.int64) / 4; sig = math.sqrt(A8.astype(np.int32).sum() / n); res = {}
    for sw in (4, 8, 16, 64, 256):
        T0, T1 = schedule(n); C = CSA(n, sw)
        sp = lambda k: np.where(np.random.default_rng(k).random(n) < .5, -1, 1).astype(np.int32)
        for name, fn in (("new random-site, paper sched", lambda k: C.run(A8, sp(k), sw, T0, T1, 99 + k)[0]),
                         ("old sequential, k0.5 T1=0.2", lambda k: old(A8, sp(k), sw, 0.5 * sig, 0.2, 99 + k)),
                         ("old sequential, paper sched", lambda k: old(A8, sp(k), sw, T0, T1, 99 + k))):
            cs, ts = [], []
            for k in range(8):
                t = time.perf_counter(); cs.append(fn(k)); ts.append(time.perf_counter() - t)
            res[(name, sw)] = (np.mean(cs), 1e3 * np.median(ts))
    best = max(v[0] for v in res.values()) + 50
    for (name, sw), (c, t) in sorted(res.items(), key=lambda z: (z[0][1], z[0][0])):
        print(n, sw, f"{name:30s}", f"eta~{(c - W2) / (best - W2):.4f}", f"{t:.2f} ms")
