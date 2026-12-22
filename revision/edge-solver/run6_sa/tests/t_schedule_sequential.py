import sys, numpy as np, itertools; sys.path.insert(0, sys.argv[1]); n = int(sys.argv[2])
from csa import CSA
rng = np.random.default_rng(n + 11); U = np.triu(rng.random((n, n)) < 0.5, 1); A8 = (U | U.T).astype(np.int8); del U
W2 = A8.sum(dtype=np.int64) / 4; C = CSA(n, 256); res = {}
for f0, r1, sw in itertools.product((0.25, 0.5, 1, 2), (0.03, 0.1, 0.3), (8, 16, 64, 256)):
    T0 = f0 * 0.25 * np.sqrt(n); cs = [C.run(A8, np.where(np.random.default_rng(k).random(n) < .5, -1, 1).astype(np.int32), sw, T0, r1 * T0, 5 + k, 1)[0] for k in range(4)]
    res[(f0, r1, sw)] = np.mean(cs)
best = max(res.values())
for sw in (8, 16, 64, 256):
    rows = sorted(((v, k) for k, v in res.items() if k[2] == sw), reverse=True)
    paper = res[(1, 0.1, sw)]
    print(n, sw, "paper(1x,0.1):", f"{(paper - W2) / (best - W2):.4f}", "| best:", rows[0][1][:2], f"{(rows[0][0] - W2) / (best - W2):.4f}", "| 2nd:", rows[1][1][:2], f"{(rows[1][0] - W2) / (best - W2):.4f}", flush=True)
