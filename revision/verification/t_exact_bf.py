import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
# Exact optimum by checking every possible cut (Gray-code brute force), vs the paper's tabu and my reference bSB.
import sys, subprocess, numpy as np, numba as nb, ctypes
sys.path.insert(0, HERE); from refcut import read_edges, cut_value; from refsb import sb
sys.path.insert(0, REV + '/edge-solver/run5'); import ctabu; ctabu.lib(HERE + '/libtabu.so')
@nb.njit(cache=True)
def brute(A):
    n = A.shape[0]; s = np.ones(n, np.int64); h = A.sum(1); cut = 0; best = 0; bs = 0
    for k in range(1, 1 << (n - 1)):                 # spin n-1 fixed (mirror symmetry)
        i = 0
        while not (k >> i) & 1: i += 1                # Gray code: flip the lowest set bit's position
        d = s[i] * h[i]; cut += d
        for j in range(n): h[j] -= 2 * s[i] * A[i, j]
        s[i] = -s[i]
        if cut > best: best = cut
    return best
for n in range(20, 31, 2):
    for seed in (6000, 6001):
        txt = subprocess.run([RUDY_BIN, '-rnd_graph', str(n), '50', str(seed)], capture_output=True, text=True).stdout
        open(GRAPHS + f'/g{n}_50_{seed}.txt', 'w').write(txt)
        N, E = read_edges(GRAPHS + f'/g{n}_50_{seed}.txt'); A = np.zeros((N, N), np.int64)
        for i, j, w in E: A[i, j] = A[j, i] = w
        opt = brute(A)
        T = ctabu.CTabu(N, 4 * N); tb = 0
        for r in range(20):
            s0 = np.where(np.random.default_rng(r).random(N) < .5, -1, 1).astype(np.int32)
            b, _, s = T.run(np.ascontiguousarray(A.astype(np.int8)), s0, 4 * N, max(10, N // 20), T.trand(r, 4 * N), np.array([4 * N], np.int64))
            assert cut_value(E, s.tolist()) == b; tb = max(tb, b)
        rng = np.random.default_rng(seed); S = sb(A, rng.uniform(-1, 1, (N, 64)), rng.uniform(-1, 1, (N, 64)), 200, 'bsb')
        sbb = max(cut_value(E, S[:, b].tolist()) for b in range(64))
        print(f'g{n}_50_{seed}: exact {opt} | tabu best of 20 {tb} | bSB best of 64 {sbb}', flush=True)
