import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
# Differential: optimized C tabu (paper's code) vs the plain numba reference (paper's code), plus my independent cut recount.
import sys, ctypes, numpy as np, importlib.util
sys.path.insert(0, HERE); from common_v import load, cut_value
sys.path.insert(0, REV + '/edge-solver/run5')
import ctabu; ctabu.lib(HERE + '/libtabu.so')
spec = importlib.util.spec_from_file_location('reft', REV + '/edge-solver/kit/reftabu_tr.py'); reft = importlib.util.module_from_spec(spec); spec.loader.exec_module(reft)
rows = []
for name in sys.argv[1:]:
    n, E, A = load(name); A8 = np.ascontiguousarray(A.astype(np.int8)); Af = A.astype(np.float64)
    for seed in range(3):
        moves = 4 * n; ten = max(10, n // 20); cps = np.array([n // 2, n, 2 * n, 4 * n], np.int64)
        s0 = np.where(np.random.default_rng(seed).random(n) < .5, -1, 1).astype(np.int32)
        T = ctabu.CTabu(n, moves); tr = T.trand(seed, moves)
        best, out, s = T.run(A8, s0, moves, ten, tr, cps)
        ref = reft.tabu_ref_tr(Af, s0.astype(np.float64), moves, ten, tr.astype(np.int64), cps)
        indep = cut_value(E, s.tolist())
        rows.append((name, seed, best, indep, list(out) == [int(v) for v in ref]))
        print(name, seed, 'C best', best, '| my recount of C spins', indep, '| C == reference at all checkpoints:', list(out) == [int(v) for v in ref], flush=True)
