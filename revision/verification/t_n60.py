import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
# N=60 set used for the CIM-chip comparison: are the reference "ground states" right?
import sys, json, ctypes, numpy as np, cvxpy as cp
sys.path.insert(0, HERE); from refcut import cut_value; from refsb import sb
J = json.load(open(REV + '/edge-solver/run5/g60_ref.json')); ref = np.array(J['ref'])
As = np.zeros((100, 60, 60), np.uint8)
for g in range(100):
    U = np.triu(np.random.default_rng(60000 + g).random((60, 60)) < 0.5, 1); As[g] = U | U.T
print('edge counts match the stored list:', (As.reshape(100, -1).sum(1) // 2).tolist() == J['edges'])
L = ctypes.CDLL(HERE + '/libt60.so'); L.tabu_batch.restype = ctypes.c_double
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
reps, moves = 2000, 600
rng = np.random.default_rng(123)
s0 = np.where(rng.random((reps * 100, 60)) < .5, -1, 1).astype(np.int32)
tr = rng.integers(0, 10, (reps * 100, moves)).astype(np.int32); best = np.zeros(reps * 100, np.int64)
A8 = np.ascontiguousarray(As.astype(np.int8))
L.tabu_batch(P(A8), 100, 60, P(s0), reps, moves, 6, P(tr), P(best))
tb = best.reshape(reps, 100).max(0)
# bSB, 200 agents per graph, K=500, my reference implementation
sbb = []
for g in range(100):
    E = [(i, j, 1) for i in range(60) for j in range(i + 1, 60) if As[g, i, j]]
    S = sb(As[g], rng.uniform(-1, 1, (60, 200)), rng.uniform(-1, 1, (60, 200)), 500, 'bsb')
    sbb.append(max(cut_value(E, S[:, b].tolist()) for b in range(200)))
sbb = np.array(sbb)
# Goemans-Williamson SDP upper bound: no cut can exceed it
ub = []
for g in range(100):
    Lap = np.diag(As[g].sum(1)) - As[g].astype(float); X = cp.Variable((60, 60), PSD=True)
    pr = cp.Problem(cp.Maximize(cp.trace(Lap @ X) / 4), [cp.diag(X) == 1]); pr.solve(solver=cp.SCS, eps=1e-7)
    ub.append(pr.value)
ub = np.floor(np.array(ub) + 1e-6)
print('graphs where 2000-restart tabu beats the stored reference:', int((tb > ref).sum()), '| equals:', int((tb == ref).sum()))
print('graphs where my reference bSB beats the stored reference:', int((sbb > ref).sum()), '| equals:', int((sbb == ref).sum()))
print('SDP upper bound / reference: min %.4f mean %.4f max %.4f' % ((ub / ref).min(), (ub / ref).mean(), (ub / ref).max()))
print('0.93 x SDP bound / reference (worst case of the success threshold if refs were not optimal): max %.4f' % (0.93 * ub / ref).max())
np.savez(HERE + '/n60.npz', ref=ref, tb=tb, sbb=sbb, ub=ub)
