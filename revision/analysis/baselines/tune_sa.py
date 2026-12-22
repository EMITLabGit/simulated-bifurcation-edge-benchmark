import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import sys, numpy as np; sys.path.insert(0, REV + '/analysis'); sys.path.insert(0, ".")
from common import load, load_refs, GDIR
from heuristics import sa
A = load(f"{GDIR}/g1000_50_6001.txt"); ref = load_refs()["g1000_50_6001"]; W2 = A.sum() / 4
for f0 in (0.1, 0.25, 0.5, 1.0):
    for f1 in (0.005, 0.02, 0.1):
        T0 = f0 * np.sqrt(1000); r = [ (sa(A, 8, T0, f1 * T0, k) - W2) / (ref - W2) for k in range(3)]
        print(f0, f1, np.round(np.mean(r), 3))
