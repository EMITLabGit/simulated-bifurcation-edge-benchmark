import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import sys, numpy as np
sys.path.insert(0, HERE)
from refcut import read_edges, cut_value
def load(name):
    n, E = read_edges(GRAPHS + f'/{name}.txt')
    A = np.zeros((n, n), np.uint8)
    for i, j, w in E: A[i, j] = A[j, i] = w
    return n, E, A
