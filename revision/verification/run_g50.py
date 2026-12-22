import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import sys, time; sys.path.insert(0,HERE)
from refcut import read_edges, cut_value; from exact_cpsat import solve
n,E = read_edges(GRAPHS + '/g50_50_6000.txt'); t=time.time()
v,opt,b,sp = solve(n,E,time_limit=int(sys.argv[1]))
print('g50 cpsat', v, 'optimal' if opt else f'bound {b}', 'recheck', cut_value(E,sp), 'csv 378', f'{time.time()-t:.0f}s')
