import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import sys, itertools, csv, numpy as np
sys.path.insert(0, HERE); from refcut import read_edges, cut_value
GT = {d['Name']: float(d['MAXCUT']) for d in csv.DictReader(open(SB_REPO + '/standard_ground_truths.csv'))}
for n in range(1, 11):
    name = f'g{n}_50_6000'; N, E = read_edges(GRAPHS + f'/{name}.txt')
    best = max(cut_value(E, (1,) + s) for s in itertools.product((1, -1), repeat=N - 1)) if N > 1 else 0
    print(name, 'exact', best, 'csv', GT[name], 'OK' if best == GT[name] else 'MISMATCH')
