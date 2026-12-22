"""Strong reference cuts: ballistic SB (journal_kit/sb_fast.py), 32 agents, K=1664, dt = 0.9 x window limit, two seeds."""
import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import sys, os, csv, math, numpy as np, torch
torch.set_num_threads(4)
sys.path.insert(0, REV + "/journal_kit")
from sb_fast import SBProblem
G = os.environ["CS_WORKDIR"] + "/.cache/g"
w = csv.writer(open(sys.argv[1], "w", newline="", buffering=1)); w.writerow(["N", "graph", "seed", "K", "dt", "cut_best32", "cut_mean"])
for n in (1000, 2000, 4500):
    for g in (1, 2, 3):
        A = np.load(f"{G}/g{n}_{g}.npy"); A64 = torch.tensor(A, dtype=torch.float64)
        dbar = A.sum() / n; dt = 0.9 * 2 / math.sqrt(1 + 0.5 * math.sqrt(dbar))
        for seed in (1, 2):
            torch.manual_seed(seed)
            P = SBProblem(n, 32, 1664, torch.float32, "cpu", "bsb", dt=dt); P.load(A)
            S = P.solve_eager().to(torch.float64); c = (A64.sum() - ((A64 @ S) * S).sum(0)) / 4.0
            w.writerow([n, g, seed, 1664, f"{dt:.4f}", f"{c.max():.0f}", f"{c.mean():.1f}"])
        print(n, g, flush=True)
print("DONE")
