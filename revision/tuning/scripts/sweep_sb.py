"""Paper's constant-coefficient SB (journal_kit/sb_fast.py, FP32 CPU) at K=52 and K=128 over a small alpha/beta/dt grid."""
import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import sys, os, csv, numpy as np, torch
torch.set_num_threads(4)
sys.path.insert(0, REV + "/journal_kit")
from sb_fast import SBProblem
G = os.environ["CS_WORKDIR"] + "/.cache/g"
w = csv.writer(open(sys.argv[1], "w", newline="", buffering=1))
w.writerow(["N", "graph", "K", "alpha", "beta", "dt", "cut_mean", "cut_best32"])
for n in (1000, 2000, 4500):
    for g in (1, 2, 3):
        A = np.load(f"{G}/g{n}_{g}.npy"); A64 = torch.tensor(A, dtype=torch.float64)
        for K in (52, 128):
            for dt in (0.3, 0.4, 0.5):
                for al in (0.1, 0.2, 0.3, 0.5):
                    for be in (0.7, 1.0, 1.4):
                        torch.manual_seed(g)
                        P = SBProblem(n, 32, K, torch.float32, "cpu", "cc", alpha=al, beta=be, dt=dt); P.load(A)
                        S = P.solve_eager().to(torch.float64)
                        c = (A64.sum() - ((A64 @ S) * S).sum(0)) / 4.0
                        w.writerow([n, g, K, al, be, dt, f"{c.mean():.2f}", f"{c.max():.0f}"])
        print(n, g, flush=True)
print("DONE")
