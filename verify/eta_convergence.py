"""
Does the falling iteration count reflect faster dynamics, or a finish line
that moves toward the start? (Taka, 2026-07-19)

Measures convergence at the locked operating point (alpha=0.3, beta=1.0,
dt=0.4) for N in {100, 1000, 4500} over an iteration ladder, scoring each
budget BOTH ways:
  - succ2: fraction of runs (best-of-32) within 2% of GT  (the paper's metric)
  - eta:   mean normalized excess cut (runbest - E/2)/(GT - E/2)
            0 = chance, 1 = reference, size-independent.
If iterations-to-eta-target falls with N like iterations-to-succ2 does, the
spectral-radius explanation stands; if eta converges at a similar pace across
sizes, the falling ITERS is partly the shrinking chance-to-target gap.
"""
import numpy as np, torch, maxcut
import src.simulated_bifurcation as sb

GT = {100: 1319.0, 1000: 130959.0, 4500: 2588353.0}
LADDER = {100: [5, 10, 20, 30, 45, 60, 82, 110],
          1000: [2, 4, 6, 8, 12, 16, 24],
          4500: [1, 2, 3, 5, 8, 12]}
R, M = 32, 8
ALPHA, BETA, DT = 0.3, 1.0, 0.4

import csv, os
gtcsv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "course_grain_ground_truths.csv")
with open(gtcsv) as f:
    for d in csv.DictReader(f):
        try:
            n = int(d["# of Nodes"])
            if d["Name"].endswith("_6000") and n in GT:
                GT[n] = float(d["MAXCUT"])
        except Exception:
            pass

for n in [100, 1000, 4500]:
    _n, _e, A = maxcut.import_maxcut("MAXCUT_datasets/Course_Grain/g%d_50_6000.txt" % n)
    At = torch.tensor(A, dtype=torch.float32); sumA = float(A.sum())
    E2 = sumA / 4.0                      # E/2 = (sum of A)/2 / 2
    gt = GT[n]
    print("N=%d  GT=%.0f  E/2=%.0f  chance ratio=%.2f%%" % (n, gt, E2, 100*E2/gt), flush=True)
    for steps in LADDER[n]:
        sb.set_env(time_step=DT, self_coupling_coefficient=ALPHA,
                   adjacency_coupling_coefficient=BETA, noise=False, zeta0=0.0)
        s, _v, _nb = sb.minimize(A, domain="spin", device="cpu", dtype=torch.float32,
                                 agents=R*M, max_steps=steps, mode="ballistic",
                                 best_only=False, verbose=False, early_stopping=False)
        St = s.to(At.dtype).t(); cut = (sumA - ((At @ St) * St).sum(dim=0)) / 4.0
        rb = cut.reshape(M, R).max(dim=1).values.numpy()
        acc = 100 * rb / gt
        eta = (rb - E2) / (gt - E2)
        print("  steps=%3d  acc=%.2f  succ2=%.2f  eta=%.3f" %
              (steps, acc.mean(), np.mean(acc >= 98), eta.mean()), flush=True)
