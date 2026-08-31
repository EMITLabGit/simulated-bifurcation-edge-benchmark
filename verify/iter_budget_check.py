"""
Iteration-budget check for the sub-threshold region of the phase map.

Question (Taka, 2026-07-19): is the region below the empirical beta = 2*alpha
line "no bifurcation", or is bifurcation happening but too slow for the
30-iteration budget? Linear stability predicts a true threshold near
beta ~= 1.4*alpha; between that and 2*alpha the standalone-numpy check showed
slow bifurcation that converges by ~300 iterations.

This script verifies with the REAL library (./src, same engine as
phase_sweep_all.py): vertical slice at alpha = 0.3, dt = 0.5, g1000_50_6000,
sweeping beta across the region at budgets 30/100/300/1000 iterations.
M=16 runs x R=32 agents (best-of-32 per run), same scoring as the phase sweep.

Output: iter_budget_g1000.csv with (steps, alpha, beta, mean_acc, run_succ2).
"""
import csv, os, sys, time
import numpy as np
import torch
import maxcut
import src.simulated_bifurcation as sb

HERE = os.path.dirname(os.path.abspath(__file__))
GRAPH = os.path.join(HERE, "MAXCUT_datasets", "Course_Grain", "g1000_50_6000.txt")
OUT = os.path.join(HERE, "iter_budget_g1000.csv")

GT = 130959.0
ALPHA, DT = 0.3, 0.5
R, M = 32, 16
BETAS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.36, 0.42, 0.48, 0.55, 0.62, 0.70, 0.85]
BUDGETS = [30, 100, 300, 1000]
LONG_BETA_MAX = 0.50   # run the 1000-iter budget only below/near threshold
DTYPE = torch.float32

def cut_per_agent(spins, A_t, sumA):
    St = spins.to(A_t.dtype).t()
    sAs = ((A_t @ St) * St).sum(dim=0)
    return (sumA - sAs) / 4.0

def eval_cell(A_np, A_t, sumA, steps, beta):
    sb.set_env(
        time_step=float(DT),
        self_coupling_coefficient=float(ALPHA),
        adjacency_coupling_coefficient=float(beta),
        noise=False, zeta0=0.0,
    )
    spins, _v, _nb = sb.minimize(
        A_np, domain="spin", device="cpu", dtype=DTYPE,
        agents=R * M, max_steps=int(steps), mode="ballistic",
        best_only=False, verbose=False, early_stopping=False,
    )
    cut = cut_per_agent(spins, A_t, sumA)
    runbest = cut.reshape(M, R).max(dim=1).values
    acc = (100.0 * runbest / GT).cpu().numpy()
    return float(acc.mean()), float(np.mean(runbest.cpu().numpy() >= GT * 0.98))

def main():
    _n, _e, A_np = maxcut.import_maxcut(GRAPH)
    A_t = torch.tensor(A_np, dtype=DTYPE)
    sumA = float(A_np.sum())
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            r = csv.reader(f); next(r, None)
            for row in r:
                if row: done.add((int(row[0]), round(float(row[2]), 4)))
    else:
        with open(OUT, "w", newline="") as f:
            csv.writer(f).writerow(["steps", "alpha", "beta", "mean_acc", "run_succ2"])
    for steps in BUDGETS:
        for beta in BETAS:
            if steps >= 1000 and beta > LONG_BETA_MAX:
                continue
            if (steps, round(beta, 4)) in done:
                continue
            t0 = time.time()
            mean_acc, succ2 = eval_cell(A_np, A_t, sumA, steps, beta)
            with open(OUT, "a", newline="") as f:
                csv.writer(f).writerow([steps, ALPHA, "%.4f" % beta,
                                        "%.3f" % mean_acc, "%.4f" % succ2])
            print("steps=%4d beta=%.2f  mean_acc=%.2f  succ2=%.2f  (%.1fs)"
                  % (steps, beta, mean_acc, succ2, time.time() - t0), flush=True)

if __name__ == "__main__":
    main()
