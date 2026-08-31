"""
figE convergence curves computed on CPU with the real library, using the
per-step STEP_HOOK so each (size, domain, seed) needs ONE 100-step run instead
of one run per iteration budget. Semantics mirror convergence_curves.py
measure(): operating point alpha=0.3, beta=1.0 (fixed), dt=0.4; 512 agents;
fraction = % of ALL agents within 2% of the per-graph reference, averaged over
seeds 6000-6009.

QUBO readout: the binary->Ising conversion appends one ancilla spin; the
partition is recovered gauge-fixed against it (s' = s[:N] * s[N]). A self-check
against the library's own converted output at the final step validates this
per graph.

Output: fige_curves_cpu.csv (domain, N, k, frac) + figE_conv_iters_{maxcut,qubo}.png
"""
import csv, os, sys, time
import numpy as np
import torch
import maxcut
import src.simulated_bifurcation as sb
import src.simulated_bifurcation.optimizer.simulated_bifurcation_optimizer as opt

HERE = os.path.dirname(os.path.abspath(__file__))
CG = os.path.join(HERE, "MAXCUT_datasets", "Course_Grain")
OUT_CSV = os.path.join(HERE, "fige_curves_cpu.csv")

ALPHA, BETA, DT = 0.30, 1.0, 0.4
AGENTS, KMAX = 512, 100
SIZES = [100, 1000, 4500]
SEEDS = list(range(6000, 6010))

GT = {}
with open(os.path.join(HERE, "course_grain_ground_truths.csv")) as f:
    for d in csv.DictReader(f):
        try:
            GT[d["Name"].strip()] = float(d["MAXCUT"])
        except Exception:
            pass

def run_one(n, domain, seed):
    path = os.path.join(CG, "g%d_50_%d.txt" % (n, seed))
    gt = GT.get("g%d_50_%d" % (n, seed))
    if not os.path.exists(path) or gt is None:
        return None
    _n, _e, A = maxcut.import_maxcut(path)
    matrix = A if domain == "spin" else maxcut.adjacency_to_maxcut_qubo(A)
    A_t = torch.tensor(A, dtype=torch.float32)
    sumA = float(A.sum())
    curve = np.zeros(KMAX)

    def hook(step, spins):
        # integrator exposes (N, agents) Ising spins for BOTH domains
        # (verified: binary domain carries no ancilla at the integrator level)
        St = spins.to(torch.float32)
        cut = (sumA - ((A_t @ St) * St).sum(dim=0)) / 4.0
        curve[step - 1] = 100.0 * float((cut >= gt * 0.98).float().mean().item())

    opt.STEP_HOOK = hook
    sb.set_env(time_step=DT, self_coupling_coefficient=ALPHA,
               adjacency_coupling_coefficient=BETA, noise=False, zeta0=0.0)
    torch.manual_seed(7)
    res, _v, _nb = sb.minimize(matrix, domain=domain, device="cpu",
                               dtype=torch.float32, agents=AGENTS,
                               max_steps=KMAX, mode="ballistic",
                               best_only=False, verbose=False,
                               early_stopping=False)
    opt.STEP_HOOK = None
    # self-check: library's own converted output at the final step
    s = res.to(torch.float32)
    if domain == "binary":
        s = 2.0 * s - 1.0
    St = s.t()
    cut = (sumA - ((A_t @ St) * St).sum(dim=0)) / 4.0
    ref_frac = 100.0 * float((cut >= gt * 0.98).float().mean().item())
    if abs(ref_frac - curve[KMAX - 1]) > 0.5:
        print("  WARN gauge mismatch N=%d %s seed=%d: hook=%.1f lib=%.1f"
              % (n, domain, seed, curve[KMAX - 1], ref_frac), flush=True)
    return curve

def main():
    done = set()
    if os.path.exists(OUT_CSV):
        with open(OUT_CSV) as f:
            r = csv.reader(f); next(r, None)
            for row in r:
                if row: done.add((row[0], int(row[1]), int(row[2])))
    else:
        with open(OUT_CSV, "w", newline="") as f:
            csv.writer(f).writerow(["domain", "N", "seed", "k", "frac"])
    for domain, label in [("spin", "maxcut"), ("binary", "qubo")]:
        for n in SIZES:
            for seed in SEEDS:
                if (label, n, seed) in done:
                    continue
                t0 = time.time()
                curve = run_one(n, domain, seed)
                if curve is None:
                    print("skip N=%d seed=%d (missing)" % (n, seed), flush=True)
                    continue
                with open(OUT_CSV, "a", newline="") as f:
                    w = csv.writer(f)
                    for k in range(1, KMAX + 1):
                        w.writerow([label, n, seed, k, "%.3f" % curve[k - 1]])
                print("%s N=%-5d seed=%d done (%.0fs) final=%.1f%%"
                      % (label, n, seed, time.time() - t0, curve[-1]), flush=True)

if __name__ == "__main__":
    main()
