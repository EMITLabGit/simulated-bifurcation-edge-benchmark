"""
Convergence figures for Section V, from the fixed SB library in ./src, averaged
over 10 graphs per size (seeds 6000-6009, Course_Grain set).

Generates, for BOTH MAXCUT and QUBO:
  (1) Percent of trials within 2% of the best-found cut vs. iterations
      -> figE_conv_iters_maxcut.png, figE_conv_iters_qubo.png
  (2) Iterations until convergence vs. graph size
      -> figF_iters_vs_size.png   (MAXCUT and QUBO), iters_vs_size.csv

The within-2% fraction is averaged over the 10 seed graphs of each size (each
scored against its own reference). "Converged at iteration k" = averaged
fraction >= THRESH% of trials within 2%.

USAGE
  python convergence_curves.py [device] [dtype] [beta]
      device = cpu (default) | cuda
      dtype  = fp32 (default) | fp16 | fp64
      beta   = rec (default, per-size band center) | fixed (0.6) | <float>
"""
import sys, os, csv
import numpy as np
import torch
import maxcut
import src.simulated_bifurcation as sb

HERE   = os.path.dirname(os.path.abspath(__file__))
CG     = os.path.join(HERE, "MAXCUT_datasets", "Course_Grain")
STD    = os.path.join(HERE, "MAXCUT_datasets", "Standard")
GT_FILES = [os.path.join(HERE, "course_grain_ground_truths.csv")]
OUT    = os.path.join(HERE, "phase_all"); os.makedirs(OUT, exist_ok=True)

RECBETA = {100:1.76, 500:0.71, 1000:0.52, 1500:0.38, 2000:0.38,
           2500:0.28, 3000:0.28, 3500:0.28, 4000:0.28, 4500:0.28}
FIXED_BETA  = 1.0   # single beta ~1 in every size band at dt=0.4
ALPHA, DT   = 0.30, 0.4   # operating point: converges N=100 and stable at N=4500
AGENTS      = 512           # total agents = R (best-of batch) x M (runs)
R_BATCH     = 32            # a 'run' reports the best of R_BATCH agents
KMAX        = 150
THRESH      = 98.0
SCHED       = list(range(1, 21)) + list(range(22, KMAX + 1, 2))
SCHED_E     = list(range(1, 101))  # figE up to ~100 (N=100 converges near 80)
SIZES_ALL   = [100, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500]
SIZES_CURVE = [100, 1000, 4500]
SEEDS       = list(range(6000, 6010))
DTYPES = {"fp16": torch.float16, "fp32": torch.float32, "fp64": torch.float64}

def GRAPH(n, seed):
    for c in (os.path.join(CG, "g%d_50_%d.txt" % (n, seed)),
              os.path.join(CG, "g%d" % n, "g%d_50_%d.txt" % (n, seed))):
        if os.path.exists(c): return c
    return None

def load_gt():
    gt = {}
    for gf in GT_FILES:
        if not os.path.exists(gf): continue
        for d in csv.DictReader(open(gf)):
            try: gt.setdefault(d["Name"].strip(), float(d["MAXCUT"]))
            except Exception: pass
    return gt
GT = load_gt()
gtv = lambda n, s: GT.get("g%d_50_%d" % (n, s))

def beta_for(n):
    return FIXED_BETA if FIXED_BETA else RECBETA[n]

def measure(n, domain, device, dtype, full, sched=None):
    # preload the seed graphs that have both a file and a reference
    graphs = []
    for s in SEEDS:
        g = GRAPH(n, s); v = gtv(n, s)
        if g is None or v is None: continue
        _n, _e, A = maxcut.import_maxcut(g)
        matrix = A if domain == "spin" else maxcut.adjacency_to_maxcut_qubo(A)
        A_t = torch.tensor(A, dtype=torch.float32, device=device)
        graphs.append((matrix, A_t, float(A.sum()), v))
    sb.set_env(time_step=DT, self_coupling_coefficient=ALPHA,
               adjacency_coupling_coefficient=beta_for(n), noise=False, zeta0=0.0)
    sch = sched if sched is not None else SCHED
    avg = {}; iters = None
    for k in sch:
        fr = []
        for matrix, A_t, sumA, v in graphs:
            torch.manual_seed(7)
            if str(device).startswith("cuda"): torch.cuda.manual_seed_all(7)
            res, _, _ = sb.minimize(matrix, domain=domain, device=device, dtype=dtype,
                                    agents=AGENTS, max_steps=k, mode="ballistic",
                                    best_only=False, verbose=False, early_stopping=False)
            s = res.to(A_t.dtype)
            if domain == "binary": s = 2.0*s - 1.0
            St = s.t()
            cut = (sumA - ((A_t @ St) * St).sum(dim=0)) / 4.0      # (AGENTS,)
            fr.append(100.0 * float((cut >= v*0.98).float().mean().item()))   # % of ALL agents within 2%
        avg[k] = sum(fr) / len(fr)
        if iters is None and avg[k] >= THRESH: iters = k
        if iters is not None and not full: break
    return avg, iters, max(avg.values()), len(graphs)

if __name__ == "__main__":
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    dtype  = DTYPES[sys.argv[2]] if len(sys.argv) > 2 else torch.float32
    args = sys.argv[3:]
    FIG_TOKENS = {"all", "figE", "figF", "search"}
    whichfig = next((a for a in args if a in FIG_TOKENS), "all")   # order-independent
    if "fixed" in args: FIXED_BETA = 1.0
    nums = []
    for a in args:
        if a in FIG_TOKENS or a in ("rec", "fixed"): continue
        try: nums.append(float(a))
        except ValueError: pass
    Nsrch = int(nums[0]) if (whichfig == "search" and nums) else 100
    if whichfig != "search" and nums: FIXED_BETA = nums[0]
    if FIXED_BETA: print("using fixed beta = %.3f for all sizes" % FIXED_BETA)
    if whichfig == "search":
        KCAP  = 80
        A_GRID  = [0.20, 0.30]
        B_GRID  = [0.5, 0.7, 1.0, 1.5]
        DT_GRID = [0.3, 0.4, 0.5, 0.7]
        # preload the seed graphs once
        gs = []
        for seed in SEEDS:
            g = GRAPH(Nsrch, seed); v = gtv(Nsrch, seed)
            if g is None or v is None: continue
            _n,_e,A = maxcut.import_maxcut(g)
            gs.append((A, torch.tensor(A, dtype=torch.float32, device=device), float(A.sum()), v))
        results = []
        for dtv in DT_GRID:
            for bv in B_GRID:
                for av in A_GRID:
                    if bv <= av: continue    # need coupling above self-coupling
                    sb.set_env(time_step=dtv, self_coupling_coefficient=av,
                               adjacency_coupling_coefficient=bv, noise=False, zeta0=0.0)
                    fr = []
                    for A, A_t, sumA, v in gs:
                        torch.manual_seed(7)
                        if str(device).startswith("cuda"): torch.cuda.manual_seed_all(7)
                        res,_,_ = sb.minimize(A, domain="spin", device=device, dtype=dtype,
                                              agents=AGENTS, max_steps=KCAP, mode="ballistic",
                                              best_only=False, verbose=False, early_stopping=False)
                        s2 = res.to(A_t.dtype); St = s2.t()
                        cut = (sumA - ((A_t @ St)*St).sum(dim=0))/4.0
                        fr.append(100.0*float((cut >= v*0.98).float().mean().item()))
                    frac = sum(fr)/len(fr)
                    results.append((frac, dtv, av, bv))
        results.sort(reverse=True)
        print("N=%d  individual-agent %% within 2%% at k=%d (avg over %d seeds):" % (Nsrch, KCAP, len(gs)))
        print("  frac%%  dt    alpha  beta")
        for frac, dtv, av, bv in results:
            flag = " <= converges within %d" % KCAP if frac >= THRESH else ""
            print("  %5.1f  %.2f  %.2f   %.2f%s" % (frac, dtv, av, bv, flag))
        sys.exit(0)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    DOMAINS = [("maxcut", "spin"), ("qubo", "binary")]
    iters_by_domain = {}
    for label, domain in DOMAINS:
        if whichfig in ("all", "figE"):
            curves = {}
            for n in SIZES_CURVE:
                curves[n], it, mx, ns = measure(n, domain, device, dtype, full=True, sched=SCHED_E)
                print("%s N=%-5d (curve) iters_to_%d=%s  max=%.1f%%  seeds=%d"
                      % (label, n, int(THRESH), it if it else ">%d"%SCHED_E[-1], mx, ns))
            plt.figure(figsize=(6.0, 4.2))
            MARK = {100: "o", 1000: "s", 4500: "^"}
            for n in SIZES_CURVE:
                plt.plot(SCHED_E, [curves[n][k] for k in SCHED_E], lw=1.8,
                         marker=MARK.get(n, "o"), markevery=4, ms=5, label="$N=%d$" % n)
            plt.axhline(THRESH, color="grey", ls=":", lw=1)
            plt.xlabel("Number of iterations")
            plt.ylabel("Trials within 2% of best cut (%)")
            plt.ylim(-2, 103); plt.xlim(0, 100); plt.grid(alpha=0.25); plt.legend(fontsize=8)
            plt.tight_layout(); plt.savefig(os.path.join(OUT, "figE_conv_iters_%s.png" % label), dpi=150); plt.close()
        if whichfig in ("all", "figF"):
            iters = {}
            for n in SIZES_ALL:
                _, it, mx, ns = measure(n, domain, device, dtype, full=False)
                iters[n] = it
                print("%s N=%-5d iters_to_%d=%s  max=%.1f%%  seeds=%d"
                      % (label, n, int(THRESH), it if it else ">%d"%KMAX, mx, ns))
            iters_by_domain[label] = iters
    if whichfig in ("all", "figF"):
        styles = {"maxcut": dict(ls="-", marker="o"), "qubo": dict(ls=":", marker="s", ms=7)}
        plt.figure(figsize=(6.0, 4.2))
        for label, _ in DOMAINS:
            it = iters_by_domain[label]
            xs = [n for n in SIZES_ALL if it[n] is not None]; ys = [it[n] for n in xs]
            plt.plot(xs, ys, lw=1.8, label=label.upper(), **styles[label])
        plt.xlabel("Number of nodes $N$"); plt.ylabel("Iterations until convergence")
        plt.grid(alpha=0.25); plt.legend(fontsize=9)
        plt.tight_layout(); plt.savefig(os.path.join(OUT, "figF_iters_vs_size.png"), dpi=150); plt.close()
        with open(os.path.join(OUT, "iters_vs_size.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["N", "maxcut_iters", "qubo_iters"])
            for n in SIZES_ALL:
                w.writerow([n, iters_by_domain["maxcut"][n], iters_by_domain["qubo"][n]])
    print("done (%s)" % whichfig)
