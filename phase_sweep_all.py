"""
Phase-diagram sweep across ALL node sizes, using the (fixed) Simulated
Bifurcation library in ./src -- NOT a re-implementation.

For each graph size it runs a 30-iteration SB sweep over a log-spaced
(alpha, beta) grid at several time steps, scoring each (alpha, beta, dt) cell by
ACCURACY ACROSS MULTIPLE RUNS: M independent runs, each run = best-of-R agents,
report mean/min/std run-accuracy (% of ground truth) and run-success rates.

Engine: sb.set_env(...) + sb.minimize(..., mode='ballistic'), zeta/noise OFF.
Mirrors run_experiment_agent_analysis in agent_sweep_gt.py.

Grid:  beta in [0.01, 20],  alpha in [1e-3, 2],  dt in {0.5..1.0}

USAGE
  python phase_sweep_all.py all [device]        # sweep+plot every size
  python phase_sweep_all.py sweepfull <n> [dev] # one size to completion + plot
  python phase_sweep_all.py sweep <n> [dev]     # one ~36s resumable chunk
  python phase_sweep_all.py plot <n>            # (re)draw plots for a size
  python phase_sweep_all.py status
      device = cpu (default) | cuda
"""
import sys, os, csv, time
import numpy as np
import torch
import maxcut
import src.simulated_bifurcation as sb

HERE   = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "phase_all") + os.sep
os.makedirs(OUTDIR, exist_ok=True)
GT_CSV = os.path.join(HERE, "course_grain_ground_truths.csv")
GRAPH  = lambda n: os.path.join(HERE, "MAXCUT_datasets", "Course_Grain", "g%d_50_6000.txt" % n)

# ---- sweep configuration ----
SIZES  = [100, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500]  # node sizes to sweep
STEPS  = 30
R, M   = 32, 32                     # agents per run, runs per cell (agents=R*M)
ALPHAS = np.round(np.logspace(np.log10(5e-2), np.log10(2.0),  24), 6)
BETAS  = np.round(np.logspace(np.log10(0.01), np.log10(20.0), 26), 6)
DTS    = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
DTYPE  = torch.float32
TIME_BUDGET = 36.0                  # seconds per 'sweep' chunk

def load_gt():
    gt = {}
    with open(GT_CSV) as f:
        for d in csv.DictReader(f):
            try: gt[int(d["# of Nodes"])] = float(d["MAXCUT"])
            except Exception: pass
    return gt

def cut_per_agent(spins, A_t, sumA):
    """spins: (agents, nodes) in {-1,+1}; returns (agents,) cut values.
    cut = 0.5*sum_ij A_ij (1 - s_i s_j)/2 = (sumA - s^T A s)/4."""
    St = spins.to(A_t.dtype).t()                 # (nodes, agents)
    sAs = ((A_t @ St) * St).sum(dim=0)           # (agents,)
    return (sumA - sAs) / 4.0

def eval_cell(A_np, A_t, sumA, gt, dt, alpha, beta, device):
    sb.set_env(
        time_step=float(dt),
        self_coupling_coefficient=float(alpha),
        adjacency_coupling_coefficient=float(beta),
        noise=False, zeta0=0.0,
    )
    spins, _values, _nbif = sb.minimize(
        A_np, domain="spin", device=device, dtype=DTYPE,
        agents=R*M, max_steps=STEPS, mode="ballistic",
        best_only=False, verbose=False, early_stopping=False,
    )
    cut = cut_per_agent(spins, A_t, sumA)                 # (R*M,)
    runbest = cut.reshape(M, R).max(dim=1).values         # (M,) best-of-R per run
    acc = (100.0 * runbest / gt).cpu().numpy()
    rb  = runbest.cpu().numpy()
    return (float(acc.mean()), float(acc.min()), float(acc.std()),
            float(np.mean(rb >= gt*0.98)), float(np.mean(rb >= gt*0.95)))

def sweep_size(n, gt, device="cpu", full=False):
    csvp = OUTDIR + "phase_g%d.csv" % n
    combos = [(float(d), float(a), float(b)) for d in DTS for b in BETAS for a in ALPHAS]
    done = set()
    if os.path.exists(csvp):
        with open(csvp) as f:
            r = csv.reader(f); next(r, None)
            for row in r:
                if row: done.add((round(float(row[0]),3), round(float(row[1]),6), round(float(row[2]),6)))
    else:
        with open(csvp, "w", newline="") as f:
            csv.writer(f).writerow(["time_step","alpha","beta","mean_acc","min_acc","std_acc","run_succ2","run_succ5"])
    pending = [c for c in combos if (round(c[0],3),round(c[1],6),round(c[2],6)) not in done]
    total = len(combos)
    if not pending:
        return len(done), total
    _n, _edges, A_np = maxcut.import_maxcut(GRAPH(n))
    A_t = torch.tensor(A_np, dtype=DTYPE, device=device); sumA = float(A_np.sum())
    t0 = time.time(); proc = 0
    with open(csvp, "a", newline="") as f:
        w = csv.writer(f)
        for (dt, al, be) in pending:
            if (not full) and time.time()-t0 > TIME_BUDGET: break
            m = eval_cell(A_np, A_t, sumA, gt, dt, al, be, device)
            w.writerow(["%.3f"%dt,"%.6f"%al,"%.6f"%be,"%.3f"%m[0],"%.3f"%m[1],"%.3f"%m[2],"%.4f"%m[3],"%.4f"%m[4]])
            proc += 1
            if proc % 50 == 0: f.flush()
    return len(done)+proc, total

# ------------------------- plotting -------------------------
def _log_edges(c):
    c = np.array(sorted(c)); e = np.sqrt(c[:-1]*c[1:])
    return np.concatenate([[c[0]*np.sqrt(c[0]/c[1])], e, [c[-1]*np.sqrt(c[-1]/c[-2])]])

def plot_size(n):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    csvp = OUTDIR + "phase_g%d.csv" % n
    COLS = ["time_step","alpha","beta","mean_acc","min_acc","std_acc","run_succ2","run_succ5"]
    rows = []
    with open(csvp) as f:
        r = csv.reader(f); next(r)
        for x in r:
            if x: rows.append({COLS[i]: float(x[i]) for i in range(len(COLS))})
    al = sorted({round(d["alpha"],6) for d in rows}); be = sorted({round(d["beta"],6) for d in rows})
    dts = sorted({round(d["time_step"],3) for d in rows})
    ex = _log_edges(al); ey = _log_edges(be)
    def grid(dt, metric):
        ai = {a:i for i,a in enumerate(al)}; bi = {b:i for i,b in enumerate(be)}
        Z = np.full((len(be), len(al)), np.nan)
        for d in rows:
            if abs(d["time_step"]-dt) < 1e-6: Z[bi[round(d["beta"],6)], ai[round(d["alpha"],6)]] = d[metric]
        return Z
    def panels(metric, title, vmin, vmax, cmap, out):
        nc = 3; nr = int(np.ceil(len(dts)/nc))
        fig, ax = plt.subplots(nr, nc, figsize=(4.3*nc, 3.5*nr), squeeze=False); im = None
        for k, dt in enumerate(dts):
            a = ax[k//nc][k%nc]; im = a.pcolormesh(ex, ey, grid(dt, metric), cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
            a.set_xscale("log"); a.set_yscale("log")
            xs = np.array([min(al), max(al)])
            a.plot(xs, xs, "--", color="white", lw=2.0, alpha=0.95); a.plot(xs, 3*xs, ":", color="white", lw=2.0, alpha=0.95)
            a.set_title("dt=%.1f"%dt, fontsize=10); a.set_xlim(ex[0], ex[-1]); a.set_ylim(ey[0], ey[-1])
            if k%nc==0: a.set_ylabel("beta")
            if k//nc==nr-1: a.set_xlabel("alpha")
            a.tick_params(labelsize=7)
        for k in range(len(dts), nr*nc): ax[k//nc][k%nc].axis("off")
        fig.suptitle(title, fontsize=13, fontweight="bold"); fig.tight_layout(rect=[0,0,1,0.96])
        cb = fig.colorbar(im, ax=ax, shrink=0.6, location="right", pad=0.02); cb.set_label(metric)
        fig.savefig(out, dpi=130); plt.close(fig); print("saved", out)
    panels("run_succ2", "g%d @30 iters  fraction of runs within 2%% of GT  (b=a dash, b=3a dot)"%n, 0, 1, "viridis", OUTDIR+"phase_g%d_succ2.png"%n)
    panels("mean_acc", "g%d @30 iters  mean accuracy %%GT (best-of-%d, %d runs)"%(n,R,M), 86, 100, "viridis", OUTDIR+"phase_g%d_meanacc.png"%n)

# ------------------------- CLI -------------------------
if __name__ == "__main__":
    gt = load_gt(); cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    def dev_arg(i): return sys.argv[i] if len(sys.argv) > i else "cpu"
    if cmd == "status":
        tot = len(ALPHAS)*len(BETAS)*len(DTS)
        for n in SIZES:
            csvp = OUTDIR + "phase_g%d.csv"%n; nd = (sum(1 for _ in open(csvp))-1) if os.path.exists(csvp) else 0
            print("g%-5d GT=%-10s %d/%d %s"%(n, gt.get(n,'?'), nd, tot, "DONE" if nd>=tot else ""))
    elif cmd == "sweep":
        n = int(sys.argv[2]); d,t = sweep_size(n, gt[n], dev_arg(3)); print("g%d %d/%d%s"%(n,d,t," COMPLETE" if d>=t else ""))
    elif cmd == "sweepfull":
        n = int(sys.argv[2]); d,t = sweep_size(n, gt[n], dev_arg(3), full=True); print("g%d %d/%d COMPLETE"%(n,d,t)); plot_size(n)
    elif cmd == "plot":
        plot_size(int(sys.argv[2]))
    elif cmd == "all":
        device = dev_arg(2)
        for n in SIZES:
            while True:
                d,t = sweep_size(n, gt[n], device, full=True)
                if d >= t: break
            plot_size(n); print("g%d done"%n)
