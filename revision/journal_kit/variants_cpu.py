"""Quality per iteration: paper's constant-coefficient SB (cc) vs Goto 2021 bSB/dSB with linear ramp.
Same per-iteration cost (one N x N matvec), so eta at equal K is the fair comparison.
Usage: python variants_cpu.py GRAPH_DIR REF_CSV out.csv N1,N2 [seeds=10]"""
import sys, os, csv, torch
torch.set_num_threads(int(os.environ.get('NT','2')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sb_fast import SBProblem, load_graph, eta
gdir, refcsv, out, sizes = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")]
nseed = int(sys.argv[5]) if len(sys.argv) > 5 else 10
R = {d['Name']: float(d['MAXCUT']) for d in csv.DictReader(open(refcsv))}
CONF = [("cc", 0.4)] + [("bsb", d) for d in (0.25, 0.35, 0.5, 0.6, 1.25)] + [("dsb", d) for d in (0.15, 0.25, 0.35, 1.25)]
KS = [13, 26, 52, 104, 208, 416]
w = csv.writer(open(out, "w", newline="", buffering=1))
w.writerow(["N", "seed", "variant", "dt", "K", "eta_mean", "eta_p5", "eta_best32"])
for n in sizes:
    for s in range(6000, 6000 + nseed):
        A = load_graph(f"{gdir}/g{n}_50_{s}.txt"); A64 = torch.tensor(A, dtype=torch.float64); ref = R[f"g{n}_50_{s}"]
        for var, dt in CONF:
            for K in KS:
                torch.manual_seed(s)
                P = SBProblem(n, 32, K, torch.float32, "cpu", variant=var, dt=dt); P.load(A)
                e = eta(P.solve_eager(), A64, ref)
                w.writerow([n, s, var, dt, K, f"{e.mean():.4f}", f"{torch.quantile(e, 0.05):.4f}", f"{e.max():.4f}"])
        print(n, s, flush=True)
print("VARIANTS-COMPLETE")
