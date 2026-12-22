import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
# Differential: paper's PyTorch SB (sb_fast.SBProblem, run on CPU) vs my reference, same random start.
import sys, numpy as np, torch
sys.path.insert(0, HERE); from common_v import load, cut_value; from refsb import sb
sys.path.insert(0, REV + '/edge-solver/run5'); import sb_fast
torch.set_num_threads(4); import os; DT = [getattr(torch, d) for d in os.environ.get("DT", "float64,float32").split(",")]
for name, K, var, B in [(a, int(b), c, int(d)) for a, b, c, d in (s.split(':') for s in sys.argv[1:])]:
    n, E, A = load(name)
    for dtype in DT:
        P = sb_fast.SBProblem(n, B, K, dtype, 'cpu', variant=var); P.load(A)
        torch.manual_seed(7); spins = P.solve_eager().numpy().astype(int)      # (n, B)
        torch.manual_seed(7); u = torch.empty(n, B); torch.rand(u.shape, out=u); x0 = (u * 2 - 1).numpy().astype(np.float64)
        torch.rand(u.shape, out=u); y0 = (u * 2 - 1).numpy().astype(np.float64)
        ref = sb(A, x0, y0, K, var)
        agree = (spins == ref).mean()
        cuts_code = sb_fast.eta.__globals__  # unused
        c_code = [cut_value(E, spins[:, b].tolist()) for b in range(B)]
        c_ref = [cut_value(E, ref[:, b].tolist()) for b in range(B)]
        A64 = torch.as_tensor(A, dtype=torch.float64); W2 = A.sum() / 4
        c_selfrep = ((A64.sum() - ((A64 @ torch.as_tensor(spins, dtype=torch.float64)) * torch.as_tensor(spins, dtype=torch.float64)).sum(0)) / 4).tolist()
        print(f'{name} {var} K={K} {str(dtype)[6:]}: spins identical {agree*100:.2f}% | mean cut code {np.mean(c_code):.1f} ref {np.mean(c_ref):.1f} | code self-report == my recount: {[int(v) for v in c_selfrep] == c_code}', flush=True)
