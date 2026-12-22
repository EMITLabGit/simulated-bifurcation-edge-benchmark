import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
# Large graphs: (1) is the paper's "ground truth" cut ever beaten? (2) eta at K=52 with the paper's SB, recounted independently.
import sys, csv, numpy as np, torch
sys.path.insert(0, HERE); from common_v import load, cut_value
sys.path.insert(0, REV + '/edge-solver/run5'); import sb_fast, ctabu; ctabu.lib(HERE + '/libtabu.so')
torch.set_num_threads(4)
GT = {}
for f in ('standard_ground_truths.csv', 'course_grain_ground_truths.csv'):
    for d in csv.DictReader(open(SB_REPO + '/' + f)): GT[d['Name']] = max(GT.get(d['Name'], 0), float(d['MAXCUT']))
out = csv.writer(open(HERE + '/large.csv', 'a')); 
for name in sys.argv[1:]:
    n, E, A = load(name); m = len(E); half = m / 2; gt = GT[name]
    # eta of the paper's cc SB at K=52 (16 agents, FP32, CPU), cut recounted by refcut
    P = sb_fast.SBProblem(n, 16, 52, torch.float32, 'cpu', 'cc'); P.load(A); torch.manual_seed(1); S = P.solve_eager().numpy().astype(int)
    cc = np.array([cut_value(E, S[:, b].tolist()) for b in range(16)])
    # high-quality runs: paper's bSB 32 agents K=832, and paper's C tabu 10 restarts x 32N moves, tenure N/20
    P = sb_fast.SBProblem(n, 32, 832, torch.float32, 'cpu', 'bsb'); P.load(A); torch.manual_seed(2); S = P.solve_eager().numpy().astype(int)
    bs = max(cut_value(E, S[:, b].tolist()) for b in range(32))
    T = ctabu.CTabu(n, 32 * n); tb = 0; A8 = np.ascontiguousarray(A.astype(np.int8))
    for r in range(int(sys.argv[0:1] and 10 if n <= 2000 else 3)):
        s0 = np.where(np.random.default_rng(r).random(n) < .5, -1, 1).astype(np.int32)
        b, _, s = T.run(A8, s0, 32 * n, max(10, n // 20), T.trand(r, 32 * n), np.array([32 * n], np.int64))
        assert cut_value(E, s.tolist()) == b; tb = max(tb, b)
    best = max(bs, tb)
    lam = np.linalg.eigvalsh(np.diag(A.sum(1)).astype(float) - A)[-1]; ub = n * lam / 4      # spectral upper bound
    parisi = (gt - half) / (n ** 1.5 * np.sqrt(m / (n * (n - 1) / 2) * (1 - m / (n * (n - 1) / 2))) / 2)
    row = [name, int(gt), int(best), int(bs), int(tb), f'{(cc.mean()-half)/(gt-half):.4f}', f'{ub/gt:.4f}', f'{parisi:.4f}']
    out.writerow(row); print(*row, flush=True)
