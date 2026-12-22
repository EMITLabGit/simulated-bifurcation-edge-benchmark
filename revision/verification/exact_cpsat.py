"""Exact MaxCut with Google OR-Tools CP-SAT (independent of all project code). Returns (value, proven_optimal, spins)."""
from ortools.sat.python import cp_model
def solve(n, edges, time_limit=600, hint=None, workers=4):
    m = cp_model.CpModel(); x = [m.NewBoolVar(f'x{i}') for i in range(n)]
    m.Add(x[0] == 0)                                     # flipping all spins gives the same cut
    obj = []
    for i, j, w in edges:
        e = m.NewBoolVar('')
        m.AddBoolOr([x[i], x[j]]).OnlyEnforceIf(e)          # e -> ends differ
        m.AddBoolOr([x[i].Not(), x[j].Not()]).OnlyEnforceIf(e)
        obj.append(w * e)
    m.Maximize(sum(obj))
    if hint is not None:
        for i in range(n): m.AddHint(x[i], hint[i] != hint[0])
    s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = time_limit; s.parameters.num_workers = workers
    st = s.Solve(m)
    spins = [1 if s.Value(x[i]) == 0 else -1 for i in range(n)]
    return int(s.ObjectiveValue()), st == cp_model.OPTIMAL, int(s.BestObjectiveBound()), spins
