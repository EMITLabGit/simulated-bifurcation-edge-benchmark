"""Shared Jetson helpers. Run every script from the artifact repository root
(or set SB_REPO) with the Course_Grain instances generated (graph_generation/README.md).
Before each session:  sudo jetson_clocks   (and leave it on for the whole run)."""
import sys, os, glob, csv, time, torch
WT = os.environ.get("SB_REPO", os.getcwd()); os.chdir(WT); sys.path.insert(0, WT)
import maxcut
import src.simulated_bifurcation as sb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from int8_rn import int8_rounding

SIZES = [int(x) for x in os.environ.get("SB_SIZES", "100,500,1000,1500,2000,2500,3000,3500,4000,4500").split(",")]
# "int8" = the public repo's shipped INT8 path (floor rounding);
# "int8_rn" = the revision's round-to-nearest fix (int8_rn.py), the one the paper now reports.
DTYPES = {"fp16": torch.float16, "fp32": torch.float32, "fp64": torch.float64, "int8": torch.int8, "int8_rn": "int8_rn"}
ALPHA, BETA, DT = 0.3, 1.0, 0.4
sb.set_env(time_step=DT, self_coupling_coefficient=ALPHA, adjacency_coupling_coefficient=BETA, noise=False, zeta0=0.0)

def _find_oc():
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(h + "/name").read().strip() == "soctherm_oc":
                return h + "/oc3_event_cnt"
        except OSError:
            pass
    return None
_OC = _find_oc()
def oc3():
    return int(open(_OC).read()) if _OC else -1

def graph(n, seed):
    _n, _e, A = maxcut.import_maxcut(f"MAXCUT_datasets/Course_Grain/g{n}_50_{seed}.txt")
    return A

def refs():
    r = {}
    for f in ("standard_ground_truths.csv", "course_grain_ground_truths.csv"):
        for d in csv.DictReader(open(f)):
            r[d["Name"]] = max(r.get(d["Name"], 0.0), float(d["MAXCUT"]))
    return r

def solve(A, dtype, steps, agents, device="cuda"):
    """Returns (spins [N x agents], seconds). Timer = the solver's own, as in the paper."""
    rn = isinstance(dtype, str) and dtype == "int8_rn"
    with int8_rounding(rn):
        spins, _v, t = sb.minimize(A, domain="spin", device=device, dtype=torch.int8 if rn else dtype,
                                   agents=agents, max_steps=steps, verbose=False, early_stopping=False,
                                   best_only=False)
    if spins.dim() == 1: spins = spins.reshape(-1, 1)
    elif spins.shape[0] != A.shape[0]: spins = spins.t()
    return spins, t

def guarded(fn, *a, retries=3):
    """Run fn; repeat if the over-current counter moved during the run (paper's rule)."""
    for _ in range(retries):
        c0 = oc3(); out = fn(*a); c1 = oc3()
        if c0 == c1:
            return out, c1
        print(f"  oc3 moved {c0}->{c1}; repeating", flush=True)
    raise RuntimeError("throttling persists; check cooling/power mode")

def eta_of(spins, A_t, ref):
    S = spins.to(torch.float64).cpu(); W2 = float(A_t.sum()) / 4.0
    cut = (A_t.sum() - ((A_t @ S) * S).sum(0)) / 4.0
    return ((cut - W2) / (ref - W2)), cut
