"""INT8 fixed-point diagnosis. Compares the shipped INT8 path against
(a) round-to-nearest shifts and (b) round-to-nearest + saturating int8 cast,
using the repo's solver unchanged except for monkeypatched update methods."""
import sys, csv, torch
from common import *
from src.simulated_bifurcation.optimizer import symplectic_integrator as si
SI = si.SymplecticIntegrator
torch.set_num_threads(1)
orig = {k: getattr(SI, k) for k in ("momentum_update_q", "position_update_q", "quadratic_momentum_update_q", "__init__")}
STATS = {"n": 0, "wrap": 0, "zero": 0}

def quad_instrumented(self):
    activated = self.activation_function(self.position_q).float()
    out = torch.matmul(self._quadratic_tensor_f, activated) * self.time_step * self.quadratic_scale_scalar
    STATS["n"] += out.numel(); STATS["wrap"] += int((out.abs() > 127).sum()); STATS["zero"] += int(((out != 0) & (out.abs() < 1)).sum())
    if MODE == "orig":
        out_q = out.to(torch.int8)                         # truncation toward zero, wraps out of range
    else:
        out_q = out.round().clamp_(-127, 127).to(torch.int8)  # nearest, saturating
    torch.add(self.momentum_q, out_q, out=self.momentum_q)

def rshift_round(x, s):        # round-to-nearest arithmetic shift
    return x.add_(1 << (s - 1)).__irshift__(s)

def mom_q(self):
    if MODE == "orig": return orig["momentum_update_q"](self)
    self._scratch_i32.copy_(self.position_q).mul_(self.momentum_scale); rshift_round(self._scratch_i32, self.shift)
    self._scratch_i8.copy_(self._scratch_i32.clamp_(-127, 127)); self.momentum_q.add_(self._scratch_i8)

def pos_q(self):
    if MODE == "orig": return orig["position_update_q"](self)
    self._scratch_i32.copy_(self.momentum_q).mul_(self.time_step_q); rshift_round(self._scratch_i32, self.shift)
    self._scratch_i8.copy_(self._scratch_i32.clamp_(-127, 127)); self.position_q.add_(self._scratch_i8)

def init(self, *a, **k):
    orig["__init__"](self, *a, **k)
    if getattr(self, "dtype", None) == torch.int8 and MODE != "orig":
        # round instead of floor for the combined dt*alpha constant
        self.momentum_scale = round(self.time_step * self.self_coupling_coefficient * self.scaling)

SI.quadratic_momentum_update_q = quad_instrumented; SI.momentum_update_q = mom_q; SI.position_update_q = pos_q; SI.__init__ = init

refs = load_refs()
w = csv.writer(open("results/int8_diag.csv", "w", newline=""))
w.writerow(["mode", "N", "seed", "steps", "eta_mean", "eta_min", "frac_plus", "wrap_rate", "subunit_rate"])
ITERS = {100: 82, 1000: 16, 2500: 8, 4500: 5}
for n in [100, 1000, 2500, 4500]:
    for s in range(6000, 6005):
        name = f"g{n}_50_{s}"; A = load(f"{GDIR}/{name}.txt"); At = torch.tensor(A); r = refs[name]; e2 = A.sum() / 4
        for steps in (ITERS[n], 48, 128):
            for MODE in ("fp32", "orig", "fixed"):
                STATS.update(n=0, wrap=0, zero=0)
                dt = torch.float32 if MODE == "fp32" else torch.int8
                sp, _ = run_sb(A, steps, 32, dtype=dt, seed=s * 7 + steps)
                et = (cuts(sp, At) - e2) / (r - e2)
                w.writerow([MODE, n, s, steps, f"{et.mean():.4f}", f"{et.min():.4f}", f"{(sp > 0).double().mean():.4f}",
                            f"{STATS['wrap'] / max(1, STATS['n']):.2e}", f"{STATS['zero'] / max(1, STATS['n']):.3f}"])
        print(name, flush=True)
