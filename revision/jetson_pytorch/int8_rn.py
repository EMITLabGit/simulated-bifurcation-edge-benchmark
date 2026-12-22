"""INT8 round-to-nearest fix .

The public benchmark repo still ships the original INT8 path, which floors the
arithmetic shifts and truncates the coupling term toward zero. The revision's
"INT8 matches FP32" result uses round-to-nearest shifts, a saturating int8 cast,
and a rounded dt*alpha constant. This module applies that fix by swapping the
SymplecticIntegrator update methods, so the repo itself stays unchanged.

    from int8_rn import int8_rounding
    with int8_rounding(True):
        sb.minimize(..., dtype=torch.int8)

With exact_dt=True (dtype "int8_dt") the two scalar multipliers also get 12
fractional bits instead of 6: dt = 0.4 becomes 1638/4096 (0.39990, was
25/64 = 0.39062, 2.3% low) and dt*alpha = -0.12 becomes -492/4096 (-0.12012,
was -8/64 = -0.125). The state stays int8 with 6 fractional bits, and the
update is the same int32 multiply and rounded shift, so the cost is unchanged.

Mirrors analysis/int8_patch.py (MODE="fix" / "fixdt") without the instrumentation."""
import contextlib, torch
from src.simulated_bifurcation.optimizer import symplectic_integrator as _si

_SI = _si.SymplecticIntegrator
_ORIG = {k: getattr(_SI, k) for k in
         ("__init__", "momentum_update_q", "position_update_q", "quadratic_momentum_update_q")}


def _rshift_round(x, s):                      # round-to-nearest arithmetic shift, in place
    return x.add_(1 << (s - 1)).__irshift__(s)


CSHIFT = 12                                   # fractional bits of the scalar multipliers (exact_dt)
_EXACT = False


def _init(self, *a, **k):
    _ORIG["__init__"](self, *a, **k)
    if hasattr(self, "momentum_scale"):       # only set on the INT8 path
        if _EXACT:
            self.cshift = CSHIFT
            self.time_step_q = round(self.time_step * (1 << CSHIFT))
            self.momentum_scale = round(self.time_step * self.self_coupling_coefficient * (1 << CSHIFT))
        else:
            self.cshift = self.shift
            self.momentum_scale = round(self.time_step * self.self_coupling_coefficient * self.scaling)


def _mom_q(self):
    self._scratch_i32.copy_(self.position_q).mul_(self.momentum_scale)
    _rshift_round(self._scratch_i32, self.cshift)
    self._scratch_i8.copy_(self._scratch_i32.clamp_(-127, 127))
    self.momentum_q.add_(self._scratch_i8)


def _pos_q(self):
    self._scratch_i32.copy_(self.momentum_q).mul_(self.time_step_q)
    _rshift_round(self._scratch_i32, self.cshift)
    self._scratch_i8.copy_(self._scratch_i32.clamp_(-127, 127))
    self.position_q.add_(self._scratch_i8)


def _quad_q(self):
    activated = self.activation_function(self.position_q).float()
    out = torch.matmul(self._quadratic_tensor_f, activated) * self.time_step * self.quadratic_scale_scalar
    torch.add(self.momentum_q, out.round_().clamp_(-127, 127).to(torch.int8), out=self.momentum_q)


_FIX = {"__init__": _init, "momentum_update_q": _mom_q,
        "position_update_q": _pos_q, "quadratic_momentum_update_q": _quad_q}


@contextlib.contextmanager
def int8_rounding(enabled=True, exact_dt=False):
    """Within the block, the INT8 solver uses the round-to-nearest fix
    (and, with exact_dt, 12-bit dt and dt*alpha constants)."""
    global _EXACT
    if not enabled:
        yield; return
    for k, f in _FIX.items(): setattr(_SI, k, f)
    _EXACT = exact_dt
    try:
        yield
    finally:
        _EXACT = False
        for k, f in _ORIG.items(): setattr(_SI, k, f)
