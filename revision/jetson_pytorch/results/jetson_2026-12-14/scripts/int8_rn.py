"""INT8 round-to-nearest fix .

The public benchmark repo still ships the original INT8 path, which floors the
arithmetic shifts and truncates the coupling term toward zero. The revision's
"INT8 matches FP32" result uses round-to-nearest shifts, a saturating int8 cast,
and a rounded dt*alpha constant. This module applies that fix by swapping the
SymplecticIntegrator update methods, so the repo itself stays unchanged.

    from int8_rn import int8_rounding
    with int8_rounding(True):
        sb.minimize(..., dtype=torch.int8)

Mirrors analysis/int8_patch.py (MODE="fix") without the instrumentation."""
import contextlib, torch
from src.simulated_bifurcation.optimizer import symplectic_integrator as _si

_SI = _si.SymplecticIntegrator
_ORIG = {k: getattr(_SI, k) for k in
         ("__init__", "momentum_update_q", "position_update_q", "quadratic_momentum_update_q")}


def _rshift_round(x, s):                      # round-to-nearest arithmetic shift, in place
    return x.add_(1 << (s - 1)).__irshift__(s)


def _init(self, *a, **k):
    _ORIG["__init__"](self, *a, **k)
    if hasattr(self, "momentum_scale"):       # only set on the INT8 path
        self.momentum_scale = round(self.time_step * self.self_coupling_coefficient * self.scaling)


def _mom_q(self):
    self._scratch_i32.copy_(self.position_q).mul_(self.momentum_scale)
    _rshift_round(self._scratch_i32, self.shift)
    self._scratch_i8.copy_(self._scratch_i32.clamp_(-127, 127))
    self.momentum_q.add_(self._scratch_i8)


def _pos_q(self):
    self._scratch_i32.copy_(self.momentum_q).mul_(self.time_step_q)
    _rshift_round(self._scratch_i32, self.shift)
    self._scratch_i8.copy_(self._scratch_i32.clamp_(-127, 127))
    self.position_q.add_(self._scratch_i8)


def _quad_q(self):
    activated = self.activation_function(self.position_q).float()
    out = torch.matmul(self._quadratic_tensor_f, activated) * self.time_step * self.quadratic_scale_scalar
    torch.add(self.momentum_q, out.round_().clamp_(-127, 127).to(torch.int8), out=self.momentum_q)


_FIX = {"__init__": _init, "momentum_update_q": _mom_q,
        "position_update_q": _pos_q, "quadratic_momentum_update_q": _quad_q}


@contextlib.contextmanager
def int8_rounding(enabled=True):
    """Within the block, the INT8 solver uses the round-to-nearest fix."""
    if not enabled:
        yield; return
    for k, f in _FIX.items(): setattr(_SI, k, f)
    try:
        yield
    finally:
        for k, f in _ORIG.items(): setattr(_SI, k, f)
