"""Ballistic SB with the mean edge weight removed from the coupling matrix.
Solver matrix: J = -(A - m) off the diagonal, 0 on it, m = mean off-diagonal weight. Every term m*s_i*s_j it drops
depends only on the magnetization, so cuts must be (and are) scored on the original A.
Same loop, precision and CUDA-graph path as sb_fast.SBProblem; the subtraction is inside the timed solve."""
import math, torch
from sb_fast import SBProblem
class SBMean(SBProblem):
    def _solve_body(self):
        N = self.N; A = self.A_in.to(torch.float32, copy=True)
        A.sub_(A.sum() / (N * (N - 1))); A.diagonal().zero_()
        scale = self.beta * 0.5 * math.sqrt(N - 1) / torch.sqrt((A * A).sum())
        torch.mul(A, -self.dt * scale, out=A); self.Js.copy_(A); del A
        torch.rand(self.u.shape, out=self.u, device=self.dev); self.x.copy_(self.u.mul_(2).sub_(1))
        torch.rand(self.u.shape, out=self.u, device=self.dev); self.y.copy_(self.u.mul_(2).sub_(1))
        x, y = self.x, self.y
        for k in range(self.K):
            y.add_(x, alpha=self.self_terms[k]); y.addmm_(self.Js, x); x.add_(y, alpha=self.pos_gain)
            torch.gt(x.abs(), 1.0, out=self.mask); y.masked_fill_(self.mask, 0.0); x.clamp_(-1.0, 1.0)
        self.spins.copy_(torch.where(x >= 0, 1.0, -1.0))
