"""Standalone SB loop for the journal revision: same update as the paper's solver, with
(1) eager mode (one Python dispatch per op, like the repo) and
(2) CUDA-graph mode: the WHOLE solve (cast + scale + random init + K iterations + sign) is
    captured once per (N, dtype, agents, K) and replayed with one launch.
Also implements Goto et al. 2021 ballistic (bSB) and discrete (dSB) SB with the standard
linear pumping ramp, for the variant comparison.

Variants
  cc  : paper's constant-coefficient loop  y += dt(-alpha x + beta* J x); x += dt y; walls
  bsb : y += dt(-(a0 - a(k)) x + c0 J x);   x += dt a0 y; walls        a(k) = a0 k / K
  dsb : same as bsb but J sign(x)
J = -A for MAXCUT. beta* = beta sqrt(N-1) / (2 ||J||_F)   (paper Eq. 5).
c0 = 0.5 / (sqrt(N) * sigma_J), sigma_J = sqrt(sum J^2 / (N(N-1)))   (Goto 2021).
Note c0 = 0.5 sqrt(N-1)/||J||_F, i.e. c0 == beta*(beta=1)."""
import math, torch

class SBProblem:
    """Static buffers for one problem shape. load(A) copies a new instance in (counted in the timed region)."""

    def __init__(self, N, agents, K, dtype, device, variant="cc", alpha=0.3, beta=1.0, dt=0.4,
                 a0=1.0, P=1):
        self.N, self.B, self.K, self.dtype, self.dev, self.var = N, agents, K, dtype, device, variant
        self.alpha, self.beta, self.dt, self.a0, self.P = alpha, beta, dt, a0, P
        shp = (P, N, N) if P > 1 else (N, N)
        self.A_in = torch.zeros(shp, dtype=torch.float16 if dtype == torch.float16 else torch.float32, device=device)
        sx = (P, N, agents) if P > 1 else (N, agents)
        self.Js = torch.empty(shp, dtype=dtype, device=device)
        self.x = torch.empty(sx, dtype=dtype, device=device)
        self.y = torch.empty(sx, dtype=dtype, device=device)
        self.u = torch.empty(sx, dtype=torch.float32, device=device)
        self.mask = torch.empty(sx, dtype=torch.bool, device=device)
        self.spins = torch.empty(sx, dtype=dtype, device=device)
        self.graph = None
        if variant == "cc":
            self.self_terms = [-dt * alpha] * K
            self.pos_gain = dt
        else:
            self.self_terms = [-dt * (a0 - a0 * k / K) for k in range(K)]
            self.pos_gain = dt * a0

    def load(self, A):
        """A: numpy/tensor 0/1 adjacency (or a list of P of them). Host->device copy, outside the solve."""
        if self.P > 1:
            for p in range(self.P):
                self.A_in[p].copy_(torch.as_tensor(A[p]), non_blocking=False)
        else:
            self.A_in.copy_(torch.as_tensor(A), non_blocking=False)

    # ---- one full solve, written only with ops that are CUDA-graph capturable ----
    def _solve_body(self):
        A = self.A_in.to(torch.float32, copy=True)   # copy: in-place scaling below must not touch A_in
        if self.P > 1:
            fro = torch.sqrt((A * A).sum(dim=(1, 2), keepdim=True))
        else:
            fro = torch.sqrt((A * A).sum())
        scale = self.beta * 0.5 * math.sqrt(self.N - 1) / fro       # beta* (cc) == c0 (bsb/dsb, beta=1)
        # J = -A, pre-scaled by dt*beta* so the per-step matmul needs no device scalar
        torch.mul(A, -self.dt * scale, out=A)
        self.Js.copy_(A)
        del A
        torch.rand(self.u.shape, out=self.u, device=self.dev); self.x.copy_(self.u.mul_(2).sub_(1))
        torch.rand(self.u.shape, out=self.u, device=self.dev); self.y.copy_(self.u.mul_(2).sub_(1))
        mm = torch.baddbmm if self.P > 1 else torch.addmm
        x, y = self.x, self.y
        for k in range(self.K):
            y.add_(x, alpha=self.self_terms[k])                       # self-coupling
            act = x if self.var != "dsb" else torch.sign(x)
            if self.P > 1:
                y.baddbmm_(self.Js, act)
            else:
                y.addmm_(self.Js, act)                                # coupling: y += dt beta* J x
            x.add_(y, alpha=self.pos_gain)                            # position
            torch.gt(x.abs(), 1.0, out=self.mask)                     # inelastic walls
            y.masked_fill_(self.mask, 0.0)
            x.clamp_(-1.0, 1.0)
        self.spins.copy_(torch.where(x >= 0, 1.0, -1.0))

    def solve_eager(self):
        self._solve_body()
        if self.dev != "cpu":
            torch.cuda.synchronize()
        return self.spins

    def capture(self, warm=2):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warm):
                self._solve_body()
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._solve_body()
        torch.cuda.synchronize()

    def solve_graph(self):
        self.graph.replay(); torch.cuda.synchronize()
        return self.spins


def load_graph(path):
    import numpy as np
    with open(path) as f:
        n, m = map(int, f.readline().split())
        d = np.loadtxt(f, ndmin=2)
    A = np.zeros((n, n), dtype=np.uint8)
    i = d[:, 0].astype(int) - 1; j = d[:, 1].astype(int) - 1
    A[i, j] = 1; A[j, i] = 1
    return A


def eta(spins, A64, ref):
    """spins (N, agents) on any device; A64 float64 CPU tensor. Returns eta per agent."""
    S = spins.detach().to("cpu", torch.float64)
    W2 = float(A64.sum()) / 4.0
    cut = (A64.sum() - ((A64 @ S) * S).sum(0)) / 4.0
    return (cut - W2) / (ref - W2)
