"""SB with an int8 matrix and int8-quantized positions on the tensor cores (torch._int_mm), CUDA-graph whole solve.
Same update as sb_fast.SBProblem (cc or bsb); the coupling term uses x quantized to round(127 x) each step:
  y += st_k x - c (A q(x)) / 127,   q(x) = round(127 x) in int8.   A (0/1) is exact in int8.
Shapes padded to multiples of 8 (padding rows/columns of A are zero, so padded spins never couple)."""
import math, torch
class SBInt8:
    def __init__(self, N, agents, K, device="cuda", variant="bsb", alpha=0.3, dt=0.4, a0=1.0):
        self.N, self.B, self.K, self.var, self.dt, self.alpha, self.a0 = N, agents, K, variant, dt, alpha, a0
        self.Np = (N + 7) // 8 * 8; Bp = max(8, (agents + 7) // 8 * 8); self.Bp = Bp
        self.A_in = torch.zeros((self.Np, self.Np), dtype=torch.int8, device=device)
        self.x = torch.empty((self.Np, Bp), dtype=torch.float32, device=device); self.y = torch.empty_like(self.x)
        self.t = torch.empty_like(self.x); self.q = torch.empty((self.Np, Bp), dtype=torch.int8, device=device)
        self.mask = torch.empty_like(self.x, dtype=torch.bool); self.sc = torch.empty((1, 1), device=device)
        self.spins = torch.empty_like(self.x); self.graph = None; self.dev = device
        self.st = [-dt * alpha] * K if variant == "cc" else [-dt * (a0 - a0 * k / K) for k in range(K)]
        self.pg = dt if variant == "cc" else dt * a0
    def load(self, A):
        self.A_in.zero_(); self.A_in[:self.N, :self.N].copy_(torch.as_tensor(A).to(torch.int8))
    def _body(self):
        m = self.A_in.sum(dtype=torch.float32)                      # = ||A||_F^2 for 0/1
        self.sc.copy_((torch.rsqrt(m) * (-self.dt * 0.5 * math.sqrt(self.N - 1) / 127.0)).view(1, 1))
        torch.rand(self.x.shape, out=self.x, device=self.dev); self.x.mul_(2).sub_(1)
        torch.rand(self.y.shape, out=self.y, device=self.dev); self.y.mul_(2).sub_(1)
        x, y = self.x, self.y
        for k in range(self.K):
            y.add_(x, alpha=self.st[k])
            torch.mul(x, 127.0, out=self.t); self.t.round_(); self.q.copy_(self.t)
            F = torch._int_mm(self.A_in, self.q)                     # int32 (Np, Bp), tensor cores
            y.addcmul_(F.to(torch.float32), self.sc)
            x.add_(y, alpha=self.pg)
            torch.gt(x.abs(), 1.0, out=self.mask); y.masked_fill_(self.mask, 0.0); x.clamp_(-1.0, 1.0)
        self.spins.copy_(torch.where(x >= 0, 1.0, -1.0))
    def capture(self, warm=2):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warm): self._body()
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph): self._body()
        torch.cuda.synchronize()
    def solve_graph(self):
        self.graph.replay(); torch.cuda.synchronize(); return self.spins[:self.N, :self.B]
