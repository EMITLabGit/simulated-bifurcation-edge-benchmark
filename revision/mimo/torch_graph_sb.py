"""Optional comparison: the same bSB loop written as ordinary PyTorch ops (one kernel per op, like the
benchmark repo), eager vs. captured in one CUDA graph.  Shows how much of the per-iteration launch overhead
CUDA graphs alone remove, versus the fused kernel in sb_mimo.cu.
Usage: python3 torch_graph_sb.py out.csv          (about 1-2 min on the Jetson)"""
import sys, time, csv, torch

def step_fn(J, h, x, y, a_t, dt):
    def one(k):
        a = a_t[k]
        y.add_(dt * (-(1 - a) * x + J @ x + h))
        x.add_(dt * y)
        m = x.abs() > 1
        x.copy_(torch.where(m, torch.sign(x), x)); y.masked_fill_(m, 0)
    return one

def run(N, B, K, dev, graph, reps=50):
    g = torch.Generator(device="cpu").manual_seed(0)
    J = (torch.randn(N, N, generator=g) / N).to(dev); J = (J + J.T) / 2; J.fill_diagonal_(0)
    h = (torch.randn(N, B, generator=g) * 0.05).to(dev)
    x0 = (torch.rand(N, B, generator=g) * 0.2 - 0.1).to(dev); y0 = x0.clone() * 0.5
    x, y = x0.clone(), y0.clone(); a_t = torch.arange(K, device=dev, dtype=torch.float32) / K
    one = step_fn(J, h, x, y, a_t, 1.0)
    def solve():
        for k in range(K): one(k)
    if graph:
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3): solve()
        torch.cuda.current_stream().wait_stream(s)
        G = torch.cuda.CUDAGraph()
        with torch.cuda.graph(G): solve()
        run1 = G.replay
    else:
        run1 = solve
    for _ in range(5): run1()
    torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        x.copy_(x0); y.copy_(y0); torch.cuda.synchronize()
        t = time.perf_counter(); run1(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    ts.sort(); return ts[len(ts) // 2]

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "torch_graph.csv"
    dev = "cuda"; w = csv.writer(open(out, "w", newline=""))
    w.writerow(["N", "B", "K", "mode", "median_ms", "us_per_iter"])
    for N in (32, 64):
        for B in (1, 144):
            for K in (50,):
                for graph in (False, True):
                    try:
                        t = run(N, B, K, dev, graph)
                        w.writerow([N, B, K, "cuda_graph" if graph else "eager", f"{t*1e3:.4f}", f"{t*1e6/K:.2f}"])
                        print(N, B, K, "graph" if graph else "eager", f"{t*1e3:.3f} ms  {t*1e6/K:.1f} us/iter", flush=True)
                    except Exception as e:  # keep going; report the failure
                        w.writerow([N, B, K, ("cuda_graph" if graph else "eager") + "_FAILED", str(e)[:80], ""])
                        print("FAILED", N, B, graph, e, flush=True)
    print("TORCH-GRAPH-DONE")
