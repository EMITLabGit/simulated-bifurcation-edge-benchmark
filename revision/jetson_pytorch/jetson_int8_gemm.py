"""Optional: per-iteration cost of a native INT8 GEMM (torch._int_mm, int32 accumulate)
versus the FP32-cast path used by the paper's INT8 solver, at agents=32 (int_mm needs >16 rows).
Usage: python jetson_int8_gemm.py out.csv    Expected time: under 5 min."""
import sys, csv, time, torch
w = csv.writer(open(sys.argv[1], "w", newline="")); w.writerow(["N", "path", "us_per_matmul"])
def bench(f, reps=200):
    for _ in range(10): f()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps * 1e6
for n in [128, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 4608]:   # multiples of 8 for int_mm
    J = torch.randint(-60, 61, (n, n), dtype=torch.int8, device="cuda")
    X = torch.randint(-64, 65, (n, 32), dtype=torch.int8, device="cuda")
    Jf, Jh = J.float(), J.half()
    for path, f in (("int8_int_mm", lambda: torch._int_mm(J, X)),
                    ("fp32_cast", lambda: Jf @ X.float()),
                    ("fp16", lambda: Jh @ X.half())):
        try: w.writerow([n, path, f"{bench(f):.2f}"])
        except RuntimeError as e: w.writerow([n, path, f"unsupported: {e}"])
    print(n, flush=True)
