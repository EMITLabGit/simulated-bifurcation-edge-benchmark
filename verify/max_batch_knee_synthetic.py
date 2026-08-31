#!/usr/bin/env python3
"""
max_batch_per_size.py -- maximum "free" batch (agents) per graph size,
optionally compared across data types (fp16 / fp32 / fp64).

Per (dtype, size) we sweep agents, time only the real integration_step() loop
with CUDA events, then find the knee by a ROBUST LINEAR FIT:

    per-step(a) ~= floor + k * a
    max free batch = (threshold * base_ref - intercept) / slope

base_ref ("--baseline-mode"):
  global  (default): one FIXED launch floor (smallest graph's floor) per dtype,
      so a graph whose own floor already exceeds the budget (J spilled out of L2)
      reads ~0-1. Curve is monotonic.
  persize: each size vs its own floor (inflates the large-N tail; see memo).

Why compare dtypes: dtype changes BOTH
  (1) memory footprint  -> when J (M^2 * bytes) spills L2 -> the graph-size where
      the curve collapses moves (fp32 spills earlier than fp16, fp64 earlier still);
  (2) compute throughput -> the per-agent slope (fp16 tensor cores fastest;
      fp64 slow, esp. on consumer GPUs).
The L2-crossover graph size per dtype is computed from the GPU's actual L2 size
(queried at runtime) and drawn as a vertical line on the overlay plot.

Usage (Jetson):
  python3 max_batch_per_size.py --dtypes fp16,fp32 \
      --threshold 1.2 --growth 1.2 --steps 800 --repeats 5 \
      --out max_batch_per_size.csv --dump curves.csv --plot max_batch_dtypes.png
"""
import argparse, csv, math, os, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from sb_batch_scaling import make_J, build_integrator, time_steps, DT

DT_BYTES = {"fp16": 2, "fp32": 4, "fp64": 8}


def measure(J, agents, dtype, dev, steps, warmup, repeats):
    integ = build_integrator(J, agents, dtype, dev)
    time_steps(integ, warmup, dev)
    return min(time_steps(integ, steps, dev) for _ in range(repeats))


def sweep_curve(N, dtype, dev, args, early_ref=None):
    J = make_J(N, dev)
    pts, base_lo, a = [], None, 1
    while a <= args.cap:
        try:
            ms = measure(J, a, dtype, dev, args.steps, args.warmup, args.repeats)
        except RuntimeError:
            if dev == "cuda":
                torch.cuda.empty_cache()
            break
        pts.append((a, ms))
        # If global ref is known and we're already above threshold at a>=2, no free batch here
        if early_ref is not None and a >= 2 and ms > args.threshold * early_ref:
            break
        base2 = [m for aa, m in pts if aa >= 2]
        if base2:
            b = min(base2)
            base_lo = b if base_lo is None else min(base_lo, b)
            if ms > args.stop_factor * base_lo:
                break
        a = max(a + 1, int(math.ceil(a * args.growth)))
    if dev == "cuda":
        del J; torch.cuda.empty_cache()
    return pts


def floor_of(pts, gemm_only=False):
    # gemm_only=True: skip a=1 (GEMV path) so floor reflects the GEMM regime only.
    # gemm_only=False (default): include a=1 as the true single-run baseline.
    p2 = [(a, m) for a, m in pts if a >= 2] if gemm_only else pts
    if not p2:
        p2 = pts
    gmin = min(m for _, m in p2)
    flat = [m for _, m in p2 if m <= 1.25 * gmin]
    return statistics.median(flat) if flat else gmin


def knee_from_curve(pts, threshold, base_ref=None, gemm_only=False):
    base = floor_of(pts, gemm_only=gemm_only)
    ref = base if base_ref is None else base_ref
    target = threshold * ref
    rise = [(a, m) for a, m in pts if 1.5 * base <= m <= 8.0 * base]
    if len(rise) >= 3:
        xs = [a for a, _ in rise]; ys = [m for _, m in rise]
        n = len(xs); sx = sum(xs); sy = sum(ys)
        sxx = sum(x * x for x in xs); sxy = sum(x * y for x, y in zip(xs, ys))
        denom = n * sxx - sx * sx
        if denom > 0:
            k = (n * sxy - sx * sy) / denom
            c = (sy - k * sx) / n
            if k > 0:
                return base, max(1, int(round((target - c) / k))), k
    free = [a for a, m in pts if m <= target]
    return base, (max(free) if free else 1), None


def parse_sizes(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part and ":" in part:
            rng, step = part.split(":"); a, b = rng.split("-")
            out += list(range(int(a), int(b) + 1, int(step)))
        elif "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    seen, uniq = set(), []
    for x in out:
        if x not in seen:
            seen.add(x); uniq.append(x)
    return uniq


def l2_bytes(override_mb):
    if override_mb:
        return int(override_mb * 1024 * 1024)
    try:
        v = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0)
        if v:
            return int(v)
    except Exception:
        pass
    return None


def run_dtype(dtname, sizes, dev, args):
    dtype = DT[dtname]
    gemm_only = args.gemm_floor
    print(f"\n===== dtype = {dtname} =====")
    curves = {}
    early_ref = None
    for N in sorted(sizes):
        er = early_ref if args.baseline_mode == "global" else None
        curves[N] = sweep_curve(N, dtype, dev, args, early_ref=er)
        print(f"  swept N={N:>5}  ({len(curves[N])} agent points)")
        if early_ref is None and curves[N]:
            early_ref = floor_of(curves[N], gemm_only=gemm_only)
    smallest = min(s for s in sizes if curves[s]) if any(curves.values()) else None
    ref = floor_of(curves[smallest], gemm_only=gemm_only) if smallest else None
    floor_label = "GEMM floor a≥2" if gemm_only else "floor a≥1 (incl. GEMV)"
    if ref:
        print(f"  global {floor_label} (ref) = {ref*1e3:.1f} us  (from N={smallest})")
    rows = []
    print(f'  {"graph_N":>8} {"max_free_batch":>15} {"floor_us":>9}')
    for N in sizes:
        pts = curves[N]
        if not pts:
            continue
        base_ref = ref if args.baseline_mode == "global" else None
        base, knee, k = knee_from_curve(pts, args.threshold, base_ref, gemm_only=gemm_only)
        rows.append(dict(dtype=dtname, graph_N=N, max_free_batch=knee,
                         floor_ms_per_step=round(base, 5),
                         slope_ms_per_agent=(round(k, 8) if k else None),
                         n_points=len(pts)))
        print(f"  {N:>8} {knee:>15} {base*1e3:>9.1f}")
    return rows, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="100,500,1000,1500,2000,2500,3000,3500,4000,4500")
    ap.add_argument("--dtype", default="fp16", choices=list(DT))
    ap.add_argument("--dtypes", default=None,
                    help="comma list to OVERLAY, e.g. fp16,fp32 (overrides --dtype)")
    ap.add_argument("--threshold", type=float, default=1.2)
    ap.add_argument("--growth", type=float, default=1.2)
    ap.add_argument("--stop-factor", type=float, default=6.0)
    ap.add_argument("--cap", type=int, default=131072)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--baseline-mode", choices=["global", "persize"], default="global")
    ap.add_argument("--gemm-floor", action="store_true", default=False,
                    help="floor from a>=2 only (GEMM path); default uses a=1 (GEMV) as true single-run baseline")
    ap.add_argument("--l2-mb", type=float, default=None,
                    help="override L2 size (MB) for crossover lines; else auto-detected")
    ap.add_argument("--out", default="max_batch_per_size.csv")
    ap.add_argument("--plot", default="max_batch_per_size.png")
    ap.add_argument("--dump", default=None)
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; falling back to cpu", file=sys.stderr)
        args.device = "cpu"
    dev = args.device
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    L2 = l2_bytes(args.l2_mb) if dev == "cuda" else None
    print(f"GPU: {gpu}" + (f"   L2: {L2/1024/1024:.2f} MB" if L2 else "   L2: unknown"))
    floor_mode = "gemm-only (a≥2)" if args.gemm_floor else "a≥1 incl. GEMV"
    print(f"threshold={args.threshold}x  growth={args.growth}  steps={args.steps}  "
          f"repeats={args.repeats}  baseline={args.baseline_mode}  floor={floor_mode}")

    sizes = parse_sizes(args.sizes)
    dtnames = [d.strip() for d in args.dtypes.split(",")] if args.dtypes else [args.dtype]

    all_rows, all_curves, all_dump = [], {}, []
    for dtname in dtnames:
        rows, curves = run_dtype(dtname, sizes, dev, args)
        all_rows += rows
        all_curves[dtname] = curves
        if args.dump:
            all_dump += [(dtname, N, a, m) for N in curves for a, m in curves[N]]

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    print(f"\nWrote {args.out}")
    if args.dump:
        with open(args.dump, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["dtype", "graph_N", "agents", "ms_per_step"])
            w.writerows(all_dump)
        print(f"Wrote {args.dump}  ({len(all_dump)} raw points)")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"fp16": "#1f77b4", "fp32": "#d62728", "fp64": "#2ca02c"}
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for dtname in dtnames:
            r = [x for x in all_rows if x["dtype"] == dtname]
            xs = [x["graph_N"] for x in r]; ys = [x["max_free_batch"] for x in r]
            col = colors.get(dtname, None)
            ax.plot(xs, ys, "o-", color=col, label=f"{dtname} max free batch")
            if L2:
                Mx = math.sqrt(L2 / DT_BYTES[dtname])         # J spills L2 beyond this N
                if min(xs) <= Mx <= max(xs):
                    ax.axvline(Mx, color=col, ls=":", alpha=0.7)
                    ax.annotate(f"{dtname} J>L2\n@~{Mx:.0f}", (Mx, max(ys)),
                                color=col, fontsize=8, ha="center", va="top")
        ax.set_yscale("symlog", base=2); ax.set_xlabel("graph size (nodes)")
        ax.set_ylabel("max free batch (agents)")
        ax.set_title(f"Max parallel runs vs graph size by dtype  ({gpu}, "
                     f"{args.baseline_mode} baseline, thr={args.threshold}x)")
        ax.grid(True, which="both", alpha=0.3); ax.legend()
        fig.tight_layout(); fig.savefig(args.plot, dpi=130)
        print(f"Wrote {args.plot}")
    except Exception as e:
        print(f"(plot skipped: {e})")


if __name__ == "__main__":
    main()
