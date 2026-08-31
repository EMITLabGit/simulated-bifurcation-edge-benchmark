#!/usr/bin/env python3
"""
ncu_batch50.py  --  NCU kernel profiling at fixed agents=50, selected node sizes.

Companion to max_batch_per_size.py.  Instead of sweeping batch sizes with CUDA
events, this script runs Nsight Compute (ncu) for each (dtype, node_size) at a
fixed batch of FIXED_AGENTS agents, collecting the same profiling metrics as
TABLE I so you can build TABLE II (batch=50 comparison).

Architecture:
  Driver mode  (default):  spawns `ncu` as a subprocess for every (dtype, N),
                           parses CSV output, prints & saves the metric table.
  Target mode  (--_target): called by ncu; runs warmup then the profiled region
                            bracketed with cudaProfilerStart/Stop.

Usage:
  python3 ncu_batch50.py --sizes 1000,3000 --dtypes fp16,fp32,fp64,int8
  python3 ncu_batch50.py --sizes 1000,3000 --dtypes fp16,fp32 --out ncu_batch50.csv

Jetson note:
  NCU usually requires root on Jetson:
    python3 ncu_batch50.py --sizes 1000,3000 --sudo

Requirements:
  ncu on PATH (Nsight Compute >= 2021.1)
  Same environment as max_batch_per_size.py (sb_batch_scaling importable)
"""

import argparse, csv, io, os, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Configuration ─────────────────────────────────────────────────────────────
FIXED_AGENTS = 50

# ── NCU metrics (match TABLE I columns) ──────────────────────────────────────
# Tuple: (lookup_key, display_name, unit, aggregation, from_section)
#   from_section=True  → comes from --section SpeedOfLight (parsed by display name)
#   from_section=False → comes from --metrics (parsed by metric ID)
METRICS = [
    ("sm__cycles_elapsed.avg.per_second",                "SM Frequency",             "MHz",   "avg", False),
    ("sm__cycles_elapsed.sum",                           "Elapsed Cycles",            "cycle", "sum", False),
    ("Memory Throughput",                                "Memory Throughput",         "%",     "avg", True),
    ("gpu__time_duration.sum",                           "Duration",                  "us",    "sum", False),
    ("l1tex__throughput.avg.pct_of_peak_sustained_active","L1/TEX Cache Throughput",  "%",     "avg", False),
    ("lts__throughput.avg.pct_of_peak_sustained_elapsed","L2 Cache Throughput",       "%",     "avg", False),
    ("sm__cycles_active.sum",                            "SM Active Cycles",          "cycle", "sum", False),
    ("Compute (SM) Throughput",                          "Compute (SM) Throughput",   "%",     "avg", True),
]

# Raw metric IDs passed to --metrics (section metrics are collected via --section SpeedOfLight)
METRIC_IDS = [m[0] for m in METRICS if not m[4]]


def convert(metric_id: str, value: float) -> float:
    """Apply post-parse unit conversion."""
    if "per_second" in metric_id:    return value / 1e6   # Hz  → MHz
    if "time_duration" in metric_id: return value / 1e3   # ns  → μs
    return value


# ═══════════════════════════════════════════════════════════════════════════════
# TARGET MODE  (called as a subprocess by ncu)
# ═══════════════════════════════════════════════════════════════════════════════

def run_target(dtype_name: str, N: int, steps: int, warmup: int):
    """
    Run warmup (unprofiled), then bracket the real steps with
    cudaProfilerStart / cudaProfilerStop so NCU --profile-from-start off
    captures only the steady-state kernel invocations.
    """
    from sb_batch_scaling import make_J, build_integrator, time_steps, DT
    import torch

    dev   = "cuda" if torch.cuda.is_available() else "cpu"
    J     = make_J(N, dev)
    integ = build_integrator(J, FIXED_AGENTS, DT[dtype_name], dev)

    # ── Warmup (outside profiling scope) ─────────────────────────────────────
    time_steps(integ, warmup, dev)
    if dev == "cuda":
        torch.cuda.synchronize()

    # ── Profiled region ───────────────────────────────────────────────────────
    if dev == "cuda":
        torch.cuda.cudart().cudaProfilerStart()

    time_steps(integ, steps, dev)

    if dev == "cuda":
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


# ═══════════════════════════════════════════════════════════════════════════════
# CSV PARSING
# ═══════════════════════════════════════════════════════════════════════════════

def parse_ncu_csv(raw: str) -> dict:
    """
    Parse NCU --csv output.  NCU writes one row per (kernel_invocation × metric).
    Returns {metric_id: [float, ...]} — a list of values across all profiled launches.

    Handles both formats:
      row-per-metric:   columns include "Metric Name" and "Metric Value"
      column-per-metric: each metric is its own column header
    """
    result: dict = {m[0]: [] for m in METRICS}

    # Strip NCU status lines (start with ==)
    lines  = [ln for ln in raw.splitlines() if not ln.startswith("==")]
    clean  = "\n".join(lines)
    reader = csv.DictReader(io.StringIO(clean))

    if not reader.fieldnames:
        return result

    fields = [f.strip('"') for f in reader.fieldnames]

    if "Metric Name" in fields and "Metric Value" in fields:
        # Row-per-metric format
        for row in reader:
            mid = row.get("Metric Name", "").strip('"').strip()
            if mid in result:
                raw_val = row.get("Metric Value", "").strip('"').replace(",", "")
                try:
                    result[mid].append(float(raw_val))
                except ValueError:
                    pass
    else:
        # Column-per-metric format
        for row in reader:
            for col, val in row.items():
                col_c = col.strip('"').strip()
                if col_c in result:
                    try:
                        result[col_c].append(float(str(val).replace(",", "")))
                    except (ValueError, AttributeError):
                        pass

    return result


def aggregate(vals: list, agg: str):
    if not vals:
        return None
    return (sum(vals) / len(vals)) if agg == "avg" else sum(vals)


# ═══════════════════════════════════════════════════════════════════════════════
# DRIVER MODE
# ═══════════════════════════════════════════════════════════════════════════════

def find_ncu(override=None) -> str:
    candidates = ([override] if override else []) + [
        "ncu",
        "nv-nsight-cu-cli",
        "/usr/local/cuda/bin/ncu",
        "/opt/nvidia/nsight-compute/ncu",
        "/usr/bin/ncu",
    ]
    for cand in candidates:
        if not cand:
            continue
        try:
            r = subprocess.run([cand, "--version"], capture_output=True, timeout=5)
            if r.returncode == 0:
                return cand
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        "ncu not found on PATH.  Install Nsight Compute or pass --ncu /path/to/ncu"
    )


def profile_one(ncu, dtype_name, N, steps, warmup, sudo, kernel_filter) -> dict:
    metrics_str = ",".join(METRIC_IDS)
    script = os.path.abspath(__file__)

    cmd = (["sudo"] if sudo else []) + [
        ncu,
        "--csv",
        "--profile-from-start", "off",   # only profile between cudaProfilerStart/Stop
        "--metrics", metrics_str,
        "--section", "SpeedOfLight",      # provides Memory Throughput & Compute (SM) Throughput
        "--target-processes", "all",
    ]
    if kernel_filter:
        cmd += ["--kernel-name", kernel_filter]
    cmd += [
        sys.executable, script,
        "--_target", dtype_name, str(N),
        "--steps",  str(steps),
        "--warmup", str(warmup),
    ]

    print(f"  running ncu for {dtype_name} N={N} ... ", end="", flush=True)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        print("TIMEOUT")
        return {}

    raw_vals = parse_ncu_csv(r.stdout)
    found = sum(1 for v in raw_vals.values() if v)

    if found == 0:
        print(f"WARNING: 0 metrics parsed")
        if r.stderr:
            print(f"    stderr: {r.stderr[-400:]}", file=sys.stderr)
        return {}

    print(f"ok ({found}/{len(METRICS)} metrics)")

    result = {}
    for mid, _, _, agg, _ in METRICS:
        v = aggregate(raw_vals[mid], agg)
        result[mid] = convert(mid, v) if v is not None else None
    return result


def parse_sizes(spec: str) -> list:
    out = []
    for p in spec.split(","):
        p = p.strip()
        if "-" in p:
            a, b = p.split("-")
            out += list(range(int(a), int(b) + 1))
        elif p:
            out.append(int(p))
    return sorted(set(out))


def print_table(all_results, dtnames, sizes):
    COL_W = 26
    header = [f"{'Metric':<{COL_W}}", f"{'Unit':<7}"]
    for dt in dtnames:
        for N in sizes:
            header.append(f"{dt}/{N}N".rjust(13))
    print("  ".join(header))
    print("-" * (COL_W + 9 + 15 * len(dtnames) * len(sizes)))

    for mid, disp, unit, _, __ in METRICS:
        row = [f"{disp:<{COL_W}}", f"{unit:<7}"]
        for dt in dtnames:
            for N in sizes:
                v = all_results.get((dt, N), {}).get(mid)
                cell = "N/A" if v is None else f"{v:,.2f}"
                row.append(cell.rjust(13))
        print("  ".join(row))


def main():
    global FIXED_AGENTS
    ap = argparse.ArgumentParser(
        description="NCU profiling at fixed batch=50 for selected node sizes."
    )
    ap.add_argument("--sizes",       default="1000,3000",
                    help="comma-separated node sizes (default: 1000,3000)")
    ap.add_argument("--dtypes",      default="fp16,fp32,fp64",
                    help="comma-separated dtypes (default: fp16,fp32,fp64)")
    ap.add_argument("--agents",      type=int, default=FIXED_AGENTS,
                    help=f"fixed batch size (default: {FIXED_AGENTS})")
    ap.add_argument("--steps",       type=int, default=10,
                    help="integration steps to profile (NCU times all of them)")
    ap.add_argument("--warmup",      type=int, default=20,
                    help="warmup steps before profiling starts")
    ap.add_argument("--ncu",         default=None,
                    help="path to ncu binary (auto-detected if not set)")
    ap.add_argument("--sudo",        action="store_true",
                    help="prepend sudo to ncu (often needed on Jetson)")
    ap.add_argument("--kernel-name", default=None,
                    help="NCU --kernel-name regex filter, e.g. 'sgemm|volta'")
    ap.add_argument("--out",         default="ncu_batch50.csv",
                    help="output CSV path")
    # Hidden target-mode flag (used when spawned as ncu subprocess)
    ap.add_argument("--_target",     nargs=2, metavar=("DTYPE", "N"),
                    help=argparse.SUPPRESS)
    args = ap.parse_args()

    # Propagate custom agents value into the global (used by run_target)
    FIXED_AGENTS = args.agents

    # ── Target mode ───────────────────────────────────────────────────────────
    if args._target:
        run_target(args._target[0], int(args._target[1]),
                   steps=args.steps, warmup=args.warmup)
        return

    # ── Driver mode ───────────────────────────────────────────────────────────
    ncu     = find_ncu(args.ncu)
    sizes   = parse_sizes(args.sizes)
    dtnames = [d.strip() for d in args.dtypes.split(",")]

    print(f"NCU:    {ncu}")
    print(f"Agents: {FIXED_AGENTS} (fixed)")
    print(f"Sizes:  {sizes}")
    print(f"Dtypes: {dtnames}")
    print(f"Steps:  {args.steps}  Warmup: {args.warmup}")
    if args.kernel_name:
        print(f"Filter: --kernel-name '{args.kernel_name}'")
    print()

    all_results = {}
    for dtname in dtnames:
        print(f"\n===== dtype={dtname} =====")
        for N in sizes:
            all_results[(dtname, N)] = profile_one(
                ncu, dtname, N,
                steps=args.steps,
                warmup=args.warmup,
                sudo=args.sudo,
                kernel_filter=args.kernel_name,
            )

    # ── Print results table ───────────────────────────────────────────────────
    print(f"\n\n=== NCU Profiling Results: agents={FIXED_AGENTS} ===\n")
    print_table(all_results, dtnames, sizes)

    # ── Save CSV ──────────────────────────────────────────────────────────────
    metric_ids    = [m[0] for m in METRICS]
    display_names = [m[1] for m in METRICS]
    units         = [m[2] for m in METRICS]


    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dtype", "graph_N", "agents"] + display_names)
        w.writerow(["",      "",        ""]       + units)
        for dtname in dtnames:
            for N in sizes:
                data = all_results.get((dtname, N), {})
                vals = [data.get(mid) for mid in metric_ids]
                w.writerow(
                    [dtname, N, FIXED_AGENTS] +
                    [(f"{v:.4f}" if v is not None else "") for v in vals]
                )

    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
