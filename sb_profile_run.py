#!/usr/bin/env python3
"""
sb_profile_run.py -- Driver + target for NCU profiling of SB at fixed conditions.

Reproduces the original sb_profile runs:
  - Loads real MAXCUT graphs from MAXCUT_datasets/Course_Grain/
  - Uses per-size time_step and convergence step counts from ConvergenceParameters/
  - Brackets the SB hot loop with cudaProfilerStart/Stop

Driver mode (default): spawns ncu for each (size, agents) pair automatically.
Target mode (--_target): called by ncu; runs warmup then the profiled region.

Usage:
  sudo python3 sb_profile_run.py                        # sizes 1000,3000 x agents 1,50
  sudo python3 sb_profile_run.py --sizes 1000,3000 --agents 1,50
  sudo python3 sb_profile_run.py --sizes 1000 --agents 1 --no-sudo   # if already root
"""

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
CONVERGENCE_DIR = os.path.join(ROOT, "ConvergenceParameters")
DATASET_DIR     = os.path.join(ROOT, "MAXCUT_datasets", "Course_Grain")
OUT_DIR         = os.path.join(ROOT, "sb_profile")


# ── Helpers shared by both modes ──────────────────────────────────────────────

def load_time_steps(dtype_str):
    path = os.path.join(CONVERGENCE_DIR, f"{dtype_str}_time_step_data.txt")
    result = {}
    with open(path) as f:
        for line in f.readlines()[1:]:
            parts = re.split(r"\s+", line.strip())
            if len(parts) >= 2 and parts[0]:
                try:
                    result[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    return result


def load_convergence(dtype_str):
    path = os.path.join(CONVERGENCE_DIR, f"{dtype_str}_maxcut_convergence_result.txt")
    result = {}
    with open(path) as f:
        for line in f.readlines()[1:]:
            parts = re.split(r"\s+", line.strip())
            if len(parts) >= 2 and parts[0]:
                try:
                    result[parts[0]] = int(parts[1])
                except ValueError:
                    pass
    return result


def find_ncu():
    candidates = [
        "ncu",
        "/opt/nvidia/nsight-compute/2024.3.1/target/linux-v4l_l4t-t210-a64/ncu",
        "/usr/local/cuda/bin/ncu",
        "/usr/bin/ncu",
    ]
    for c in candidates:
        try:
            r = subprocess.run([c, "--version"], capture_output=True, timeout=5)
            if r.returncode == 0:
                return c
        except FileNotFoundError:
            continue
    raise FileNotFoundError("ncu not found. Install Nsight Compute or add it to PATH.")


# ═══════════════════════════════════════════════════════════════════════════════
# TARGET MODE  (called as subprocess by ncu)
# ═══════════════════════════════════════════════════════════════════════════════

def run_target(size, agents, dtype_str, device, dom="maxcut"):
    import torch
    import src.simulated_bifurcation as sb
    import maxcut

    dtype_map = {"fp16": torch.float16, "fp32": torch.float32,
                 "fp64": torch.float64, "int8": torch.int8}
    dtype = dtype_map[dtype_str]

    size_key   = f"g{size}"
    # flat dataset layout, with fallback to the old per-size subdirectory
    graph_file = os.path.join(DATASET_DIR, f"{size_key}_50_6000.txt")
    if not os.path.exists(graph_file):
        graph_file = os.path.join(DATASET_DIR, size_key, f"{size_key}_50_6000.txt")

    if not os.path.exists(graph_file):
        sys.exit(f"Graph file not found: {graph_file}")

    # paper operating point (matches all locked benchmarks; converged iteration
    # counts, no +2 margin) — replaces the legacy ConvergenceParameters values
    ITERS = {100: 82, 500: 22, 1000: 16, 1500: 12, 2000: 10,
             2500: 8, 3000: 7, 3500: 6, 4000: 5, 4500: 5}
    max_steps = ITERS[size]

    print(f"  size={size}  agents={agents}  dt=0.4  max_steps={max_steps}")

    num_nodes, num_edges, array = maxcut.import_maxcut(graph_file)
    domain = "spin"
    if dom == "qubo":
        array = maxcut.adjacency_to_maxcut_qubo(array)
        domain = "binary"
    sb.set_env(time_step=0.4, self_coupling_coefficient=0.3,
               adjacency_coupling_coefficient=1.0, noise=False, zeta0=0.0)

    # Warmup (outside profiling scope)
    sb.minimize(array, domain=domain, device=device, dtype=dtype,
                agents=agents, max_steps=max_steps,
                early_stopping=False, verbose=False)
    if device == "cuda":
        torch.cuda.synchronize()

    # Profiled region
    if device == "cuda":
        torch.cuda.cudart().cudaProfilerStart()

    sb.minimize(array, domain=domain, device=device, dtype=dtype,
                agents=agents, max_steps=max_steps,
                early_stopping=False, verbose=False)

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


# ═══════════════════════════════════════════════════════════════════════════════
# DRIVER MODE
# ═══════════════════════════════════════════════════════════════════════════════

GPU_FREQ_NODE = "/sys/class/devfreq/17000000.gpu"


def find_python_with_torch():
    """The ncu child must use a python that can import torch. On this Jetson
    only the pytorch_venv interpreter works, so probe candidates instead of
    trusting sys.executable (running via sudo or without the venv activated
    would otherwise fail with ModuleNotFoundError)."""
    candidates = [
        os.environ.get("SB_PYTHON", ""),
        sys.executable,
        os.path.expanduser("~/pytorch_venv/bin/python3"),
    ]
    candidates = [c for c in candidates if c]
    for c in candidates:
        if not os.path.exists(c):
            continue
        r = subprocess.run([c, "-c", "import torch"], capture_output=True, timeout=120)
        if r.returncode == 0:
            return c
    sys.exit("No python interpreter with torch found (tried: %s)" % ", ".join(candidates))


def check_clocks_locked():
    """Benchmarking policy: GPU must be pinned by jetson_clocks (min == max)."""
    try:
        mn = open(os.path.join(GPU_FREQ_NODE, "min_freq")).read().strip()
        mx = open(os.path.join(GPU_FREQ_NODE, "max_freq")).read().strip()
    except OSError:
        print("WARNING: cannot read GPU devfreq; clock state unknown")
        return
    if mn != mx:
        sys.exit(
            f"GPU clock not locked (min={int(mn)/1e6:.0f} MHz, max={int(mx)/1e6:.0f} MHz).\n"
            "Run 'sudo jetson_clocks' first so profiles match the locked-clock benchmarks."
        )
    print(f"GPU clock locked at {int(mx)/1e6:.0f} MHz")


def run_driver(sizes, agents_list, dtype_str, device, sudo, dom="maxcut", dram=False):
    ncu    = find_ncu()
    script = os.path.abspath(__file__)
    python = find_python_with_torch()
    os.makedirs(OUT_DIR, exist_ok=True)

    check_clocks_locked()
    # attempt DRAM counters (VERIFICATION_MEMO F3) only on request: the extra
    # sections need more profiler memory, which is scarce on the 7.6 GB Jetson
    extra_sections = (["--section", "MemoryWorkloadAnalysis",
                       "--section", "SpeedOfLight"] if dram else [])
    print(f"Python: {python}")
    print(f"NCU:    {ncu}")
    print(f"Sizes:  {sizes}")
    print(f"Agents: {agents_list}")
    print(f"Dtype:  {dtype_str}")
    print()

    for size in sizes:
        for agents in agents_list:
            tag    = f"sb_profile_{size}_a{agents}_{dtype_str}" + ("_qubo" if dom == "qubo" else "")
            outpath = os.path.join(OUT_DIR, tag)
            print(f"=== profiling N={size}  agents={agents} ===")

            cmd = (["sudo"] if sudo else []) + [
                ncu,
                "--profile-from-start", "off",
                "--target-processes", "all",
                # ncu defaults to locking clocks at BASE frequency, which would
                # override the jetson_clocks max lock and disagree with the
                # locked-clock benchmarks; leave clocks alone.
                "--clock-control", "none",
                *extra_sections,
                "-f",
                "-o", outpath,
                python, script,
                "--_target", str(size), str(agents), dtype_str, device, dom,
            ]

            try:
                r = subprocess.run(cmd, timeout=1800)
            except subprocess.TimeoutExpired:
                print(f"  TIMEOUT for {tag}")
                continue

            if r.returncode == 0:
                print(f"  saved -> {outpath}.ncu-rep")
            else:
                print(f"  FAILED (exit {r.returncode})")

    print("\nAll done.")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="NCU profiling of SB with real MAXCUT graphs."
    )
    ap.add_argument("--sizes",   default="1000,3000",
                    help="Comma-separated node sizes (default: 1000,3000)")
    ap.add_argument("--agents",  default="1,50",
                    help="Comma-separated agent counts (default: 1,50)")
    ap.add_argument("--dtype",   default="fp16",
                    choices=["fp16", "fp32", "fp64", "int8"],
                    help="Data type (default: fp16)")
    ap.add_argument("--device",  default="cuda",
                    help="Device: cuda or cpu (default: cuda)")
    ap.add_argument("--no-sudo", action="store_true",
                    help="Do not prepend sudo to ncu (use if already root)")
    # Hidden flag used when this script is spawned by ncu
    ap.add_argument("--dom", default="maxcut", choices=["maxcut", "qubo"],
                    help="Problem domain (default: maxcut)")
    ap.add_argument("--dram", action="store_true",
                    help="Also collect MemoryWorkloadAnalysis/SpeedOfLight sections (needs free memory)")
    ap.add_argument("--_target", nargs=5,
                    metavar=("SIZE", "AGENTS", "DTYPE", "DEVICE", "DOM"),
                    help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._target:
        size, agents, dtype_str, device, dom = args._target
        run_target(int(size), int(agents), dtype_str, device, dom)
    else:
        sizes       = [int(x) for x in args.sizes.split(",")]
        agents_list = [int(x) for x in args.agents.split(",")]
        run_driver(sizes, agents_list, args.dtype, args.device, sudo=not args.no_sudo,
                   dom=args.dom, dram=args.dram)


if __name__ == "__main__":
    main()
