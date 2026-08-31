#!/usr/bin/env python3
"""
sb_batch_scaling.py -- measure how the SB integrator's per-step time scales with
the *batch* (number of agents) at a FIXED graph size. This is the variable the
"how many parallel runs fit for free" claim is actually about.

Method (corrected): we construct the real `SymplecticIntegrator` and time ONLY
its `integration_step()` hot loop with CUDA events (GPU-side timing), after a
warm-up. No model build, no host overhead, no fragile overhead-subtraction --
so the per-step time is the true kernel cost.

The integrator is built exactly as the production optimizer builds it
(`__init_symplectic_integrator`): identity activation (ballistic), heat off,
constants from the SB Environment defaults (time_step=0.1, pressure_slope=0.01,
heat_coefficient=0.06), noise at integrator defaults.

Read the result: within a graph size, the largest `agents` where `ms_per_step`
is still on its small-batch plateau is the max batch that runs "for free". Where
ms_per_step starts climbing is the knee. throughput = agents / ms_per_step rises
linearly in the free region, then flattens past the knee.

Usage:
  python sb_batch_scaling.py --nodes 100,1000 \
      --agents 1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384 \
      --steps 1000 --warmup 50 --dtype fp16 --out batch_scaling.csv
"""
import argparse, csv, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.simulated_bifurcation.optimizer.symplectic_integrator import SymplecticIntegrator

DT = {"fp16": torch.float16, "fp32": torch.float32, "fp64": torch.float64}

# SB Environment defaults (see optimizer/environment.py reset()):
TIME_STEP, PRESSURE_SLOPE, HEAT_COEFF = 0.1, 0.01, 0.06


def make_J(n, device, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    a = (torch.rand((n, n), generator=g) < 0.5).float()
    a = torch.triu(a, 1)
    a = a + a.t()                      # symmetric, zero diagonal
    return a.to(device)


def build_integrator(J, agents, dtype, device):
    # Same positional args the production optimizer passes.
    return SymplecticIntegrator(
        agents, TIME_STEP, PRESSURE_SLOPE, HEAT_COEFF,
        torch.nn.Identity(), False, J, dtype, device,
    )


def time_steps(integ, steps, device):
    if device == "cuda":
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(steps):
            integ.integration_step()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / steps          # ms per step
    else:
        t0 = time.perf_counter()
        for _ in range(steps):
            integ.integration_step()
        return (time.perf_counter() - t0) * 1e3 / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", default="100,1000")
    ap.add_argument("--agents", default="1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--dtype", default="fp16", choices=list(DT))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="batch_scaling.csv")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; falling back to cpu", file=sys.stderr)
        args.device = "cpu"
    dev = args.device
    dtype = DT[args.dtype]
    if dev == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    nodes_list = [int(x) for x in args.nodes.split(",")]
    agents_list = [int(x) for x in args.agents.split(",")]
    rows = []

    for n in nodes_list:
        J = make_J(n, dev)
        plateau = None
        for a in agents_list:
            try:
                integ = build_integrator(J, a, dtype, dev)
                # warm-up (also pays one-time cuBLAS autotune cost)
                time_steps(integ, args.warmup, dev)
                ms = min(time_steps(integ, args.steps, dev) for _ in range(args.repeats))
            except RuntimeError as ex:                # e.g. OOM at huge batch
                print(f"  nodes={n:>5} agents={a:>6}  FAILED: {str(ex)[:60]}")
                rows.append(dict(nodes=n, agents=a, ms_per_step=None,
                                 agents_per_s=None, vs_plateau=None))
                break
            thru = a / (ms / 1e3)                     # agents processed per second
            if plateau is None:
                plateau = ms
            ratio = ms / plateau                      # 1.0 == still free; >1 == slowing
            rows.append(dict(nodes=n, agents=a, ms_per_step=round(ms, 5),
                             agents_per_s=round(thru, 1), vs_plateau=round(ratio, 2)))
            print(f"  nodes={n:>5} agents={a:>6}  ms/step={ms:9.5f}  "
                  f"thru={thru:13.0f} ag/s  x_plateau={ratio:5.2f}")

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["nodes", "agents", "ms_per_step",
                                          "agents_per_s", "vs_plateau"])
        w.writeheader(); w.writerows(rows)
    print(f"\nWrote {args.out}")
    print("Knee = smallest `agents` where x_plateau rises clearly above 1.0.")
    print("That value (per graph size) is the measured 'free batch' ceiling.")


if __name__ == "__main__":
    main()
