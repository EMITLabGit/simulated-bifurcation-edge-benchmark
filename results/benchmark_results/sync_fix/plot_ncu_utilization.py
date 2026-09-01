#!/usr/bin/env python3
"""Utilization figure for the FP16 vs. FP32 kernel comparison (Table 2):
SM throughput of the recurring per-step GEMM at N=1000/4000, agents=1/50.
Source data: sb_profile/*_locked2.txt, summarized in
benchmark_results/sync_fix/README.md ("Locked NCU profiles v2", 2026-07-17,
oc3=0 throughout, one-off init kernels median-filtered out). Hardcoded here
since the README table is already the verified, authoritative reduction of
the raw ncu-rep dumps.
Usage: python3 plot_ncu_utilization.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "..", "..", "Paper_Images", "Draft3", "ncu_utilization.png")

# (N, agents) -> (dur_us, mem_pct, sm_pct)
DATA = {
    "fp16": {(1000, 1): (36.7, 65, 24), (1000, 50): (58.9, 73, 17),
             (4000, 1): (351.7, 86, 37), (4000, 50): (550.7, 76, 24)},
    "fp32": {(1000, 1): (68.3, 67, 13), (1000, 50): (161.4, 76, 61),
             (4000, 1): (700.2, 84, 21), (4000, 50): (1711.7, 68, 72)},
}
COLOR = {"fp16": "#08519c", "fp32": "#e6550d"}
CONFIGS = [(1000, 1), (1000, 50), (4000, 1), (4000, 50)]
labels = [f"N={n}\na={a}" for n, a in CONFIGS]

fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
x = np.arange(len(CONFIGS))
width = 0.35

for ax, metric, idx, title in (
    (axes[0], "sm", 2, "SM (Compute) Throughput"),
    (axes[1], "mem", 1, "Memory Throughput"),
):
    for i, dt in enumerate(("fp16", "fp32")):
        vals = [DATA[dt][c][idx] for c in CONFIGS]
        ax.bar(x + (i - 0.5) * width, vals, width, color=COLOR[dt], label=dt.upper())
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("% of peak")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)

axes[0].legend(fontsize=9)
fig.suptitle("Per-step GEMM kernel utilization: FP16 vs. FP32 (locked clocks)")
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=150)
print("wrote", OUT)
