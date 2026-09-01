#!/usr/bin/env python3
"""Redraw Figure (batch_scaling.png) from batch_scaling_v4.csv: per-step time
vs. batch size for N=100 and N=1000, FP16, with the bisection-refined B*
(free = <=1.15x own a=1 floor) marked as a dashed vertical line.
Supersedes verify/plot_batch_scaling.py (stale June data, coarse 1.3x-of-plateau
knee heuristic) per JETSON_TODO_SEC7.md.
Usage: python3 plot_batch_scaling_v4.py
"""
import csv, os, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV  = os.path.join(HERE, "batch_scaling_v4.csv")
OUT  = os.path.join(HERE, "..", "..", "Paper_Images", "Draft3", "batch_scaling.png")

SIZES = (100, 1000)
COLOR = "#08519c"  # FP16, per paper convention

by_n = collections.defaultdict(dict)   # n -> {agents: ms_per_iter}
bstar = {}                             # n -> B*
for r in csv.DictReader(open(CSV)):
    if r["dtype"] != "fp16":
        continue
    n = int(r["N"])
    if n not in SIZES:
        continue
    a = int(r["agents"])
    by_n[n][a] = float(r["ms_per_iter"])
    if r["phase"] == "max_free_batch":
        bstar[n] = a

fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=False)
for ax, n in zip(axes, SIZES):
    pts = sorted(by_n[n].items())
    xs = [a for a, _ in pts]
    ys = [m for _, m in pts]
    ax.plot(xs, ys, "o-", color=COLOR, markersize=4, linewidth=1.3, label="FP16")
    ax.axvline(bstar[n], color=COLOR, ls="--", alpha=0.5)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("agents (batch size)")
    ax.set_title(f"{n} nodes  (B*={bstar[n]})")
    ax.grid(True, which="both", alpha=0.3)
axes[0].set_ylabel("ms / integration step")
fig.suptitle("SB batch scaling: per-step time vs. agents (FP16, locked clocks)")
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=150)
print("wrote", OUT)
