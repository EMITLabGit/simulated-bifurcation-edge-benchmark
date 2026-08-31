#!/usr/bin/env python3
"""Plot ms_per_step vs agents (log x) per graph size from batch_scaling.csv,
marking the knee (first point where ms/step exceeds 1.3x the small-batch plateau).
Usage:  python plot_batch_scaling.py batch_scaling.csv [out.png]"""
import csv, sys, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "batch_scaling.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "batch_scaling.png"

by = collections.defaultdict(list)
with open(src) as f:
    for r in csv.DictReader(f):
        if r["ms_per_step"] in ("", "None"):
            continue
        by[int(r["nodes"])].append((int(r["agents"]), float(r["ms_per_step"])))

fig, ax = plt.subplots(figsize=(8, 5))
for n, pts in sorted(by.items()):
    pts.sort()
    xs = [a for a, _ in pts]; ys = [m for _, m in pts]
    plateau = sum(ys[:4]) / min(4, len(ys))
    knee = next((a for a, m in pts if m > 1.3 * plateau), None)
    line, = ax.plot(xs, ys, "o-", label=f"{n} nodes (free≈{('%d'%knee) if knee else '>'+str(xs[-1])})")
    if knee:
        ax.axvline(knee, color=line.get_color(), ls="--", alpha=0.4)
ax.set_xscale("log", base=2)
ax.set_xlabel("agents (batch)"); ax.set_ylabel("ms / integration step")
ax.set_title("SB batch scaling: per-step time vs agents")
ax.grid(True, which="both", alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(out, dpi=130)
print("wrote", out)
