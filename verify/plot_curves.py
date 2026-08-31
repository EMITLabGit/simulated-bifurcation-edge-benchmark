#!/usr/bin/env python3
"""Plot raw sweep curves from curves.csv — ms_per_step vs agents per (dtype, N)."""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CSV  = os.path.join(BASE, "curves.csv")
SUMM = os.path.join(BASE, "max_batch_per_size.csv")

# ── load raw curves ──────────────────────────────────────────────────────────
data = {}   # (dtype, N) -> list of (agents, ms)
with open(CSV) as f:
    for r in csv.DictReader(f):
        key = (r["dtype"], int(r["graph_N"]))
        data.setdefault(key, []).append((int(r["agents"]), float(r["ms_per_step"])))

# ── load summary for knee + floor ────────────────────────────────────────────
summary = {}  # (dtype, N) -> {max_batch, floor_ms}
with open(SUMM) as f:
    for r in csv.DictReader(f):
        summary[(r["dtype"], int(r["graph_N"]))] = {
            "max_batch": int(r["max_free_batch"]),
            "floor_ms":  float(r["floor_ms_per_step"]),
        }

dtypes = ["fp16", "fp32"]
sizes  = sorted(set(N for (_, N) in data))
colors = {"fp16": "#1f77b4", "fp32": "#d62728"}

ncols = 5
nrows = len(sizes) // ncols + (1 if len(sizes) % ncols else 0)
fig, axes = plt.subplots(nrows * 2, ncols, figsize=(ncols * 4, nrows * 2 * 3.2),
                         squeeze=False)

for row_block, dt in enumerate(dtypes):
    for col, N in enumerate(sizes):
        ax_row = row_block * nrows + col // ncols
        ax_col = col % ncols
        ax = axes[ax_row][ax_col]

        pts = data.get((dt, N), [])
        if not pts:
            ax.set_visible(False)
            continue

        agents = [p[0] for p in pts]
        ms     = [p[1] for p in pts]
        col_c  = colors[dt]

        ax.plot(agents, ms, "o-", color=col_c, markersize=3, linewidth=1.2)

        # a=1 marker
        ax.axvline(1, color="gray", ls=":", lw=0.8, alpha=0.6)
        ms_a1 = ms[0] if agents[0] == 1 else None
        if ms_a1:
            ax.scatter([1], [ms_a1], color="black", zorder=5, s=30, label=f"a=1 {ms_a1*1e3:.0f}µs")

        # floor line (a>=2 median)
        s = summary.get((dt, N))
        if s:
            floor = s["floor_ms"]
            knee  = s["max_batch"]
            ax.axhline(floor, color=col_c, ls="--", lw=0.9, alpha=0.7, label=f"floor {floor*1e3:.0f}µs")
            ax.axhline(floor * 1.2, color="orange", ls="--", lw=0.9, alpha=0.7, label=f"×1.2 thr")
            if knee > 0:
                ax.axvline(knee, color="green", ls="-.", lw=0.9, alpha=0.8, label=f"knee={knee}")

        ax.set_xscale("log")
        ax.set_title(f"{dt}  N={N}", fontsize=8)
        ax.set_xlabel("agents", fontsize=7)
        ax.set_ylabel("ms/step", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=5.5, loc="upper left")
        ax.grid(True, which="both", alpha=0.2)

# hide unused subplots
for row_block in range(2):
    for col in range(len(sizes) % ncols or ncols, ncols):
        axes[row_block * nrows + nrows - 1][col].set_visible(False)

fig.suptitle("Per-step latency vs batch size by graph size\n"
             "dashed=floor, orange=×1.2 threshold, green=knee",
             fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.97])
out = os.path.join(BASE, "curves.png")
fig.savefig(out, dpi=110)
print(f"Wrote {out}")
