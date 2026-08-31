#!/usr/bin/env python3
"""Plot max_batch_per_size.csv — max free batch and floor latency by dtype."""
import csv, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "max_batch_per_size.csv")

rows = []
with open(CSV) as f:
    for r in csv.DictReader(f):
        rows.append({
            "dtype": r["dtype"],
            "N": int(r["graph_N"]),
            "max_batch": int(r["max_free_batch"]),
            "floor_us": float(r["floor_ms_per_step"]) * 1e3,
        })

dtypes = list(dict.fromkeys(r["dtype"] for r in rows))
colors = {"fp16": "#1f77b4", "fp32": "#d62728"}

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

for dt in dtypes:
    pts = [r for r in rows if r["dtype"] == dt]
    xs = [r["N"] for r in pts]
    ys_batch = [r["max_batch"] for r in pts]
    ys_floor = [r["floor_us"] for r in pts]
    col = colors.get(dt, None)
    ax1.plot(xs, ys_batch, "o-", color=col, label=dt, linewidth=1.8, markersize=5)
    ax2.plot(xs, ys_floor, "s--", color=col, label=dt, linewidth=1.5, markersize=5)

ax1.set_yscale("symlog", base=2)
ax1.set_ylabel("max free batch (agents)")
ax1.set_title("Max parallel agents vs graph size by dtype\n"
              "(global floor baseline, a≥1 incl. GEMV, threshold=1.2x, steps=1000, repeats=5)")
ax1.grid(True, which="both", alpha=0.3)
ax1.legend()
ax1.yaxis.set_major_formatter(ticker.ScalarFormatter())

ax2.set_xlabel("graph size N (nodes)")
ax2.set_ylabel("floor latency (µs/step)")
ax2.set_title("Per-step floor latency (a≥1 median of flat region, incl. GEMV at a=1)")
ax2.grid(True, alpha=0.3)
ax2.legend()

fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "max_batch_per_size.png")
fig.savefig(out, dpi=130)
print(f"Wrote {out}")
