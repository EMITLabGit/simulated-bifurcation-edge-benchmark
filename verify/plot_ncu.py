#!/usr/bin/env python3
"""Plot NCU summary: kernel type, memory utilization, and duration vs graph size."""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CSV  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ncu_summary.csv")

rows = []
with open(CSV) as f:
    for r in csv.DictReader(f):
        rows.append({
            "N":         int(r["graph_N"]),
            "type":      r["matmul_type"],        # GEMV or GEMM
            "mem_pct":   float(r["mm_mem_pct"]),
            "l2_pct":    float(r["mm_l2_pct"]),
            "l1_pct":    float(r["mm_l1_pct"]),
            "sm_pct":    float(r["mm_sm_pct"]),
            "occ_pct":   float(r["mm_occ_pct"]),
            "dur_us":    float(r["mm_dur_us"]),
        })

Ns       = [r["N"]       for r in rows]
types    = [r["type"]    for r in rows]
mem_pct  = [r["mem_pct"] for r in rows]
l2_pct   = [r["l2_pct"]  for r in rows]
sm_pct   = [r["sm_pct"]  for r in rows]
occ_pct  = [r["occ_pct"] for r in rows]
dur_us   = [r["dur_us"]  for r in rows]

colors   = ["#1f77b4" if t == "GEMM" else "#d62728" for t in types]

fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)

# ── panel 1: DRAM & L2 throughput % ────────────────────────────────────────
ax = axes[0]
ax.bar(Ns, mem_pct, width=180, color=colors, alpha=0.85, label="DRAM %")
ax.plot(Ns, l2_pct, "s--", color="orange", linewidth=1.5, markersize=5, label="L2 %")
ax.set_ylabel("Throughput (% of peak)")
ax.set_title("NCU: DRAM & L2 throughput — bars=DRAM, line=L2\n"
             "blue=GEMM kernel, red=GEMV kernel")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# ── panel 2: SM utilization & occupancy ─────────────────────────────────────
ax = axes[1]
ax.bar(Ns, sm_pct, width=180, color=colors, alpha=0.85, label="SM util %")
ax.plot(Ns, occ_pct, "^--", color="green", linewidth=1.5, markersize=5, label="Occupancy %")
ax.set_ylabel("Utilization (% of peak)")
ax.set_title("SM utilization & warp occupancy")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# ── panel 3: matmul kernel duration ─────────────────────────────────────────
ax = axes[2]
ax.bar(Ns, dur_us, width=180, color=colors, alpha=0.85)
ax.set_ylabel("Duration (µs)")
ax.set_xlabel("Graph size N (nodes)")
ax.set_title("Matmul kernel duration per step")
ax.grid(True, alpha=0.3)

gemm_patch = mpatches.Patch(color="#1f77b4", label="GEMM")
gemv_patch = mpatches.Patch(color="#d62728", label="GEMV")
ax.legend(handles=[gemm_patch, gemv_patch], fontsize=8)

fig.tight_layout()
out = os.path.join(BASE, "ncu_summary.png")
fig.savefig(out, dpi=130)
print(f"Wrote {out}")
