"""CPU time-to-convergence decomposition: measured total vs iteration component
(iters x clean per-iter) vs setup component (1-step probe)."""
import csv, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ITERS = {100: 82, 500: 22, 1000: 16, 1500: 12, 2000: 10, 2500: 8, 3000: 7, 3500: 6, 4000: 5, 4500: 5}
SIZES = sorted(ITERS)
COL = {"fp16": "#08519c", "fp32": "#e6550d", "fp64": "#31a354", "int8": "#756bb1"}

rows = list(csv.DictReader(open("~/.claude/jobs/0d982618/tmp/cpu_conv_v2.csv")))
probes = {(r["dtype"], int(r["N"])): float(r["time_s"]) * 1000 for r in rows if r["file"] == "__setup_probe__"}
meas = {}
for r in rows:
    if r["file"] != "__setup_probe__":
        meas.setdefault((r["dtype"], int(r["N"])), []).append(float(r["time_s"]) * 1000)
meas = {k: st.mean(v) for k, v in meas.items()}
piter = {}
for r in csv.DictReader(open("benchmark_results/sync_fix/cpu_interleaved.csv")):
    piter[(r["dtype"], int(r["N"]))] = float(r["maxcut_ms"])

fig, axes = plt.subplots(2, 2, figsize=(12.5, 9), sharex=True)
for ax, dt in zip(axes.flat, ["fp16", "fp32", "fp64", "int8"]):
    total = [meas[(dt, n)] for n in SIZES]
    iters_part = [ITERS[n] * piter[(dt, n)] for n in SIZES]
    setup = [max(probes[(dt, n)] - piter[(dt, n)], 0) for n in SIZES]
    ax.plot(SIZES, total, color=COL[dt], marker="o", ms=5, lw=2.2, label="measured total")
    ax.plot(SIZES, iters_part, color=COL[dt], marker="s", ms=4, lw=1.6, ls="--",
            label="iterations (iters x per-iter)")
    ax.plot(SIZES, setup, color="#888888", marker="^", ms=4, lw=1.6, ls=":",
            label="setup (1-step probe)")
    ax.set_title(dt.upper(), fontsize=13)
    ax.grid(alpha=0.3, ls="--")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8.5)
for ax in axes[1]:
    ax.set_xlabel("Number of Nodes", fontsize=12)
for ax in axes[:, 0]:
    ax.set_ylabel("Time to Convergence (ms)", fontsize=12)
fig.suptitle("CPU Time-to-Convergence Decomposition — 1.73 GHz, MaxCut, agents=1 (v2, OC-clean)",
             fontsize=13.5)
fig.tight_layout()
fig.savefig("~/.claude/jobs/0d982618/tmp/cpu_conv_decomposition.png", dpi=150)
print("wrote plot")
