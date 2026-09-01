"""Final locked-clock figures: honest per-iteration curve and time-to-convergence
with MIMO latency budget context. GPU pinned at 1.02 GHz (jetson_clocks),
synced internal timer."""
import csv, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PERITER, CONV, OUT1, OUT2 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
COL = {"fp16": "#08519c", "fp32": "#e6550d", "fp64": "#31a354", "int8": "#756bb1"}
MRK = {"fp16": "o", "fp32": "s", "fp64": "^", "int8": "D"}
SIZES = [100, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500]

per = {}
for r in csv.DictReader(open(PERITER)):
    per[(r["dtype"], int(r["N"]))] = float(r["ms_per_iter"])

conv = {}
for r in csv.DictReader(open(CONV)):
    conv.setdefault((r["dtype"], int(r["N"])), []).append(float(r["time_s"]) * 1000)
conv = {k: sum(v) / len(v) for k, v in conv.items()}

fig, ax = plt.subplots(figsize=(7.5, 5))
for dt in ["fp16", "fp32", "fp64", "int8"]:
    xs = [n for n in SIZES if (dt, n) in per]
    ax.plot(xs, [per[(dt, n)] for n in xs], color=COL[dt], marker=MRK[dt], ms=5, lw=2.0, label=dt.upper())
ax.set_xlabel("Number of Nodes", fontsize=12)
ax.set_ylabel("Per-Iteration Compute Time (ms)", fontsize=12)
ax.set_title("Per-Iteration Time — GPU locked at 1.02 GHz, MaxCut, agents=1", fontsize=13)
ax.grid(alpha=0.3, ls="--")
ax.set_ylim(bottom=0)
ax.legend(fontsize=10)
fig.tight_layout()
fig.savefig(OUT1, dpi=150)

fig, ax = plt.subplots(figsize=(7.5, 5))
for dt in ["fp16", "fp32", "fp64", "int8"]:
    xs = [n for n in SIZES if (dt, n) in conv]
    ax.plot(xs, [conv[(dt, n)] for n in xs], color=COL[dt], marker=MRK[dt], ms=5, lw=2.0, label=dt.upper())
ax.axhline(0.5, color="#666666", lw=1.5, ls=":")
ax.text(4450, 0.62, "5G NR slot budget (0.5 ms)", ha="right", fontsize=9, color="#444444")
ax.set_yscale("log")
ax.set_xlabel("Number of Nodes", fontsize=12)
ax.set_ylabel("Compute Time to Convergence (ms, log)", fontsize=12)
ax.set_title("Time to Convergence vs MIMO latency budget — GPU locked at 1.02 GHz", fontsize=12.5)
ax.grid(alpha=0.3, ls="--", which="both")
ax.legend(fontsize=10)
fig.tight_layout()
fig.savefig(OUT2, dpi=150)
print("wrote", OUT1, OUT2)

print("\nTime to convergence (ms, locked clock):")
print(f"{'N':>6}" + "".join(f"{dt:>8}" for dt in ["fp16", "fp32", "fp64", "int8"]))
for n in SIZES:
    print(f"{n:>6}" + "".join(f"{conv.get((dt, n), float('nan')):8.2f}" for dt in ["fp16", "fp32", "fp64", "int8"]))
