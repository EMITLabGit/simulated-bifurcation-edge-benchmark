"""Verify accuracy vs ground truth and build the time-to-convergence comparison.
Floats verify against course_grain_ground_truths.csv; int8 against
int8_course_grain_ground_truths.csv (its own reference), with std-GT shown too.
Writes a repo-style before/after plot and prints tables."""
import csv, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BEFORE, AFTER, GTDIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
COL = {"fp16": "#08519c", "fp32": "#e6550d", "fp64": "#31a354", "int8": "#756bb1"}
MRK = {"fp16": "o", "fp32": "s", "fp64": "^", "int8": "D"}
SIZES = [100, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500]


def load_gt(path):
    gt = {}
    for r in csv.DictReader(open(path)):
        try:
            gt[r["Name"] + ".txt"] = float(r["MAXCUT"])
        except (ValueError, KeyError):
            pass
    return gt

gt_std = load_gt(f"{GTDIR}/course_grain_ground_truths.csv")
gt_int8 = load_gt(f"{GTDIR}/int8_course_grain_ground_truths.csv")


def load(path):
    rows = []
    for r in csv.DictReader(open(path)):
        rows.append((r["dtype"], int(r["N"]), r["file"], int(r["steps"]),
                     float(r["cut"]), float(r["time_s"])))
    return rows

before, after = load(BEFORE), load(AFTER)

# ---- verification on the AFTER (fixed-code) run ----
print("== Verification (after/fixed code): accuracy vs ground truth, agents=1, converged iters ==")
print(f"{'dtype':>5} {'ref':>8} {'mean%':>7} {'min%':>7} {'>=98%':>7} {'n':>4}")
fail_list = []
for dt in ["fp16", "fp32", "fp64", "int8"]:
    for refname, gt in ([("std", gt_std)] if dt != "int8" else [("int8", gt_int8), ("std", gt_std)]):
        accs = []
        for d, n, f, s, cut, t in after:
            if d != dt or f not in gt:
                continue
            a = 100.0 * cut / gt[f]
            accs.append(a)
            if a < 98.0 and refname != "std" or (dt != "int8" and refname == "std" and a < 98.0):
                fail_list.append((dt, f, a))
        if accs:
            ok = sum(1 for a in accs if a >= 98.0)
            print(f"{dt:>5} {refname:>8} {sum(accs)/len(accs):7.2f} {min(accs):7.2f} "
                  f"{ok:>4}/{len(accs):<3} ")
if fail_list:
    print("below 98%:", [(d, f, round(a, 2)) for d, f, a in fail_list[:12]])

# solution quality consistency before vs after (random init, so compare means)
print("\n== Mean accuracy vs own reference, before vs after (should match) ==")
for dt in ["fp16", "fp32", "fp64", "int8"]:
    gt = gt_int8 if dt == "int8" else gt_std
    m = {}
    for label, rows in [("before", before), ("after", after)]:
        accs = [100.0 * cut / gt[f] for d, n, f, s, cut, t in rows if d == dt and f in gt]
        m[label] = sum(accs) / len(accs) if accs else float("nan")
    print(f"  {dt}: before={m['before']:.2f}%  after={m['after']:.2f}%")

# ---- time-to-convergence comparison ----
def agg(rows):
    d = {}
    for dt, n, f, s, cut, t in rows:
        d.setdefault((dt, n), []).append(t * 1000.0)
    return {k: sum(v) / len(v) for k, v in d.items()}

ab, aa = agg(before), agg(after)
print("\n== Time to convergence (ms, mean over 10 graphs/size, GPU MaxCut agents=1) ==")
print(f"{'N':>6} " + "  ".join(f"{dt}:before  {dt}:after" for dt in ["fp32", "int8"]))
for n in SIZES:
    cells = []
    for dt in ["fp32", "int8"]:
        cells.append(f"{ab.get((dt, n), float('nan')):11.2f} {aa.get((dt, n), float('nan')):9.2f}")
    print(f"{n:>6} " + "  ".join(cells))

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True)
for ax, data, title in [(axes[0], ab, "Before (per-step host syncs)"),
                        (axes[1], aa, "After (sync-free integrator)")]:
    for dt in ["fp16", "fp32", "fp64", "int8"]:
        xs = [n for n in SIZES if (dt, n) in data]
        ys = [data[(dt, n)] for n in xs]
        ax.plot(xs, ys, color=COL[dt], marker=MRK[dt], ms=5, lw=2.0, label=dt.upper())
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Number of Nodes", fontsize=12)
    ax.grid(alpha=0.3, ls="--")
axes[0].set_ylabel("Compute Time to Convergence (ms)", fontsize=12)
axes[0].legend(fontsize=10)
axes[0].set_ylim(bottom=0)
fig.suptitle("Time to Convergence — GPU, MaxCut (agents=1, converged iteration counts, dt=0.4 α=0.3 β=1.0)",
             fontsize=13)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("\nwrote", OUT)
