#!/usr/bin/env python3
"""Summarize ncu --csv outputs from ncu_sweep.sh into one table.
Pulls per-step DRAM bytes (the L2-residency signal), DRAM/L2/SM throughput,
and duration for the matmul kernel, keyed by (dtype, nodes, agents) from the
filename sb_<dtype>_n<N>_a<A>.csv.
Usage: python3 ncu_csv_summary.py ncu_out/*.csv [-o ncu_mechanism.csv]"""
import csv, glob, os, re, sys, statistics

WANT = {
    "gpu__time_duration.sum": "dur",
    "dram__bytes.sum": "dram_bytes",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_pct",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed": "l2_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "occ_pct",
}
TAG = re.compile(r"sb_(?P<dt>fp16|fp32|fp64)_n(?P<n>\d+)_a(?P<a>\d+)\.csv$")


def num(s):
    try:
        return float(str(s).replace(",", ""))
    except Exception:
        return None


def parse(path):
    """ncu --csv: header row then one row per (kernel, metric) or wide per kernel.
    ncu emits long format: columns include 'Metric Name' and 'Metric Value'."""
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return {}
    cols = rows[0].keys()
    acc = {v: [] for v in WANT.values()}
    if "Metric Name" in cols and "Metric Value" in cols:
        for r in rows:
            key = WANT.get(r["Metric Name"].strip())
            if key:
                v = num(r["Metric Value"])
                if v is not None:
                    acc[key].append(v)
    else:  # wide format: metric names are columns
        for r in rows:
            for mname, key in WANT.items():
                if mname in r:
                    v = num(r[mname])
                    if v is not None:
                        acc[key].append(v)
    return {k: (statistics.mean(vs) if vs else None) for k, vs in acc.items()}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    out = None
    if "-o" in sys.argv:
        out = sys.argv[sys.argv.index("-o") + 1]
    files = []
    for a in args:
        files += glob.glob(a)
    recs = []
    for path in sorted(files):
        m = TAG.search(os.path.basename(path))
        if not m:
            continue
        d = parse(path)
        db = d.get("dram_bytes")
        recs.append(dict(dtype=m["dt"], nodes=int(m["n"]), agents=int(m["a"]),
                         dram_MB=(round(db / 1e6, 3) if db else None),
                         dram_pct=_r(d.get("dram_pct")), l2_pct=_r(d.get("l2_pct")),
                         sm_pct=_r(d.get("sm_pct")), occ_pct=_r(d.get("occ_pct")),
                         dur_us=_r((d.get("dur") or 0) / 1e3) if d.get("dur") else None))
    recs.sort(key=lambda r: (r["dtype"], r["nodes"], r["agents"]))
    hdr = f'{"dtype":>5} {"nodes":>6} {"agents":>6} {"dram_MB":>8} {"dram%":>6} {"L2%":>6} {"SM%":>6} {"occ%":>6} {"dur_us":>8}'
    print(hdr); print("-" * len(hdr))
    for r in recs:
        print(f'{r["dtype"]:>5} {r["nodes"]:>6} {r["agents"]:>6} '
              f'{_f(r["dram_MB"]):>8} {_f(r["dram_pct"]):>6} {_f(r["l2_pct"]):>6} '
              f'{_f(r["sm_pct"]):>6} {_f(r["occ_pct"]):>6} {_f(r["dur_us"]):>8}')
    if out and recs:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
            w.writeheader(); w.writerows(recs)
        print(f"\nWrote {out}")
    print("\nRead: within a dtype, compare dram_MB at agents=1 vs 256.")
    print("Flat & small across sizes => J served from L2. Jumps with nodes => J spilled to DRAM.")


def _r(x):
    return None if x is None else round(x, 2)


def _f(x):
    return "-" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))


if __name__ == "__main__":
    main()
