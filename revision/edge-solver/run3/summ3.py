"""Per-condition means for run 3 CSVs. Usage: python3 summ3.py RUN3_DIR"""
import csv, sys, collections, statistics as st, os
D = sys.argv[1]
def grp(f, keys, vals, best=None):
    p = f"{D}/{f}"
    if not os.path.exists(p): print("missing", f); return
    R = list(csv.DictReader(open(p))); g = collections.defaultdict(list)
    for r in R: g[tuple(r[k] for k in keys)].append(r)
    print(f"== {f}: " + ",".join(keys + vals))
    for k, rs in g.items():
        out = []
        for v in vals:
            xs = [float(r[v]) for r in rs if r[v] not in ("", "nan")]
            out.append(f"{st.mean(xs):.4f}" if xs else "")
        print(",".join(k) + "," + ",".join(out))
for f in ("idle_power.csv",):
    if os.path.exists(f"{D}/{f}"): print(open(f"{D}/{f}").read())
grp("sb_latency.csv", ["cfg", "N"], ["time_ms_min", "time_ms_med", "eta_mean", "eta_best", "oc3d"])
grp("tabu1.csv", ["N", "frac"], ["time_ms_min", "time_ms_med", "eta"])
grp("tabu6.csv", ["N", "frac"], ["ms_per_solve", "VDD_IN_W", "mJ_per_solve"])
# gputabu: best (min ms_per_solve) row per (N, frac), plus B=1 latency
p = f"{D}/gputabu.csv"
if os.path.exists(p):
    R = list(csv.DictReader(open(p))); g = collections.defaultdict(list)
    for r in R: g[(r["N"], r["frac"])].append(r)
    print("== gputabu best per (N,frac): N,frac,B,threads,ms_per_solve,eta_mean,VDD_IN_W,mJ_per_solve | B=1 best ms")
    for k, rs in g.items():
        b = min(rs, key=lambda r: float(r["ms_per_solve"])); one = [float(r["kernel_ms_min"]) for r in rs if r["B"] == "1"]
        print(",".join(k), b["B"], b["threads"], b["ms_per_solve"], b["eta_mean"], b["VDD_IN_W"], b["mJ_per_solve"], "|", min(one) if one else "", sep=",")
grp("sbbatch.csv", ["N", "P"], ["ms_per_solve", "eta_mean", "VDD_IN_W", "mJ_per_solve"])
