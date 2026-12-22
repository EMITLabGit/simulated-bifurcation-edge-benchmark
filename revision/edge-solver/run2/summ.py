"""Per-condition means for cpu1/cpu6/hybrid CSVs. Usage: python3 summ.py RESULTS_DIR"""
import csv, sys, collections, statistics as st, os
D = sys.argv[1]
def grp(f, keys, vals):
    if not os.path.exists(f"{D}/{f}"): return
    R = list(csv.DictReader(open(f"{D}/{f}"))); g = collections.defaultdict(list)
    for r in R: g[tuple(r[k] for k in keys)].append(r)
    print(f"== {f} means: " + ",".join(keys + vals))
    for k, rs in g.items():
        print(",".join(k) + "," + ",".join(f"{st.mean(float(r[v]) for r in rs if r[v] != ''):.4f}" if any(r[v] != '' for r in rs) else "" for v in vals))
grp("cpu1.csv", ["impl", "N", "frac"], ["time_ms_min", "eta"])
grp("cpu6.csv", ["N", "frac"], ["ms_per_solve"])
grp("hybrid.csv", ["N", "K0", "frac"], ["sb_ms", "tabu_ms", "total_ms", "eta"])
