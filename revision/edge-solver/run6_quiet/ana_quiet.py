"""Quiet-board vs desktop-running comparison. Usage: python3 ana_quiet.py QUIET_DIR RUN3_DIR RUN5C_DIR"""
import sys, os, csv, collections, statistics as st
Q, D3, D5 = sys.argv[1:4]
def rd(d, f): p = f"{d}/{f}"; return list(csv.DictReader(open(p))) if os.path.exists(p) else []
print("== GPU tabu (best B/threads per N, frac): ms per solve and mJ per solve, quiet vs run 3; eta must be identical")
print("N,frac,quiet_ms,run3_ms,ratio,quiet_mJ,run3_mJ,ratio,eta_quiet,eta_run3")
def best(rows):
    g = collections.defaultdict(list)
    for r in rows: g[(r["N"], r["frac"])].append(r)
    return {k: min(v, key=lambda r: float(r["ms_per_solve"])) for k, v in g.items()}
q, o = best(rd(Q, "gputabu.csv")), best(rd(D3, "gputabu.csv"))
for k in sorted(q, key=lambda k: (int(k[0]), float(k[1]))):
    if k not in o: continue
    a, b = q[k], o[k]
    print(*k, a["ms_per_solve"], b["ms_per_solve"], f"{float(a['ms_per_solve']) / float(b['ms_per_solve']):.3f}", a["mJ_per_solve"], b["mJ_per_solve"],
          f"{float(a['mJ_per_solve']) / float(b['mJ_per_solve']):.3f}", a["eta_mean"], b["eta_mean"], sep=",")
same = all(a["eta_mean"] == b["eta_mean"] for a in rd(Q, "gputabu.csv") for b in rd(D3, "gputabu.csv")
           if (a["N"], a["frac"], a["B"], a["threads"]) == (b["N"], b["frac"], b["B"], b["threads"]))
print("eta identical on every matching (N, frac, B, threads) row:", same)
print("\n== Fused SB, 1 solve (cc K=52, 1-bit, 512 threads): p50 ms quiet vs run 5c")
o5 = {r["N"]: r for r in rd(D5, "fused.csv") if r["mode"] == "1" and r["variant"] == "cc" and r["K"] == "52" and r["threads"] == "512"}
for r in rd(Q, "fused.csv"):
    b = o5.get(r["N"])
    print(r["N"], r["ms_p50"], b["ms_p50"] if b else "", f"{float(r['ms_p50']) / float(b['ms_p50']):.3f}" if b else "", r["eta_mean"], b["eta_mean"] if b else "", sep=",")
print("\n== Fused SB batched (1-bit): best P per N, ms and mJ per solve, quiet vs run 5c")
def bestf(rows):
    g = collections.defaultdict(list)
    for r in rows:
        if r["mode"] == "1": g[r["N"]].append(r)
    return {k: min(v, key=lambda r: float(r["ms_per_solve"])) for k, v in g.items()}
a5, b5 = bestf(rd(Q, "fbatch.csv")), bestf(rd(D5, "fbatch.csv"))
for n in sorted(a5, key=int):
    a, b = a5[n], b5.get(n)
    if b: print(n, f"P={a['P']}/{b['P']}", a["ms_per_solve"], b["ms_per_solve"], f"{float(a['ms_per_solve']) / float(b['ms_per_solve']):.3f}", a["mJ_per_solve"], b["mJ_per_solve"], sep=",")
