"""Summary of run 7 (60-node task). Usage: python3 ana_n60.py RUN7_DIR [RUN5_DIR]
For each method: every budget, then the cheapest budget that succeeds on >= 99.9% of solves (cut >= 0.93 x ground state).
CIM SB chip: 0.6 us, 10.8 mW, ~6.5 nJ per solve. Run 5 rows (if its n60.csv is given) are printed for the tabu control."""
import sys, csv, os, math
D = sys.argv[1]; R5 = sys.argv[2] if len(sys.argv) > 2 else None
idle = next(csv.DictReader(open(f"{D}/idle_power.csv")), {}) if os.path.exists(f"{D}/idle_power.csv") else {}
iw = float(idle.get("VDD_IN_W", "nan"))
print(f"idle VDD_IN {iw:.3f} W\n")
def rows(f): return list(csv.DictReader(open(f))) if os.path.exists(f) else []
best = []
for sec in ("tabu1", "sa1", "tabu6", "sa6", "gsa"):
    R = rows(f"{D}/{sec}.csv")
    if not R: continue
    print(f"== {sec}")
    print(f"{'budget':>10} {'param':>12} {'ns/solve':>9} {'succ':>7} {'ratio':>6} {'min':>6} {'W':>6} {'uJ':>7} {'dyn uJ':>7}")
    ok = []
    for r in R:
        ns = float(r["ns_per_solve"]); W = float(r["VDD_IN_W"]); uj = W * ns / 1e3; dyn = (W - iw) * ns / 1e3
        print(f"{r['budget']:>10} {r['param']:>12} {ns:9.1f} {float(r['succ_093']):7.4f} {float(r['ratio_mean']):6.3f} {float(r['ratio_min']):6.3f} {W:6.2f} {uj:7.3f} {dyn:7.3f}")
        if float(r["succ_093"]) >= 0.999: ok.append((ns, uj, dyn, r))
    if ok:
        t = min(ok, key=lambda x: x[0]); e = min(ok, key=lambda x: x[1] if not math.isnan(x[1]) else x[0])
        best.append((sec, t, e))
    print()
print("== cheapest budget with >= 99.9% success (chip: 0.6 us, 6.5 nJ)")
for sec, t, e in best:
    print(f"{sec:6} fastest: {t[3]['budget']} {t[3]['param']} {t[0]/1e3:.2f} us ({t[0]/600:.1f}x chip time) | lowest energy: {e[3]['budget']} {e[3]['param']} "
          f"{e[1]:.2f} uJ ({e[1]*1e3/6.5:.0f}x chip), above idle {e[2]:.2f} uJ ({e[2]*1e3/6.5:.0f}x)")
if R5 and os.path.exists(f"{R5}/n60.csv"):
    print("\n== control: run 5 tabu rows (success must match tabu1 exactly at equal moves; times close)")
    t1 = {r["budget"]: r for r in rows(f"{D}/tabu1.csv")}
    for r in rows(f"{R5}/n60.csv"):
        if r["method"] == "tabu_1core" and r["budget"] in t1:
            a = t1[r["budget"]]
            same = a["succ_093"] == r["succ_093"] and a["ratio_mean"] == r["ratio_mean"] and a["ratio_min"] == r["ratio_min"]
            print(f"{r['budget']:>10} run5 {float(r['ns_per_solve']):8.1f} ns  run7 {float(a['ns_per_solve']):8.1f} ns  ratio {float(a['ns_per_solve'])/float(r['ns_per_solve']):.3f}  quality {'IDENTICAL' if same else 'DIFFERENT'}")
