"""Run 6 (SA) analysis. Usage: python3 ana_sa.py SA_DIR [RUN3_DIR] [RUN5_DIR] [TENURE_DIR]   (prints text tables)
eta ~0.91 tables use the old reference cuts (ground-truth CSVs), exactly like the run 3 common campaign.
Long-run tables use best-known cuts built exactly as ana_tenure.py with FOLD=1 (run 5a refs + every cut of
run 5a and of the tenure rerun); SA cuts above them are listed, then folded in for a second TTS table."""
import sys, os, csv, math, collections, statistics as st, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import graph, refs
D = sys.argv[1]; D3, D5, DT = (sys.argv[2:5] + [None] * 3)[:3]
def rd(d, f):
    p = f"{d}/{f}" if d else ""
    return list(csv.DictReader(open(p))) if p and os.path.exists(p) else []
def tts(p, t, target=0.99):
    if p >= 1: return t
    if p <= 0: return float("inf")
    return t * math.log(1 - target) / math.log(1 - p)
R = refs(); W2c = {}
def W2(n, s):
    if (n, s) not in W2c: W2c[(n, s)] = int(graph(n, s).astype(np.int64).sum()) // 4
    return W2c[(n, s)]
def eta_old(n, s, c): return (c - W2(n, s)) / (R[f"g{n}_50_{s}"] - W2(n, s))
idle = rd(D, "idle_power.csv"); IDLE = float(idle[0]["VDD_IN_W"]) if idle else float("nan")

print("== 0. Self-check")
ck = rd(D, "check.csv")
if ck:
    g = collections.Counter((r["test"], r["result"]) for r in ck)
    for (t, res), k in sorted(g.items()): print(f"  {t}: {res} x{k}")
    print("  OVERALL:", "PASS" if all(r["result"] == "PASS" for r in ck) else "FAIL")
else: print("  (no check.csv)")

print(f"\n== 1. Control: 1-core tabu 0.5N in this session vs run 3 (same code, graphs, starts){' (no RUN3_DIR)' if not D3 else ''}")
t1 = rd(D, "tabu1_ctl.csv"); t3 = [r for r in rd(D3, "tabu1.csv") if abs(float(r["frac"]) - 0.5) < 1e-9]
r3 = {(int(r["N"]), int(r["seed"])): r for r in t3}
print("N,graphs,t_med_ms(this),t_med_ms(run3),ratio,mean_eta,eta_identical_to_run3")
tab = {}
for n in sorted({int(r["N"]) for r in t1}):
    rs = [r for r in t1 if int(r["N"]) == n]; tm = st.median(float(r["time_ms_med"]) for r in rs)
    me = st.mean(eta_old(n, int(r["seed"]), int(r["cut"])) for r in rs); tab[n] = (tm, me)
    o = [r3.get((n, int(r["seed"]))) for r in rs]
    if all(o):
        t3m = st.median(float(x["time_ms_med"]) for x in o)
        same = all(abs(float(x["eta"]) - eta_old(n, int(r["seed"]), int(r["cut"]))) < 6e-5 for x, r in zip(o, rs))
        print(n, len(rs), f"{tm:.4f}", f"{t3m:.4f}", f"{tm / t3m:.3f}", f"{me:.4f}", same, sep=",")
    else: print(n, len(rs), f"{tm:.4f}", "", "", f"{me:.4f}", "", sep=",")

print("\n== 2. SA, 1 core, eta vs old refs (10 graphs x 3 runs); time = median over runs of the per-run median of 5 repeats")
s1 = rd(D, "sa1.csv"); g = collections.defaultdict(list)
ORD = {"1": "sequential", "0": "random-site"}
for r in s1: g[(int(r["N"]), r["order"], int(r["sweeps"]))].append((float(r["time_ms_med"]), float(r["time_ms_min"]), eta_old(int(r["N"]), int(r["seed"]), int(r["cut"])), int(r["accepted"])))
print("N,order,sweeps,runs,t_med_ms,t_min_ms,mean_eta,min_eta,accept_rate")
sa_all = {}
for (n, o, sw), v in sorted(g.items()):
    tm = st.median(x[0] for x in v); me = st.mean(x[2] for x in v); sa_all[(n, o, sw)] = (tm, me)
    print(n, ORD[o], sw, len(v), f"{tm:.4f}", f"{st.median(x[1] for x in v):.4f}", f"{me:.4f}", f"{min(x[2] for x in v):.4f}", f"{st.mean(x[3] for x in v) / (sw * n):.3f}", sep=",")
SAO = os.environ.get("SA_ORDER", "1")
sa_tbl = {(n, sw): v for (n, o, sw), v in sa_all.items() if o == SAO}
print(f"(2b uses order {ORD.get(SAO)}; set SA_ORDER=0 for the random-site order)")
print("\n-- 2b. SA at matched quality: fewest sweeps whose mean eta >= tabu 0.5N mean eta (this session), and SA at 16 sweeps")
print("N,tabu_0.5N_ms,tabu_eta,SA_sweeps_matched,SA_ms_matched,SA_eta_matched,SA_vs_tabu_time,SA16_ms,SA16_eta")
match = {}
for n in sorted({k[0] for k in sa_tbl}):
    tt, te = tab.get(n, (float("nan"), 0.0)); c = [(sw, *sa_tbl[(n, sw)]) for sw in sorted(s for (m, s) in sa_tbl if m == n)]
    hit = next((x for x in c if x[2] >= te), None) if n in tab else None; match[n] = hit
    s16 = sa_tbl.get((n, 16), (float("nan"), float("nan")))
    print(n, f"{tt:.4f}", f"{te:.4f}", *((hit[0], f"{hit[1]:.4f}", f"{hit[2]:.4f}") if hit else ("", "", "")), f"{hit[1] / tt:.2f}" if hit else "", f"{s16[0]:.4f}", f"{s16[1]:.4f}", sep=",")
def expo(get):
    try: a, b = get(1000), get(4500); return math.log(b / a) / math.log(4.5)
    except Exception: return float("nan")
print("growth exponent a (N^a, 1000->4500): SA16", f"{expo(lambda n: sa_tbl[(n, 16)][0]):.2f}",
      "| tabu 0.5N", f"{expo(lambda n: tab[n][0]):.2f}")
p99 = rd(D, "sa1_p99.csv")
if p99:
    print("\n-- 2c. Tail latency, 16 sweeps, 200 solves of one graph: N,p50,p99,p99/p50")
    for r in p99: print(r["N"], r["ms_p50"], r["ms_p99"], f"{float(r['ms_p99']) / float(r['ms_p50']):.3f}", sep=",")

print(f"\n== 3. Energy and throughput (VDD_IN; above idle uses idle {IDLE:.3f} W from this run)")
print("mode,N,sweeps,ms_per_solve,W,mJ_per_solve,mJ_above_idle,mean_eta_approx")
def eta_mean_cut(n, c):
    v = []
    for s in range(6000, 6010):
        try: v.append((c - W2(n, s)) / (R[f"g{n}_50_{s}"] - W2(n, s)))
        except (OSError, KeyError): pass
    return st.mean(v) if v else float("nan")
for r in rd(D, "sa1e.csv"):
    n = int(r["N"]); m = float(r["ms_per_solve"]); p = float(r["VDD_IN_W"])
    print("SA 1 core", n, r["sweeps"], f"{m:.4f}", f"{p:.3f}", f"{p * m:.4f}", f"{(p - IDLE) * m:.4f}", f"{eta_mean_cut(n, float(r['mean_cut'])):.4f}", sep=",")
for r in rd(D, "sa6.csv"):
    n = int(r["N"]); m = float(r["ms_per_solve"]); p = float(r["VDD_IN_W"])
    print("SA 6 cores", n, r["sweeps"], f"{m:.4f}", f"{p:.3f}", f"{p * m:.4f}", f"{(p - IDLE) * m:.4f}", f"{eta_mean_cut(n, float(r['mean_cut'])):.4f}", sep=",")
G = collections.defaultdict(list)
for r in rd(D, "gsa.csv"): G[(int(r["N"]), int(r["sweeps"]))].append(r)
for (n, sw), rs in sorted(G.items()):
    b = min(rs, key=lambda r: float(r["ms_per_solve"])); m = float(b["ms_per_solve"]); p = float(b["VDD_IN_W"])
    print(f"SA GPU (B={b['B']},thr={b['threads']})", n, sw, f"{m:.5f}", f"{p:.3f}", f"{p * m:.5f}", f"{(p - IDLE) * m:.5f}", f"{eta_mean_cut(n, float(b['mean_cut'])):.4f}", sep=",")
print("(mean_eta_approx: mean cut of the solves against the mean of the 10 graphs' refs; the exact per-graph eta is in section 2)")

print("\n== 4. Long runs: TTS99 vs best-known cuts")
TTSN = (1000, 2000, 4500); best = collections.defaultdict(int)
for n in TTSN:
    for s in range(6000, 6005): best[(n, s)] = int(R[f"g{n}_50_{s}"])
for r in rd(D5, "refs_tabu.csv") + rd(D5, "refs_sb.csv"):
    k = (int(r["N"]), int(r["seed"]))
    if k in best: best[k] = max(best[k], int(r["best_cut"]))
for f in ("tts_tabu.csv", "tts_gtabu.csv", "tts_sb.csv", "tenure.csv", "sa.csv"):
    for r in rd(D5, f):
        k = (int(r["N"]), int(r["seed"]))
        if k in best: best[k] = max(best[k], int(r["cut"]))
for f in ("tts_tabu_tN20.csv", "tts_gtabu_tN20.csv", "tts_tabu_tbase.csv", "tts_gtabu_tbase.csv"):
    for r in rd(DT, f):
        k = (int(r["N"]), int(r["seed"]))
        if k in best: best[k] = max(best[k], int(r["cut"]))
if not D5 or not DT: print("  WARNING: RUN5_DIR / TENURE_DIR missing: best-known falls back to old refs (not comparable with Table XIV)")
rows = [(r["method"], int(r["N"]), int(r["seed"]), int(r["sweeps"]), float(r["time_ms"]), int(r["cut"])) for f in ("tts_sa.csv", "tts_gsa.csv") for r in rd(D, f)]
above = sorted({(n, s, c, best[(n, s)], m, sw) for m, n, s, sw, t, c in rows if c > best[(n, s)]})
print("SA cuts above best-known:", len(above))
for a in above[:40]: print("  N,seed,cut,best_known,method,sweeps:", *a)
TG = (0.95, 0.99, 0.995, 1.0)
def table(bk, title):
    print(f"\n-- {title}")
    print("N,method,sweeps,runs,t_med_ms,mean_eta," + ",".join(f"P(eta>={x})" for x in TG) + "," + ",".join(f"TTS99@{x}" for x in TG))
    g = collections.defaultdict(list)
    for m, n, s, sw, t, c in rows: g[(n, m, sw)].append((t, (c - W2(n, s)) / (bk[(n, s)] - W2(n, s))))
    fb = collections.defaultdict(lambda: (float("inf"), None))
    for (n, m, sw), v in sorted(g.items()):
        ts = [a for a, _ in v]; es = [b for _, b in v]; tm = st.median(ts)
        ps = [sum(e >= x - 1e-12 for e in es) / len(es) for x in TG]; tt = [tts(p, tm) for p in ps]
        print(n, m, sw, len(v), f"{tm:.3f}", f"{st.mean(es):.5f}", *(f"{p:.3f}" for p in ps), *(f"{x:.1f}" for x in tt), sep=",")
        for x, t_ in zip(TG, tt):
            if t_ < fb[(n, m, x)][0]: fb[(n, m, x)] = (t_, sw)
    print("fastest TTS99 per method (ms @ sweeps): N,method," + ",".join(f"eta>={x}" for x in TG))
    for n in TTSN:
        for m in sorted({r[0] for r in rows}):
            print(n, m, *(f"{fb[(n, m, x)][0]:.1f}@{fb[(n, m, x)][1]}" for x in TG), sep=",")
table(best, "against Table XIV best-known (run 5a + tenure rerun, folded)")
if above:
    b2 = dict(best)
    for m, n, s, sw, t, c in rows: b2[(n, s)] = max(b2[(n, s)], c)
    table(b2, "with this run's SA cuts folded into best-known (use this if SA found better cuts; the tabu/SB columns would then need the same fold)")

print("\n== 5. Control: 1-core tabu N/20 vs run5_tenure_n20 (graph 6000, runs 0-29, 1.0N and 2.4N)")
ct = rd(D, "ctl_tabu_tN20.csv"); old = [r for r in rd(DT, "tts_tabu_tN20.csv") if r["seed"] == "6000"]
for n in TTSN:
    for f in ("1.0", "2.4"):
        a = [r for r in ct if r["N"] == str(n) and float(r["frac"]) == float(f)]; b = [r for r in old if r["N"] == str(n) and float(r["frac"]) == float(f)]
        if not a or not b: continue
        same = collections.Counter((r["run"], r["cut"]) for r in a) == collections.Counter((r["run"], r["cut"]) for r in b)
        print(n, f + "N", f"cuts identical: {same}", f"time ratio this/tenure-run {st.median(float(r['time_ms']) for r in a) / st.median(float(r['time_ms']) for r in b):.3f}", sep=", ")
