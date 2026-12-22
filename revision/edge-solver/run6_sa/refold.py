"""Re-score every long-run method (Table XIV / tab:tts99) against best-known cuts that include run 6 SA's cuts.
Read-only; prints text. Usage (on the Jetson):
  python3 refold.py ~/simulated-bifurcation-edge-benchmark/sweep_out/edge
Best-known A = Table XIV (old refs + run 5a refs + every run 5a cut + tenure-rerun cuts, as ana_tenure.py FOLD=1).
Best-known B = A + every run 6 SA / GPU SA cut.
Check: with A, the fastest TTS99 per family must reproduce Table XIV (e.g. GPU tabu N/20 17 / 158 / 1641 ms)."""
import sys, os, csv, math, collections, statistics as st, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import graph, refs
E = os.path.expanduser(sys.argv[1]); D5, DT, D6 = f"{E}/run5", f"{E}/run5_tenure_n20", f"{E}/run6_sa"
def rd(d, f):
    p = f"{d}/{f}"
    if not os.path.exists(p): print("MISSING", p); return []
    return list(csv.DictReader(open(p)))
R = refs(); TTSN = (1000, 2000, 4500); SEEDS = range(6000, 6005); W2c = {}
def W2(n, s):
    if (n, s) not in W2c: W2c[(n, s)] = int(graph(n, s).astype(np.int64).sum()) // 4
    return W2c[(n, s)]
def tts(p, t, target=0.99):
    if p >= 1: return t
    if p <= 0: return float("inf")
    return t * math.log(1 - target) / math.log(1 - p)
# (family, dir, file, budget column(s))
SRC = [("GPU SB", D5, "tts_sb.csv", ()),
       ("GPU tabu N/20", DT, "tts_gtabu_tN20.csv", ("frac",)), ("GPU tabu default", DT, "tts_gtabu_tbase.csv", ("frac",)),
       ("Tabu 1 core N/20", DT, "tts_tabu_tN20.csv", ("frac",)), ("Tabu 1 core default", DT, "tts_tabu_tbase.csv", ("frac",)),
       ("GPU tabu run5", D5, "tts_gtabu.csv", ("frac",)), ("Tabu 1 core run5", D5, "tts_tabu.csv", ("frac",)),
       ("Tabu 1 core tenure sweep", D5, "tenure.csv", ("frac", "tenure")), ("SA run5a", D5, "sa.csv", ("T0_factor", "sweeps")),
       ("SA 1 core run6", D6, "tts_sa.csv", ("sweeps",)), ("GPU SA run6", D6, "tts_gsa.csv", ("sweeps",))]
rows = []   # family, config, N, seed, time_ms, cut
for fam, d, f, keys in SRC:
    for r in rd(d, f):
        n, s = int(r["N"]), int(r["seed"])
        if n in TTSN and s in SEEDS:
            rows.append((fam, r["method"] + "|" + "|".join(f"{k}={r[k]}" for k in keys), n, s, float(r["time_ms"]), int(r["cut"])))
A = {(n, s): int(R[f"g{n}_50_{s}"]) for n in TTSN for s in SEEDS}
for r in rd(D5, "refs_tabu.csv") + rd(D5, "refs_sb.csv"):
    k = (int(r["N"]), int(r["seed"]))
    if k in A: A[k] = max(A[k], int(r["best_cut"]))
for fam, cfg, n, s, t, c in rows:
    if not fam.endswith("run6"): A[(n, s)] = max(A[(n, s)], c)
B = dict(A)
for fam, cfg, n, s, t, c in rows:
    if fam.endswith("run6"): B[(n, s)] = max(B[(n, s)], c)
print("== best-known per graph: N,seed,A(Table XIV),B(+run 6 SA),gain,eta of A under B")
for k in sorted(A): n, s = k; print(n, s, A[k], B[k], B[k] - A[k], f"{(A[k] - W2(n, s)) / (B[k] - W2(n, s)):.6f}", sep=",")
TG = (0.95, 0.99, 0.995, 1.0)
def fastest(bk):
    g = collections.defaultdict(list)
    for fam, cfg, n, s, t, c in rows: g[(fam, cfg, n)].append((t, (c - W2(n, s)) / (bk[(n, s)] - W2(n, s))))
    fb = {}
    for (fam, cfg, n), v in g.items():
        tm = st.median([a for a, _ in v]); es = [b for _, b in v]
        for x in TG:
            p = sum(e >= x - 1e-12 for e in es) / len(es); tt = tts(p, tm)
            if tt < fb.get((fam, n, x), (float("inf"), ""))[0]: fb[(fam, n, x)] = (tt, f"{cfg} p={p:.2f} runs={len(v)}")
    return fb
FA, FB = fastest(A), fastest(B)
def f(v): return "---" if v == float("inf") else (f"{v:.0f}" if v >= 100 else f"{v:.1f}")
print("\n== fastest TTS99 (ms) per family: target,N,family,A(Table XIV best-known),B(+SA cuts),config at B")
for x in TG:
    for n in TTSN:
        for fam, *_ in SRC:
            a, b = FA.get((fam, n, x), (float("inf"), "")), FB.get((fam, n, x), (float("inf"), ""))
            print(x, n, fam, f(a[0]), f(b[0]), b[1], sep=",")
print("REFOLD-DONE")
