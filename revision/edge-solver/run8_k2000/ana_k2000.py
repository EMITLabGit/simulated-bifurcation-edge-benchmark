"""Tables for run 8 (K2000). Usage: python ana_k2000.py OUTDIR
Success = cut >= TARGET (33,000). For a configuration with success rate p and time per attempt t:
TTS99 = t if p >= 0.99, else t * ln(0.01) / ln(1 - p)  (undefined if p = 0).
Energy to solution = mean module input power (VDD_IN) during that configuration x TTS99; also above idle.
Per method the configuration with the lowest TTS99 is reported, then the published K2000 rows for comparison."""
import os, sys, csv, math, collections, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
TARGET = int(os.environ.get("K2000_TARGET", "33000")); BEST_KNOWN = int(os.environ.get("K2000_BEST", "33337"))
OUT = sys.argv[1]
def R(name):
    p = f"{OUT}/{name}.csv"
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []
def tts(p, t):
    if p >= 0.99: return t
    if p <= 0: return float("inf")
    return t * math.log(0.01) / math.log(1 - p)
idle = R("idle_power"); P_IDLE = float(idle[0]["VDD_IN_W"]) if idle else float("nan")
rows = []   # (method, config, p, n, t_ms, tts_ms, P_W)
max_cut = -10**9
# SA, 1 core
sa = collections.defaultdict(list); sat = collections.defaultdict(list)
for r in R("sa1"): sa[int(r["sweeps"])].append(int(r["cut"])); sat[int(r["sweeps"])].append(float(r["time_ms"]))
sap = {int(r["sweeps"]): float(r["VDD_IN_W"]) for r in R("sa1_power")}
sa6 = {int(r["sweeps"]): r for r in R("sa6")}
for sw, cuts in sorted(sa.items()):
    p = sum(c >= TARGET for c in cuts) / len(cuts); t = st.median(sat[sw]); max_cut = max(max_cut, max(cuts))
    rows.append(("SA, 1 core", f"{sw} sweeps", p, len(cuts), t, tts(p, t), sap.get(sw, float("nan"))))
    if sw in sa6:   # 6 independent chains in parallel: same success rate per solve, aggregate time per solve
        t6 = float(sa6[sw]["ms_per_solve_aggregate"])
        rows.append((f"SA, {sa6[sw]['cores']} cores", f"{sw} sweeps", p, len(cuts), t6, tts(p, t6), float(sa6[sw]["VDD_IN_W"])))
# tabu, 1 core
tb = R("tabu1"); tt = collections.defaultdict(list)
for r in R("tabu1_time"): tt[int(r["moves"])].append(float(r["time_ms"]))
tp = R("tabu1_power"); tpw = float(tp[0]["VDD_IN_W"]) if tp else float("nan")
if tb:
    for k in [k for k in tb[0] if k.startswith("cut_at_")]:
        m = int(k[7:]); cuts = [int(r[k]) for r in tb]; p = sum(c >= TARGET for c in cuts) / len(cuts); max_cut = max(max_cut, max(cuts))
        t = st.median(tt[m]); rows.append(("Tabu, 1 core", f"{m} moves ({m / 2000:g}N)", p, len(cuts), t, tts(p, t), tpw))
# GPU tabu, best of 16 chains per launch
gt = R("gtabu"); gtt = {int(r["moves"]): float(r["kernel_ms_median"]) for r in R("gtabu_time")}
gtp = {int(r["moves"]): float(r["VDD_IN_W"]) for r in R("gtabu_power")}
if gt:
    for k in [k for k in gt[0] if k.startswith("best16_at_")]:
        m = int(k[10:]); cuts = [int(r[k]) for r in gt]; p = sum(c >= TARGET for c in cuts) / len(cuts); max_cut = max(max_cut, max(cuts))
        rows.append(("Tabu, GPU (16 chains)", f"{m} moves ({m / 2000:g}N)", p, len(cuts), gtt.get(m, float("nan")), tts(p, gtt.get(m, float("nan"))), gtp.get(m, float("nan"))))
# SB, GPU
sb = collections.defaultdict(list); sbt = collections.defaultdict(list)
for r in R("sb"): k = (int(r["agents"]), int(r["K"])); sb[k].append(int(r["best_cut"])); sbt[k].append(float(r["time_ms"]))
sbp = {(int(r["agents"]), int(r["K"])): float(r["VDD_IN_W"]) for r in R("sb_power")}
for k, cuts in sorted(sb.items()):
    p = sum(c >= TARGET for c in cuts) / len(cuts); t = st.median(sbt[k]); max_cut = max(max_cut, max(cuts))
    rows.append(("SB, GPU (bSB FP16)", f"{k[0]} agents, K={k[1]}", p, len(cuts), t, tts(p, t), sbp.get(k, float("nan"))))

print(f"K2000 run 8. Target cut >= {TARGET}; best-known {BEST_KNOWN}; best cut found in this run {max_cut}"
      + ("  ** ABOVE BEST-KNOWN: check the instance file / weight sign (NEGATE) **" if max_cut > BEST_KNOWN else ""))
print(f"Idle VDD_IN {P_IDLE:.2f} W\n")
print("All configurations")
print(f"{'method':24s} {'config':26s} {'p':>6s} {'n':>4s} {'t/attempt ms':>13s} {'TTS99 ms':>11s} {'VDD_IN W':>9s} {'E99 mJ':>10s}")
for m, c, p, n, t, T, Pw in rows:
    print(f"{m:24s} {c:26s} {p:6.3f} {n:4d} {t:13.3f} {T:11.2f} {Pw:9.2f} {Pw * T:10.1f}")
print("\nBest configuration per method (lowest TTS99)")
best = {}
for r in rows:
    if r[5] < float("inf") and (r[0] not in best or r[5] < best[r[0]][5]): best[r[0]] = r
print(f"{'method':24s} {'config':26s} {'p':>6s} {'TTS99 ms':>10s} {'VDD_IN W':>9s} {'E99 mJ':>9s} {'above idle mJ':>14s}")
for m, r in sorted(best.items(), key=lambda kv: kv[1][5]):
    print(f"{m:24s} {r[1]:26s} {r[2]:6.3f} {r[5]:10.2f} {r[6]:9.2f} {r[6] * r[5]:9.1f} {(r[6] - P_IDLE) * r[5]:14.1f}")
print("\nPublished K2000 results (TTS99 to cut >= 33,000), for the comparison table")
PUB = [("FPGA bSB, Toshiba (Goto et al., Sci. Adv. 2021)", 0.26, None, None),
       ("FPGA annealer, Alveo V80 (arXiv 2610.13368, preprint)", 0.05, 108, 5.4),
       ("Same annealer on an NVIDIA GH200 GPU (same preprint)", 0.114, 382, 43),
       ("STATICA, 2000-spin simulator projection (via Goto 2021 / DSSA)", 1.5, 2.0, 3.0),
       ("DSSA 28 nm, post-layout simulation (arXiv 2609.09559)", 2.7, 0.316, 0.86),
       ("Coherent Ising machine (Goto 2021, TTT)", 1100, None, None),
       ("SSA on RTX 2080 Ti (as reported in arXiv 2609.09559)", 3850.6, 52.8, 3850.6 * 52.8),
       ("CPU SA, D-Wave neal (arXiv 2610.13368)", 17693, None, None)]
if best:
    b = min(best.values(), key=lambda r: r[5]); be = min(best.values(), key=lambda r: r[6] * r[5])
    print(f"Jetson fastest: {b[0]} ({b[1]}), {b[5]:.2f} ms; lowest energy: {be[0]} ({be[1]}), {be[6] * be[5]:.1f} mJ")
for name, t, pwr, e in PUB:
    ratio = f"Jetson/this: time {b[5] / t:8.2f}x" if best else ""
    if best and e: ratio += f", energy {be[6] * be[5] / e:8.2f}x"
    print(f"  {name:64s} {t:10.3f} ms  {('%.3g W' % pwr) if pwr else '   -   ':>9s}  {('%.3g mJ' % e) if e else '   -   ':>10s}   {ratio}")
