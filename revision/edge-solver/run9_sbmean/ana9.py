"""Score run 9 against the best-known cuts (refold.py's set B, plus run 9's own cuts). python3 ana9.py ~/.../sweep_out/edge"""
import os, sys, csv, io, contextlib, collections, statistics as st, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); E = os.path.expanduser(sys.argv[1]); D = f"{E}/run9_sbmean"
src = open(f"{HERE}/refold.py").read().split("\nTG = (")[0]; ns = {"__file__": f"{HERE}/refold.py"}
with contextlib.redirect_stdout(io.StringIO()) as buf: exec(src, ns)
print([l for l in buf.getvalue().splitlines() if "MISSING" in l]); W2, B, tts, rows, R = ns["W2"], ns["B"], ns["tts"], ns["rows"], ns["R"]
rd = lambda f: list(csv.DictReader(open(f"{D}/{f}.csv"))) if os.path.exists(f"{D}/{f}.csv") else []
C = dict(B)
for r in rd("tts"): k = (int(r["N"]), int(r["seed"])); C[k] = max(C[k], int(r["cut"]))
print("best-known raised by run 9 (N, seed, old, new):", [(k, B[k], C[k]) for k in sorted(C) if C[k] != B[k]])
new = [(r["solver"], f'{r["agents"]} agents K={r["K"]}', int(r["N"]), int(r["seed"]), float(r["time_ms"]), int(r["cut"])) for r in rd("tts")]
print("\nTTS99 ms, fastest configuration, all methods, best-known including run 9\ntarget,N,method,ms,config")
g = collections.defaultdict(list)
for fam, cfg, n, s, t, c in rows + new: g[fam, cfg, n].append((t, (c - W2(n, s)) / (C[n, s] - W2(n, s))))
for x in (.95, .99, .995):
    for n in (1000, 2000, 4500):
        fb = {}
        for (fam, cfg, m), v in g.items():
            if m != n: continue
            p = np.mean([e >= x - 1e-12 for _, e in v]); t = tts(p, st.median(a for a, _ in v))
            if t < fb.get(fam, (float("inf"),))[0]: fb[fam] = (t, f"{cfg} p={p:.2f} runs={len(v)}")
        for fam, (t, c) in sorted(fb.items(), key=lambda z: z[1][0]): print(x, n, fam, f"{t:.2f}", c, sep=",")
def eta(n, s, gain, ref): return gain / (ref - W2(n, s))
ref = {}
def rk(n, s): return C[n, s] if (n, s) in C else int(R[f"g{n}_50_{s}"])
print("\nfused SB, one solve: N,variant,K,ms (median; faster of 256/512 threads),p99 ms,eta vs paper ref,eta vs best-known (seeds 6000-6004, 1000/2000/4500)")
f = collections.defaultdict(list)
for r in rd("fused"): f[int(r["N"]), r["variant"], int(r["K"]), int(r["threads"])].append(r)
for n, v, K in sorted({k[:3] for k in f}):
    b = min((512, 256), key=lambda t: st.median(float(r["ms_p50"]) for r in f[n, v, K, t])); q = f[n, v, K, b]
    e = [(int(r["cut"]) - int(r["W2"])) / (int(R[f'g{n}_50_{r["seed"]}']) - int(r["W2"])) for r in q]
    e2 = [(int(r["cut"]) - int(r["W2"])) / (C[n, int(r["seed"])] - int(r["W2"])) for r in q if (n, int(r["seed"])) in C]
    print(n, v, K, f'{st.median(float(r["ms_p50"]) for r in q):.3f}', f'{max(float(r["ms_p99"]) for r in q):.3f}', f"{np.mean(e):.4f}", f"{np.mean(e2):.4f}" if e2 else "", f"th{b}", sep=",")
print("\nfused SB, batched: N,variant,K,P,ms per solve,W,mJ per solve,eta vs paper ref")
for r in rd("fbatch"):
    n = int(r["N"]); e = [int(c) / (int(R[f"g{n}_50_{s}"]) - W2(n, int(s))) for c, s in zip(r["cut_minus_W2"].split(";"), r["seeds"].split(";"))]
    print(n, r["variant"], r["K"], r["P"], r["ms_per_solve"], r["VDD_IN_W"], r["mJ_per_solve"], f"{np.mean(e):.4f}", sep=",")
for nm in ("pt", "cpu", "n60", "idle_power"):
    print("\n" + nm)
    if nm == "cpu":
        h = collections.defaultdict(list)
        for r in rd("cpu"): h[r["N"], r["solver"], r["K"]].append(float(r["time_ms"]))
        for k, v in h.items(): print(*k, f"{st.median(v):.2f} ms", sep=",")
    else:
        for r in rd(nm): print(*r.values(), sep=",")
for nm in ("fused", "fbatch", "n60"): print("over-current events", nm, sum(int(r["oc3d"]) for r in rd(nm)))
print("ANA9-DONE")
