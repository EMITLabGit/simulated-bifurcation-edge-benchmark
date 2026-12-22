"""Run 9: SB with the mean edge weight removed (bsbm), against the paper's SB as a control in the same session.
Usage: python bench9.py OUTDIR SECTION
  check   fused kernel (cc, bsbm; 1-bit, int8) against a float64 reference and an independent recount; PyTorch SB recount
  idle    idle module power
  fused   latency of one solve, 10 graphs, 20 repeats: paper SB (cc, K = 52) and a bsbm K ladder
  fbatch  throughput and energy, P problems per launch: paper SB K = 52 and bsbm at three K
  tts     time to high quality: PyTorch CUDA graph FP16; paper bSB (control) and bsbm; raw cuts per replay
  cpu     SB on six CPU cores (PyTorch FP32): paper SB K = 52 and bsbm K = 20, 24
  n60     60-node task: fused SB, P = 1 and 4100
Raw cuts are saved so that everything can be scored later against the best-known cuts (ana9.py)."""
import os, sys, csv, time, math, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SEC = sys.argv[2]
if SEC != "cpu":
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(v, "1")
from common import graph, oc3
from power import Power
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); SMOKE = bool(os.environ.get("SMOKE"))
SIZES = [100, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500]; SEEDS = list(range(6000, 6010)); REPS = 20
if SMOKE: SIZES = [100, 1000]; SEEDS = [6000, 6001]; REPS = 5
DTM = 1.25                                                   # bsbm time step: 0.9 x the stability limit 2/sqrt(1+c|lmin|), c|lmin| ~ 1
def dt_old(n): return 0.9 * 2 / math.sqrt(1 + 0.5 * math.sqrt((n - 1) / 2))    # paper's bSB step
def log(*a): print(time.strftime("%H:%M:%S"), SEC, *a, flush=True)
def W(name, hdr):
    w = csv.writer(open(f"{OUT}/{name}.csv", "w", newline="", buffering=1), lineterminator="\n"); w.writerow(hdr); return w
def pct(a, q): return float(np.percentile(np.asarray(a), q))
def pw(r): return [f"{r.get(k, float('nan')):.3f}" for k in ("VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC")]
log("start oc3", oc3())

if SEC == "check":
    from sbf import Fused
    from sbref import ref_run, cut_value
    w = W("check", ["test", "same_spins", "cut_kernel", "cut_reference", "result"]); bad = 0
    for n in ((100, 1000) if SMOKE else (100, 1000, 2000, 4500)):
        A = graph(n, 6000)
        for mode in (1, 8):
            for var, K, dt in (("cc", 52, .4), ("bsbm", 20, DTM), ("bsbm", 104, DTM)):
                _, sp, _, _ = Fused(A, mode).run(K=K, variant=var, dt=dt, seed=11, reps=1); s = sp[0].astype(int); r = ref_run(A, 11, K, var, dt)
                ag = float((s == r).mean()); a, b = cut_value(A, s), cut_value(A, r); ok = (ag >= .99 or K > 52) and abs(a - b) <= .002 * b; bad += not ok
                w.writerow([f"fused N={n} mode={mode} {var} K={K}", f"{ag:.4f}", a, b, "PASS" if ok else "FAIL"]); log(n, mode, var, K, f"{ag:.4f}", a, b, "PASS" if ok else "FAIL")
    As = np.stack([graph(1000, s) for s in SEEDS[:4]]); F = Fused(As, 1); _, sp, _, _ = F.run(K=20, variant="bsbm", dt=DTM, seed=3, reps=1); g = np.arange(4000)
    from sbref import urand, ref_sb
    x0 = 2 * urand(3, 2 * g) - 1; y0 = 2 * urand(3, 2 * g + 1) - 1
    for p in range(len(As)):
        r = ref_sb(As[p], x0[p * 1000:(p + 1) * 1000], y0[p * 1000:(p + 1) * 1000], 20, "bsbm", DTM); ag = float((sp[p] == r).mean()); ok = ag >= .99; bad += not ok
        w.writerow([f"fused batch P=4 problem {p} bsbm K=20", f"{ag:.4f}", cut_value(As[p], sp[p].astype(int)), cut_value(As[p], r), "PASS" if ok else "FAIL"])
    log("SELF-CHECK", "PASS" if not bad else f"FAIL {bad}")
    if bad: sys.exit(3)

if SEC == "idle":
    time.sleep(3)
    with Power() as p: time.sleep(10)
    W("idle_power", ["VDD_IN_W", "CPU_GPU_CV_W", "SOC_W"]).writerow(pw(p.result)); log(p.result)

CFG = [("cc", 52, .4)] + [("bsbm", K, DTM) for K in (16, 20, 24, 28, 32, 40, 52, 104)]
if SEC == "fused":
    from sbf import Fused, cut
    w = W("fused", ["N", "variant", "K", "dt", "threads", "seed", "ms_min", "ms_p50", "ms_p99", "cut", "W2", "oc3d"])
    for n in SIZES:
        for s in SEEDS:
            A = graph(n, s); F = Fused(A, 1); w2 = int(A.astype(np.int64).sum()) // 4
            for var, K, dt in CFG:
                for th in (512, 256):
                    c0 = oc3(); ms, sp, _, _ = F.run(K=K, variant=var, dt=dt, threads=th, reps=REPS, seed=s)
                    w.writerow([n, var, K, dt, th, s, f"{ms.min():.4f}", f"{pct(ms, 50):.4f}", f"{pct(ms, 99):.4f}", int(cut(A, sp[0])), w2, oc3() - c0])
        log(n)

if SEC == "fbatch":
    from sbf import Fused, cut
    w = W("fbatch", ["N", "variant", "K", "P", "ms_per_launch_p50", "ms_per_solve", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "mJ_per_solve", "cut_minus_W2", "seeds", "oc3d"])
    for n in SIZES:
        for P in (1, 4, 16, 64):
            if P * n * n / 8 > 6e8 or (P > 16 and n > 1000): continue
            S = [SEEDS[i % len(SEEDS)] for i in range(P)]; As = np.stack([graph(n, s) for s in S]); F = Fused(As, 1)
            for var, K, dt in (("cc", 52, .4), ("bsbm", 20, DTM), ("bsbm", 24, DTM), ("bsbm", 32, DTM)):
                F.run(K=K, variant=var, dt=dt, reps=3, spins=False); c0 = oc3()
                with Power(warm=0.2) as pm: ms, sp, nr, _ = F.run(K=K, variant=var, dt=dt, reps=5, sustain=.5 if SMOKE else 2.0)
                per = pct(ms, 50) / P; q = pw(pm.result); m = min(P, len(SEEDS))
                w.writerow([n, var, K, P, f"{pct(ms, 50):.4f}", f"{per:.5f}", *q, f"{float(q[0]) * per:.5f}",
                            ";".join(str(int(cut(As[i], sp[i])) - int(As[i].astype(np.int64).sum()) // 4) for i in range(m)), ";".join(map(str, S[:m])), oc3() - c0])
        log(n)

if SEC == "tts":
    import torch
    from sb_fast import SBProblem
    from sb_mean import SBMean
    torch.backends.cuda.matmul.allow_tf32 = False; torch.manual_seed(9); dev = os.environ.get("SB_DEVICE", "cuda"); fp = torch.float16 if dev == "cuda" else torch.float32
    w = W("tts", ["N", "seed", "solver", "agents", "K", "dt", "replay", "time_ms", "cut", "mean_agent_cut"]); R = 3 if SMOKE else 20
    for n in ((1000,) if SMOKE else (1000, 2000, 4500)):
        cfg = [(SBMean, "bsbm", ag, K, DTM) for ag in (8, 32, 64) for K in ((50, 100) if SMOKE else (32, 50, 75, 100, 125, 150, 200, 300, 400))]
        cfg += [(SBProblem, "bsb_paper", ag, K, dt_old(n)) for ag in (8, 32) for K in ((104,) if SMOKE else (104, 208, 416, 832))]
        for cls, nm, ag, K, dt in cfg:
            P = cls(n, ag, K, fp, dev, variant="bsb", dt=dt); cap = False
            for s in SEEDS[:5]:
                A = graph(n, s); P.load(A)
                if dev == "cuda" and not cap: P.capture(); cap = True
                f = P.solve_graph if dev == "cuda" else P.solve_eager
                for _ in range(2): f()
                A64 = torch.tensor(A, dtype=torch.float32, device=dev); w0 = float(A.astype(np.int64).sum())
                for r in range(R):
                    t = time.perf_counter(); S = f(); ms = (time.perf_counter() - t) * 1e3; X = S.to(torch.float32)
                    c = (w0 - ((A64 @ X) * X).to(torch.float64).sum(0)) / 4
                    w.writerow([n, s, nm, ag, K, f"{dt:.4f}", r, f"{ms:.4f}", int(round(float(c.max()))), f"{float(c.mean()):.1f}"])
                if s == 6000:                                  # recount the best agent with integer arithmetic
                    b = X[:, int(c.argmax())].cpu().numpy().astype(np.int64); Ai = A.astype(np.int64); rc = (int(Ai.sum()) - int(b @ (Ai @ b))) // 4
                    assert rc == int(round(float(c.max()))), ("recount", n, nm, K, rc, float(c.max()))
                del A64
            del P
            if dev == "cuda": torch.cuda.empty_cache()
        log(n)

if SEC == "pt":      # one solve in PyTorch at every size: paper SB K = 52 against bsbm K = 20 and 24; graph and eager
    import torch
    from sb_fast import SBProblem
    from sb_mean import SBMean
    torch.backends.cuda.matmul.allow_tf32 = False; torch.manual_seed(9)
    w = W("pt", ["N", "mode", "dtype", "solver", "K", "ms_min", "ms_p50", "ms_p99", "oc3d"])
    for n in SIZES:
        A = graph(n, 6000)
        for dn in ("fp32", "fp16"):
            for cls, nm, var, K, dt in ((SBProblem, "cc_paper", "cc", 52, .4), (SBMean, "bsbm", "bsb", 20, DTM), (SBMean, "bsbm", "bsb", 24, DTM)):
                P = cls(n, 1, K, torch.float32 if dn == "fp32" else torch.float16, "cuda", variant=var, dt=dt); P.load(A)
                for mode in ("eager", "graph"):
                    if mode == "graph": P.capture()
                    f = P.solve_graph if mode == "graph" else P.solve_eager; f(); f(); ts = []; c0 = oc3()
                    for _ in range(REPS): t = time.perf_counter(); f(); ts.append((time.perf_counter() - t) * 1e3)
                    w.writerow([n, mode, dn, nm, K, f"{min(ts):.4f}", f"{pct(ts, 50):.4f}", f"{pct(ts, 99):.4f}", oc3() - c0])
                del P; torch.cuda.empty_cache()
        log(n)

if SEC == "cpu":
    import torch
    from sb_fast import SBProblem
    from sb_mean import SBMean
    torch.set_num_threads(6 if (os.cpu_count() or 1) >= 6 else os.cpu_count())
    w = W("cpu", ["N", "solver", "K", "rep", "time_ms"])
    for n in SIZES:
        A = graph(n, 6000)
        for cls, nm, var, K, dt in ((SBProblem, "cc_paper", "cc", 52, .4), (SBMean, "bsbm", "bsb", 20, DTM), (SBMean, "bsbm", "bsb", 24, DTM)):
            P = cls(n, 1, K, torch.float32, "cpu", variant=var, dt=dt); P.load(A); P.solve_eager()
            for r in range(10): t = time.perf_counter(); P.solve_eager(); w.writerow([n, nm, K, r, f"{(time.perf_counter() - t) * 1e3:.4f}"])
        log(n)

if SEC == "n60":
    from sbf import Fused, cut
    J = json.load(open(f"{HERE}/g60_ref.json")); ref = np.array(J["ref"], np.int64); As = np.zeros((100, 60, 60), np.uint8)
    for g in range(100): U = np.triu(np.random.default_rng(60000 + g).random((60, 60)) < 0.5, 1); As[g] = U | U.T
    assert (As.reshape(100, -1).sum(1) // 2).tolist() == J["edges"]
    w = W("n60", ["variant", "K", "P", "ns_per_solve", "succ_093", "ratio_mean", "VDD_IN_W", "CPU_GPU_CV_W", "SOC_W", "uJ_per_solve", "oc3d"])
    for P in (1, 4100):
        idx = np.arange(P) % 100; F = Fused(As[idx], 1)
        for var, K, dt in [("cc", K, .4) for K in (10, 20, 30, 52)] + [("bsbm", K, DTM) for K in (5, 8, 10, 15, 20, 30)]:
            F.run(K=K, variant=var, dt=dt, reps=5, seed=K, threads=128); c0 = oc3()
            with Power(warm=0.2) as pm: ms, sp, _, _ = F.run(K=K, variant=var, dt=dt, reps=5, sustain=.5 if SMOKE else 2.0, seed=K, threads=128)
            c = np.array([cut(As[idx[i]], sp[i]) for i in range(P)]); ns = pct(ms, 50) * 1e6 / P; q = pw(pm.result)
            w.writerow([var, K, P, f"{ns:.1f}", f"{(c >= .93 * ref[idx]).mean():.4f}", f"{(c / ref[idx]).mean():.4f}", *q, f"{float(q[0]) * ns / 1e3:.4f}", oc3() - c0])
log("done oc3", oc3())
